# SPDX-License-Identifier: Apache-2.0
"""Native short waypoint arrival with predictive braking teacher and imitation.
Model is a bounded velocity-command selector around fixed 235D gait, not joint
policy. Train-only native teacher rollouts, independent dev/val/test groups.
"""
import argparse,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_motion_model_v11 import create,advance,get_x,load_model,rot,yaw,wrap,H,DT,LO,HI
from training_public.terrain_envelope_v10 import digest
SEEDS={"development":list(range(13200,13216)),"train":list(range(13300,13348)),
       "validation":list(range(13400,13416)),"test":list(range(13500,13524))}
DIST=(.24,.37,.52,.66)
PARAMS=[{"decel":.75,"damping":.17,"near_weight":2.5,"regularization":.08},
        {"decel":1.2,"damping":.13,"near_weight":3.5,"regularization":.10},
        {"decel":.55,"damping":.22,"near_weight":4.0,"regularization":.12}]
def weights_from_file(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def base_cmd(e,origin,heading,distance):
    psi=yaw(e);p=rot(heading).T@(e.data.qpos[:2]-origin)
    world=rot(heading)@np.array([np.clip(1.6*(distance-p[0]),-.22,.68),np.clip(-1.8*p[1],-.24,.24)])
    return np.clip(np.r_[rot(psi).T@world,np.clip(2.0*wrap(heading-psi),-.8,.8)],LO,HI)
def goal_features(e,origin,heading,distance):
    p=rot(heading).T@(e.data.qpos[:2]-origin);goal=rot(yaw(e)).T@(origin+rot(heading)@np.array([distance,0.])-e.data.qpos[:2])
    cmd=base_cmd(e,origin,heading,distance)
    return np.r_[get_x(e,cmd),goal,np.sin(wrap(heading-yaw(e))),np.cos(wrap(heading-yaw(e)))].astype(np.float32),p,cmd
def teacher(e,origin,heading,distance,predict,params):
    feature,p,base=goal_features(e,origin,heading,distance);psi=yaw(e);delta=wrap(psi-heading);R=rot(delta)
    remaining=distance-p[0]
    desired_v=np.sign(remaining)*min(.62,math.sqrt(2*params["decel"]*abs(remaining)),2.8*abs(remaining))
    desired_vy=np.clip(-2*p[1],-.20,.20)
    grids=[np.unique(np.clip([-.22,0.,.16,.32,.52,.68,base[0]],LO[0],HI[0])),
      np.unique(np.clip([-.18,0.,.18,base[1]],LO[1],HI[1])),
      np.unique(np.clip([0.,base[2],base[2]-.28,base[2]+.28],LO[2],HI[2]))]
    commands=np.stack(np.meshgrid(*grids,indexing="ij"),-1).reshape(-1,3)
    x=np.repeat(get_x(e,base)[None],len(commands),axis=0);x[:,6:9]=commands
    y=predict(x);dp=y[:,:2]@R.T;vel=y[:,3:5]@R.T;future=p+dp
    stop_x=future[:,0]+params["damping"]*vel[:,0]
    near=np.exp(-abs(remaining)/.17)
    # Model-based objective on predicted motion, not merely matching a requested velocity.
    # Near target, predicted stopping point and final velocity dominate.
    cost=((dp[:,0]-np.clip(remaining,-.04,.13))/.10)**2*(1.-near)
    cost+=((vel[:,0]-desired_v)/.32)**2+((vel[:,1]-desired_vy)/.23)**2
    cost+=2.5*(future[:,1]/.11)**2+1.8*((delta+y[:,2])/.20)**2
    cost+=near*params["near_weight"]*((stop_x-distance)/.085)**2+near*2.0*(vel[:,0]/.20)**2
    cost+=12*np.maximum(.91-y[:,6],0)**2+params["regularization"]*np.mean(((commands-base)/[.4,.3,.6])**2,axis=1)
    return commands[int(np.argmin(cost))].astype(np.float32),feature

class ArrivalNet(torch.nn.Module):
    def __init__(self,n):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.SiLU(),torch.nn.Linear(64,48),torch.nn.SiLU(),torch.nn.Linear(48,3),torch.nn.Tanh())
    def forward(self,x):return self.net(x)
def fit(data):
    torch.manual_seed(1201);torch.set_num_threads(1)
    x=data["x"];y=data["action"];mu=x.mean(0);sd=np.maximum(x.std(0),.025)
    center=(LO+HI)/2;half=(HI-LO)/2
    xx=torch.from_numpy(((x-mu)/sd).astype(np.float32));yy=torch.from_numpy(((y-center)/half).astype(np.float32))
    n=ArrivalNet(x.shape[1]);opt=torch.optim.AdamW(n.parameters(),lr=.0015,weight_decay=.0001);rng=np.random.default_rng(1201)
    curve=[]
    for i in range(1500):
        ix=rng.integers(len(x),size=64);loss=torch.nn.functional.smooth_l1_loss(n(xx[ix]),yy[ix],beta=.15);opt.zero_grad();loss.backward();opt.step()
        if i%100==0 or i==1499:curve.append([i+1,float(loss.detach())])
    n.eval();return {"mu":mu,"sd":sd,**{k:v.detach().numpy().copy() for k,v in n.state_dict().items()}},curve
def student_model(w):
    n=ArrivalNet(len(w["mu"]));n.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in n.state_dict()});n.eval()
    def pred(x):
        with torch.no_grad():return np.clip(n(torch.from_numpy(((x-w["mu"])/w["sd"]).astype(np.float32))[None])[0].numpy()*(HI-LO)/2+(HI+LO)/2,LO,HI)
    return pred
def trial(args):
    cache,path,seed,mode,dyn,params,weights,*extra=args;torch.set_num_threads(1);e=create(cache,path,seed)
    forced=int(extra[0]) if extra else None
    rng=np.random.default_rng(seed+120000);category=(seed//2)%4 if forced is None else forced;distance=DIST[category]+rng.uniform(-.025,.025)
    warm=.45 if (seed//8)%2 else .12;advance(e,[warm,0,0],30)
    origin=e.data.qpos[:2].copy();heading=yaw(e);start_vel=float(np.linalg.norm(e.data.qvel[:2]));goal=origin+rot(heading)@np.array([distance,0.])
    predict=load_model(dyn) if mode=="teacher" else None
    student=student_model(weights) if mode=="student" else None
    status="TIMEOUT";trace=[];labels=[];cmds=[];stable=0;peak=0.;minup=1.
    for _ in range(20):
        x,p,base=goal_features(e,origin,heading,distance)
        if mode=="teacher":c,x=teacher(e,origin,heading,distance,predict,params)
        elif mode=="student":c=student(x)
        else:c=base
        _,rows=advance(e,c);cmds.append(np.asarray(c).tolist())
        labels.append((x.copy(),np.asarray(c,np.float32)))
        for row in rows:
            pos=np.array(row[:2]);local=rot(heading).T@(pos-origin);err=np.linalg.norm(pos-goal)
            peak=max(peak,float(local[0]-distance));minup=min(minup,row[4]);trace.append(row)
            good=err<.065 and abs(local[1])<.065 and abs(wrap(heading-row[2]))<.18 and row[3]<.12 and row[4]>.92
            stable=stable+1 if good else 0
        if minup<.55 or e.data.qpos[2]<.19:status="FALL";break
        if abs(rot(heading).T@(e.data.qpos[:2]-origin))[1]>.45:status="SIDE_EXIT";break
        if stable>=15:status="SUCCESS";break
        if peak>.70:status="OVERSHOOT";break
    d=e.data;err=float(np.linalg.norm(goal-d.qpos[:2]))
    result={"seed":seed,"category":category,"terrain":"fixed" if seed%2==0 else "irregular","distance_m":float(distance),"warm_command_mps":warm,
       "arm":mode,"initial_speed_mps":start_vel,"status":status,"success":status=="SUCCESS",
       "final_error_m":err,"final_speed_mps":float(np.linalg.norm(d.qvel[:2])),"peak_overshoot_m":max(0.,peak),
       "final_yaw_error_rad":abs(wrap(heading-yaw(e))),"native_substeps":e.substeps,"control_updates":len(trace),
       "commands":cmds,"trace":trace,"trace_sha256":digest(np.asarray(trace))}
    return result,labels if mode=="teacher" else []
def metrics(rows):
    def f(a):return {"n":len(a),"success":sum(i["success"] for i in a),"falls":sum(i["status"]=="FALL" for i in a),
      "exits":sum(i["status"]=="SIDE_EXIT" for i in a),"mean_final_error_m":float(np.mean([i["final_error_m"] for i in a])),
      "mean_peak_overshoot_m":float(np.mean([i["peak_overshoot_m"] for i in a])),
      "mean_final_speed_mps":float(np.mean([i["final_speed_mps"] for i in a]))}
    return {"all":f(rows),**{str(k):f([r for r in rows if r["category"]==k]) for k in range(4)}}
def gate(a,b):
    return a["all"]["success"]>b["all"]["success"] and all(a[k]["success"]>=b[k]["success"] and a[k]["falls"]<=b[k]["falls"] and a[k]["exits"]<=b[k]["exits"] for k in map(str,range(4)))
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    dyn=weights_from_file(ROOT/"models/terrain_motion_model_v11.npz")
    report={"scope":"native known short waypoint arrival; no tall obstacle or hardware claim; model-based teacher vs analytic vs imitation student","seeds":SEEDS,"target_distances_m":DIST,"teacher_grid":PARAMS,"development":{}}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def execute(split,mode,params=None,weights=None):
            result=list(pool.map(trial,[(cache,path,s,mode,dyn,params,weights) for s in SEEDS[split]]))
            rows=[r for r,l in result];return {"summary":metrics(rows),"trials":rows},result
        base,_=execute("development","baseline");report["development"]["baseline"]=base
        for i,p in enumerate(PARAMS):
            a,_=execute("development","teacher",p);report["development"][str(i)]=a;print("development",i,a["summary"],flush=True)
        candidates=[str(i) for i in range(len(PARAMS))]
        ok=[i for i in candidates if gate(report["development"][i]["summary"],base["summary"])]
        best=max(ok or candidates,key=lambda i:(report["development"][i]["summary"]["all"]["success"],-report["development"][i]["summary"]["all"]["falls"],-report["development"][i]["summary"]["all"]["mean_final_error_m"]))
        params=PARAMS[int(best)];report["chosen_teacher"]=int(best);report["development_gate"]=bool(ok)
        a,rs=execute("train","teacher",params)
        rows=[(r["seed"],i,x,c,r["success"]) for r,labels in rs for i,(x,c) in enumerate(labels)]
        data={k:np.asarray([r[i] for r in rows]) for i,k in enumerate(("seed","window","x","action","episode_success"))}
        np.savez_compressed(out/"train.npz",**data);w,curve=fit(data);np.savez_compressed(out/"student.npz",**w)
        report["train"]={**a,"labels":len(rows),"updates":1500,"curve":curve,"hashes":{k:digest(v) for k,v in data.items()}}
        print("train",a["summary"]["all"],len(rows),flush=True)
        for split in ("validation","test"):
            q={}
            for mode in ("baseline","teacher","student"):
                a,_=execute(split,mode,params,w);q[mode]=a;print(split,mode,a["summary"],flush=True)
            report[split]=q;report[split+"_gates"]={m:gate(q[m]["summary"],q["baseline"]["summary"]) for m in ("teacher","student")}
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        report["isolated_candidates_passed"]={m:bool(report["development_gate"] and report["validation_gates"][m] and report["test_gates"][m]) for m in ("teacher","student")}
        report["route_promotion"]=False
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
def medium_only(cache,ref,source,out,workers):
    """Hypothesis after first evaluation: only known 0.345–0.395 m arrivals.
    Freeze both candidates and target domain; use wholly new cohorts.
    """
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    old=json.loads((source/"report.json").read_text());params=PARAMS[old["chosen_teacher"]]
    dyn=weights_from_file(ROOT/"models/terrain_motion_model_v11.npz");w=weights_from_file(source/"student.npz")
    seeds={"validation":list(range(13600,13612)),"test":list(range(13700,13720))}
    report={"scope":"post-original restricted medium-short waypoint hypothesis, frozen candidates, fresh seeds; no route claim","seeds":seeds,"distance_range_m":[.345,.395],"params":params}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,ss in seeds.items():
            q={}
            for mode in ("baseline","teacher","student"):
                rs=list(pool.map(trial,[(cache,path,s,mode,dyn,params,w,1) for s in ss]));rows=[r for r,_ in rs]
                # Each trial is restricted to one distance family, no undefined group metrics.
                val={"n":len(rows),"success":sum(r["success"] for r in rows),"falls":sum(r["status"]=="FALL" for r in rows),"exits":sum(r["status"]=="SIDE_EXIT" for r in rows),"mean_final_error_m":float(np.mean([r["final_error_m"] for r in rows])),"mean_final_speed_mps":float(np.mean([r["final_speed_mps"] for r in rows])),"mean_peak_overshoot_m":float(np.mean([r["peak_overshoot_m"] for r in rows]))}
                q[mode]={"summary":val,"trials":rows};print(split,mode,val,flush=True)
            report[split]=q;b=q["baseline"]["summary"]
            report[split+"_gates"]={m:q[m]["summary"]["success"]>b["success"] and q[m]["summary"]["falls"]<=b["falls"] and q[m]["summary"]["exits"]<=b["exits"] for m in ("teacher","student")}
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        report["restricted_candidates_passed"]={m:report["validation_gates"][m] and report["test_gates"][m] for m in ("teacher","student")}
        report["route_promotion"]=False
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2);p.add_argument("--medium-only-from",type=Path);a=p.parse_args();medium_only(a.cache,a.reference_cache,a.medium_only_from,a.output,a.workers) if a.medium_only_from else run(a.cache,a.reference_cache,a.output,a.workers)
