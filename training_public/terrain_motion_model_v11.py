# SPDX-License-Identifier: Apache-2.0
"""Learn native 0.2s command response and evaluate predictive motion primitives.

The reference 235D gait is fixed. Learned short-horizon model selects high-level
bounded velocity commands; not a trained joint-level gait or safety guarantee.
Training, response validation/test and primitive validation/test use disjoint seeds.
"""
import argparse, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from benchmark.fetch_assets import ROOT, ensure_assets
from benchmark.physics_benchmark import STEP
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_envelope_v10 import Probe, digest

H=10;DT=H*STEP
RESPONSE={"train":list(range(11000,11040)),"validation":list(range(11040,11056)),"test":list(range(11060,11080))}
PRIM={"validation":list(range(12200,12212)),"test":list(range(12300,12324))}
TASKS=("straight","turn","brake")
LO=np.array([-.25,-.35,-.85]);HI=np.array([.72,.35,.85])
def wrap(a):return math.atan2(math.sin(a),math.cos(a))
def yaw(e):
    r=e.data.xmat[e.base].reshape(3,3);return math.atan2(r[1,0],r[0,0])
def rot(a):return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
def get_x(e,cmd):
    o,R,v=e.proprio();o=o.copy();o[6:9]=cmd
    return np.r_[o,v[3:6],e.data.qpos[2],e.heights()].astype(np.float32)
def advance(e,cmd,n=H):
    e.cmd=np.asarray(cmd).copy();d=e.data;pos=d.qpos[:2].copy();psi=yaw(e);minup=1.
    path=[]
    for i in range(n):
        e.advance();minup=min(minup,float(d.xmat[e.base,8]))
        path.append([float(d.qpos[0]),float(d.qpos[1]),yaw(e),float(np.linalg.norm(d.qvel[:2])),float(d.xmat[e.base,8])])
        if not np.isfinite(d.qpos).all():raise FloatingPointError("nonfinite native state")
    R=rot(psi);delta=R.T@(d.qpos[:2]-pos);vel=R.T@d.qvel[:2]
    _,_,v=e.proprio()
    y=np.r_[delta,wrap(yaw(e)-psi),vel,v[2],minup].astype(np.float32)
    return y,path

def create(cache,path,seed):
    e=Probe(cache,"fixed" if seed%2==0 else "irregular",path);e.reset(seed=seed);e.substeps=0
    return e

def response_worker(task):
    cache,path,seed=task;torch.set_num_threads(1)
    rng=np.random.default_rng(seed+78300);e=create(cache,path,seed)
    advance(e,[.3,0,0],25);rows=[]
    # Distinct command regimes: straight, yaw, brake, strafe and general.
    for i in range(14):
        j=i%5
        if j==0:c=[rng.uniform(.25,.72),rng.uniform(-.08,.08),rng.uniform(-.15,.15)]
        elif j==1:c=[rng.uniform(0,.16),rng.uniform(-.12,.12),rng.choice([-1,1])*rng.uniform(.35,.85)]
        elif j==2:c=[rng.uniform(-.25,.1),rng.uniform(-.15,.15),rng.uniform(-.35,.35)]
        elif j==3:c=[rng.uniform(0,.45),rng.uniform(-.35,.35),rng.uniform(-.5,.5)]
        else:c=rng.uniform(LO,HI)
        c=np.asarray(c,np.float32);x=get_x(e,c);y,_=advance(e,c)
        rows.append((seed,i,x,y,c))
        if y[-1]<.55 or e.data.qpos[2]<.19 or np.linalg.norm(e.data.qpos[:2])>4.:break
    return rows,e.substeps

def data_of(result):
    rows=[r for a,_ in result for r in a];return {k:np.asarray([r[i] for r in rows]) for i,k in enumerate(("seed","window","x","y","cmd"))}
class Response(torch.nn.Module):
    def __init__(self,n):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(n,96),torch.nn.SiLU(),torch.nn.Linear(96,64),torch.nn.SiLU(),torch.nn.Linear(64,7))
    def forward(self,x):return self.net(x)
def fit(a):
    torch.manual_seed(111);torch.set_num_threads(1);rng=np.random.default_rng(111)
    x=a["x"];y=a["y"];mu=x.mean(0);sd=np.maximum(x.std(0),.03);ym=y.mean(0);ys=np.maximum(y.std(0),.025)
    tx=torch.from_numpy(((x-mu)/sd).astype(np.float32));ty=torch.from_numpy(((y-ym)/ys).astype(np.float32))
    net=Response(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0001);curve=[]
    for i in range(1800):
        ix=rng.integers(len(x),size=64);loss=torch.nn.functional.smooth_l1_loss(net(tx[ix]),ty[ix],beta=.3)
        opt.zero_grad();loss.backward();opt.step()
        if i%100==0 or i==1799:curve.append([i+1,float(loss.detach())])
    net.eval();return {"mu":mu,"sd":sd,"ym":ym,"ys":ys,**{k:v.detach().numpy().copy() for k,v in net.state_dict().items()}},curve
def load_model(weights):
    net=Response(len(weights["mu"]));net.load_state_dict({k:torch.from_numpy(weights[k].copy()) for k in net.state_dict()});net.eval()
    def pred(x):
        with torch.no_grad():return net(torch.from_numpy(((x-weights["mu"])/weights["sd"]).astype(np.float32))).numpy()*weights["ys"]+weights["ym"]
    return pred
def kinematic(a):
    # Nominal velocity/yaw command integrated over the hold, no learned correction.
    c=a["cmd"];return np.c_[c[:,:2]*DT,c[:,2]*DT,c[:,:2],c[:,2],np.ones(len(c))]
def errors(p,a):
    er=np.abs(p-a["y"]);return dict(samples=len(p),mae=er.mean(0).tolist(),mean_planar_endpoint_m=float(np.linalg.norm(p[:,:2]-a["y"][:,:2],axis=1).mean()))
def target_cmd(task,e,origin,heading,target_heading):
    d=e.data;psi=yaw(e);r=rot(psi);p=rot(heading).T@(d.qpos[:2]-origin)
    err=wrap(target_heading-psi)
    if task=="straight":
        world=rot(heading)@np.array([np.clip(1.5*(.9-p[0]),-.20,.64),np.clip(-1.6*p[1],-.24,.24)])
    elif task=="turn":
        world=np.clip((origin-d.qpos[:2])*1.25,-.18,.18)
    else:
        # Plain baseline brakes via zero commanded speed; no target-position return.
        world=np.zeros(2)
    c=np.r_[r.T@world,np.clip(1.9*err,-.8,.8)];return np.clip(c,LO,HI)
def choose(e,wanted,predict,mode):
    if mode=="baseline":return wanted
    grids=[np.unique(np.clip([0.,wanted[0],wanted[0]-.23,wanted[0]+.23],LO[0],HI[0])),
           np.unique(np.clip([0.,wanted[1],wanted[1]-.16,wanted[1]+.16],LO[1],HI[1])),
           np.unique(np.clip([0.,wanted[2],wanted[2]-.3,wanted[2]+.3],LO[2],HI[2]))]
    commands=np.stack(np.meshgrid(*grids,indexing="ij"),-1).reshape(-1,3)
    x=np.repeat(get_x(e,wanted)[None],len(commands),axis=0);x[:,6:9]=commands
    p=predict(x);desired=np.r_[wanted[:2]*DT,wanted[2]*DT,wanted[:2],wanted[2]]
    scale=np.array([.065,.055,.10,.32,.23,.45])
    cost=np.mean(((p[:,:6]-desired)/scale)**2,axis=1)
    reg=.12 if mode=="predictive" else .45
    cost+=reg*np.mean(((commands-wanted)/np.array([.4,.3,.6]))**2,axis=1)+20*np.maximum(.88-p[:,6],0.)**2
    return commands[int(np.argmin(cost))]
def trial(item):
    cache,path,seed,mode,weights=item;torch.set_num_threads(1);e=create(cache,path,seed)
    task=TASKS[seed%3];predict=None if mode=="baseline" else load_model(weights)
    advance(e,[.55 if task=="brake" else .15,0,0],30)
    origin=e.data.qpos[:2].copy();heading=yaw(e)
    target=heading+(.70 if seed%2==0 else -.70) if task=="turn" else heading
    start_speed=float(np.linalg.norm(e.data.qvel[:2]));stable=0;minup=1.;peak=0.;history=[];commands=[];status="TIMEOUT"
    max_windows=18 if task=="straight" else 14 if task=="turn" else 9
    for k in range(max_windows):
        wanted=target_cmd(task,e,origin,heading,target)
        active_mode=("predictive" if task=="turn" else "baseline") if mode=="turn_only" else mode
        c=choose(e,wanted,predict,active_mode);_,path_rows=advance(e,c);commands.append([wanted.tolist(),c.tolist()])
        for row in path_rows:
            pos=np.array(row[:2]);disp=rot(heading).T@(pos-origin);angle=abs(wrap(target-row[2]))
            peak=max(peak,float(np.linalg.norm(pos-origin)));minup=min(minup,row[4]);history.append(row)
            if task=="straight":good=abs(disp[0]-.9)<.14 and abs(disp[1])<.16 and angle<.23 and row[3]<.16
            elif task=="turn":good=angle<.15 and np.linalg.norm(disp)<.26 and row[3]<.16
            else:good=row[3]<.15 and angle<.23 and peak<.30
            stable=stable+1 if good and row[4]>.91 else 0
        if minup<.55:status="FALL";break
        if stable>=15:status="SUCCESS";break
        if peak>1.8:status="EXCESS_TRAVEL";break
    d=e.data;p=rot(heading).T@(d.qpos[:2]-origin);angle=abs(wrap(target-yaw(e)))
    return {"seed":seed,"terrain":"fixed" if seed%2==0 else "irregular","task":task,"arm":mode,
      "status":status,"success":status=="SUCCESS","initial_speed_mps":start_speed,"final_speed_mps":float(np.linalg.norm(d.qvel[:2])),
      "final_heading_error_rad":angle,"final_local_xy":p.tolist(),"peak_travel_m":peak,"min_upright":minup,
      "control_updates_post_warmup":len(history),"native_substeps":e.substeps,"commands":commands,"trace":history,
      "trace_sha256":digest(np.asarray(history))}
def summarize(rows):
    def part(a):
        return {"n":len(a),"success":sum(x["success"] for x in a),"falls":sum(x["status"]=="FALL" for x in a),
        "mean_heading_error_rad":float(np.mean([x["final_heading_error_rad"] for x in a])),
        "mean_final_speed_mps":float(np.mean([x["final_speed_mps"] for x in a])),
        "mean_peak_travel_m":float(np.mean([x["peak_travel_m"] for x in a])),
        "mean_abs_cross_m":float(np.mean([abs(x["final_local_xy"][1]) for x in a]))}
    return {"all":part(rows),**{t:part([x for x in rows if x["task"]==t]) for t in TASKS}}
def gate(a,b):
    return a["all"]["success"]>b["all"]["success"] and all(a[t]["success"]>=b[t]["success"] and a[t]["falls"]<=b[t]["falls"] for t in TASKS)
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    report={"scope":"native reference gait with learned short-horizon high-level command selection, not joint-level learning or safety claim","response_seeds":RESPONSE,"primitive_seeds":PRIM,"hold_s":DT,"response":{},"primitives":{}}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,seeds in RESPONSE.items():
            rs=list(pool.map(response_worker,[(cache,path,s) for s in seeds]));a=data_of(rs);np.savez_compressed(out/(split+".npz"),**a)
            if split=="train":
                w,curve=fit(a);predict=load_model(w);np.savez_compressed(out/"motion_model.npz",**w);report["train_updates"]=1800;report["curve"]=curve
            report["response"][split]={"samples":len(a["x"]),"native_substeps":sum(s for _,s in rs),"kinematic":errors(kinematic(a),a),"learned":errors(predict(a["x"]),a),"hashes":{k:digest(v) for k,v in a.items()}}
            print(split,report["response"][split],flush=True)
        for split,seeds in PRIM.items():
            modes=("baseline","predictive","conservative") if split=="validation" else ("baseline",report["selected_arm"])
            # If validation fails, still evaluate the best candidate diagnostically,
            # never promote it based on holdout alone.
            for mode in dict.fromkeys(modes):
                rows=list(pool.map(trial,[(cache,path,s,mode,w) for s in seeds]));summary=summarize(rows)
                report["primitives"].setdefault(split,{})[mode]={"summary":summary,"trials":rows}
                print(split,mode,summary,flush=True)
            if split=="validation":
                q=report["primitives"][split];base=q["baseline"]["summary"]
                rank=lambda m:(q[m]["summary"]["all"]["success"],-q[m]["summary"]["all"]["falls"],-q[m]["summary"]["all"]["mean_final_speed_mps"])
                eligible=[m for m in ("predictive","conservative") if gate(q[m]["summary"],base)]
                report["selected_arm"]=max(eligible or ["predictive","conservative"],key=rank);report["validation_gate"]=bool(eligible)
            else:
                q=report["primitives"][split];report["test_gate"]=gate(q[report["selected_arm"]]["summary"],q["baseline"]["summary"]);report["promotion"]=bool(report["validation_gate"] and report["test_gate"])
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
def turn_only(cache,ref,source,out,workers):
    """Post-original diagnostic hypothesis: learned adapter for turning ONLY.
    Freeze the candidate and test fresh groups; prior holdouts not reused.
    """
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(source/"motion_model.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    seeds={"validation":list(range(12400,12412)),"test":list(range(12500,12524))}
    report={"scope":"turn-only learned command adapter, pre-fixed from earlier diagnostics, new independent matched cohorts; no route claim","seeds":seeds,"primitives":{}}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,ss in seeds.items():
            q={}
            for mode in ("baseline","turn_only"):
                rows=list(pool.map(trial,[(cache,path,s,mode,w) for s in ss]))
                q[mode]={"summary":summarize(rows),"trials":rows};print(split,mode,q[mode]["summary"],flush=True)
            # Nonturn controls are literally unmodified; verify physical trace identity.
            assert all(a["trace_sha256"]==b["trace_sha256"] for a,b in zip(q["baseline"]["trials"],q["turn_only"]["trials"]) if a["task"]!="turn")
            report["primitives"][split]=q
            report[split+"_gate"]=gate(q["turn_only"]["summary"],q["baseline"]["summary"])
            if split=="test":report["isolated_turn_gate"]=bool(report["validation_gate"] and report["test_gate"])
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2);p.add_argument("--turn-only-from",type=Path);a=p.parse_args();turn_only(a.cache,a.reference_cache,a.turn_only_from,a.output,a.workers) if a.turn_only_from else run(a.cache,a.reference_cache,a.output,a.workers)
