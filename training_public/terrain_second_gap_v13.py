# SPDX-License-Identifier: Apache-2.0
"""Original second gap: penetration-free initial state audit and native branch teacher.

Isolated entry-pose task, not autonomous full route. Initialization occurs before
time zero. Matched corrected-state base/student use same pose & terrain. Offline
branch simulations only for train action labels; live execution never resets.
"""
import argparse,json,math,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch,mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_gap_probe_v12 import GapProbe,ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import get_x,yaw,rot,wrap
from training_public.terrain_envelope_v10 import digest
from training_public import terrain_obstacle_route_v09 as v9
SPLITS={"train":list(range(13900,13908)),"validation":list(range(13920,13926)),"test":list(range(13940,13948))}
H=8;MAX=36
# command speed, centering gain, lateral velocity damping, yaw gain
CLASSES=[(.42,2.3,0.,2.),(.62,2.3,.25,2.),(.72,1.8,.22,2.4),(.52,3.2,.45,2.5),(.32,2.8,.50,2.5),(.0,0.,0.,0.)]
STATE=mujoco.mjtState.mjSTATE_INTEGRATION

def min_ground_dist(e):
    m,d=e.model,e.data
    return min([float(c.dist) for c in d.contact[:d.ncon] if (m.geom_bodyid[c.geom1]==0)!=(m.geom_bodyid[c.geom2]==0)] or [0.])
def init(e,side,correct):
    d=e.data;m=e.model;cx,cy,hx,hy,_=v9.BOXES[1];center=(cy+side*hy+side*.8)/2
    d.qpos[:3]=[cx-hx-.57,center,.34];d.qpos[3:7]=[1,0,0,0];d.qpos[e.qa]=DEFAULT;d.qvel[:]=0;d.ctrl[:]=0;d.xfrc_applied[:]=0
    mujoco.mj_forward(m,d);initial=min_ground_dist(e);raised=0.
    if correct:
        for _ in range(30):
            pen=min_ground_dist(e)
            if pen>=-.001:break
            dz=max(.002,min(.025,-pen+.002));d.qpos[2]+=dz;raised+=dz;mujoco.mj_forward(m,d)
            if raised>.18:raise ValueError("could not find nonpenetrating pose")
        if min_ground_dist(e)<-.001:raise ValueError("penetration correction failed")
    e.reference_last[:]=0;e.last[:]=0;e.cmd=np.zeros(3);e.t=0;e.substeps=0;e.max_edge=0.;e.peak_force=0.
    return center,cx+hx+.42,initial,raised,min_ground_dist(e)

def snapshot(e):
    a=np.zeros(mujoco.mj_stateSize(e.model,STATE));mujoco.mj_getState(e.model,e.data,a,STATE)
    return (a,e.reference_last.copy(),e.last.copy(),e.cmd.copy(),e.t,e.substeps,e.max_edge,e.peak_force)
def restore(e,s):
    a,rl,last,cmd,t,n,edge,force=s
    mujoco.mj_setState(e.model,e.data,a,STATE);mujoco.mj_forward(e.model,e.data)
    e.reference_last=rl.copy();e.last=last.copy();e.cmd=cmd.copy();e.t=t;e.substeps=n;e.max_edge=edge;e.peak_force=force
    ar=np.zeros_like(a);mujoco.mj_getState(e.model,e.data,ar,STATE)
    if not np.array_equal(ar,a):raise RuntimeError("integration state did not restore exactly")
def command(e,center,k):
    vx,kp,kd,ky=CLASSES[int(k)];psi=yaw(e);vy=float(e.data.qvel[1])
    if k==5:return np.zeros(3)
    world=np.array([vx,np.clip(kp*(center-e.data.qpos[1])-kd*vy,-.20,.20)])
    return np.r_[rot(psi).T@world,np.clip(ky*wrap(-psi),-.7,.7)]
def obs(e,center,target):
    lo,hi=e.envelope.bounds(e.data)
    return np.r_[get_x(e,command(e,center,0)),center-e.data.qpos[1],target-e.data.qpos[0],.8+lo[1],.8-hi[1]].astype(np.float32)
def execute(e,center,k,n=H):
    status="RUNNING";trace=[]
    for _ in range(n):
        e.cmd=command(e,center,k)
        try:e.advance()
        except CollisionStop:status="CONTACT";break
        except ClearanceStop:status="BODY_CLEARANCE_EXIT";break
        d=e.data;up=float(d.xmat[e.base,8]);trace.append([float(d.time),float(d.qpos[0]),float(d.qpos[1]),up,yaw(e),float(np.linalg.norm(d.qvel[:2])),e.max_edge])
        if up<.55 or d.qpos[2]<.19:status="FALL";break
    return status,trace
def teacher(e,center,target):
    s=snapshot(e);x=float(e.data.qpos[0]);scores=[];counts=[]
    for k in range(len(CLASSES)):
        restore(e,s);n0=e.substeps;status,trace=execute(e,center,k);d=e.data
        # Optimize physically measured contact/clearance failures, forward progress,
        # centered passage and upright. No external wrench or unobserved future feature.
        success=1. if status=="RUNNING" else 0.
        scores.append(10*success+4*(float(d.qpos[0])-x)-abs(float(d.qpos[1])-center)-.12*abs(yaw(e))-2*max(0.,e.max_edge-.75)-.4*max(0.,.9-float(d.xmat[e.base,8])))
        counts.append(e.substeps-n0)
    restore(e,s)
    return int(np.argmax(scores)),np.asarray(scores,np.float32),sum(counts)
class Net(torch.nn.Module):
    def __init__(self,n):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.Tanh(),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,len(CLASSES)))
    def forward(self,x):return self.net(x)
def fit(a):
    torch.manual_seed(1300);torch.set_num_threads(1);rng=np.random.default_rng(1300)
    x=a["x"];mu=x.mean(0);sd=np.maximum(x.std(0),.025);xx=torch.from_numpy(((x-mu)/sd).astype(np.float32));yy=torch.from_numpy(a["action"].astype(np.int64))
    n=Net(x.shape[1]);op=torch.optim.AdamW(n.parameters(),lr=.0015,weight_decay=.0001);curve=[]
    for i in range(1000):
        ix=rng.integers(len(x),size=64);loss=torch.nn.functional.cross_entropy(n(xx[ix]),yy[ix]);op.zero_grad();loss.backward();op.step()
        if i%100==0 or i==999:curve.append([i+1,float(loss.detach())])
    return {"mu":mu,"sd":sd,**{k:v.detach().numpy().copy() for k,v in n.state_dict().items()}},curve
def predictor(w):
    n=Net(len(w["mu"]));n.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in n.state_dict()});n.eval()
    def fn(x):
        with torch.no_grad():return int(n(torch.from_numpy(((x-w["mu"])/w["sd"]).astype(np.float32))[None]).argmax())
    return fn
def worker(task):
    cache,ref,seed,side,mode,weights=task;torch.set_num_threads(1)
    with (cache/".v13_gap_build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        e=GapProbe(cache,"fixed" if seed%2==0 else "irregular",ref);e.reset(seed=seed)
        fcntl.flock(lock,fcntl.LOCK_UN)
    center,target,pen,raised,post=init(e,side,mode!="legacy");origin=e.data.qpos[:2].copy()
    pred=predictor(weights) if mode=="student" else None;labels=[];actions=[];trace=[];branch=0;status="TIMEOUT";passed=False;stable=0
    for i in range(MAX):
        if e.data.qpos[0]>=target:passed=True
        if passed:k=5
        elif mode=="teacher":
            x=obs(e,center,target);k,s,c=teacher(e,center,target);branch+=c;labels.append((x,k,s))
        elif mode=="student":k=pred(obs(e,center,target))
        else:k=0
        actions.append(k);st,rows=execute(e,center,k);trace+=rows
        if st!="RUNNING":status=st;break
        for row in rows:
            if row[1]>=target:passed=True
            stable=stable+1 if passed and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
        if stable>=15:status="SUCCESS";break
    r={"seed":seed,"side":side,"terrain":"fixed" if seed%2==0 else "irregular","arm":mode,"initial_xy":origin.tolist(),"target_x_m":target,
       "initial_min_ground_contact_m":pen,"height_correction_m":raised,"corrected_min_ground_contact_m":post,
       "success":status=="SUCCESS","status":status,"passed_x":passed,"final_xy":e.data.qpos[:2].tolist(),
       "peak_body_edge_m":e.max_edge,"peak_obstacle_force_N":e.peak_force,"branch_substeps":branch,"live_substeps":e.substeps,
       "actions":actions,"trace":trace,"trace_sha256":digest(np.asarray(trace))}
    return r,labels
def metrics(rows):
    def f(a):
        return {"n":len(a),"success":sum(r["success"] for r in a),"contacts":sum(r["status"]=="CONTACT" for r in a),
          "exits":sum(r["status"]=="BODY_CLEARANCE_EXIT" for r in a),"falls":sum(r["status"]=="FALL" for r in a),
          "mean_final_x":float(np.mean([r["final_xy"][0] for r in a])),"mean_initial_penetration_m":float(np.mean([r["initial_min_ground_contact_m"] for r in a])),
          "mean_height_correction_m":float(np.mean([r["height_correction_m"] for r in a]))}
    return {"all":f(rows),**{s:f([r for r in rows if r["side"]==k]) for k,s in [(-1,"negative"),(1,"positive")]},
            **{k:f([r for r in rows if r["terrain"]==k]) for k in ("fixed","irregular")}}
def gate(a,b):
    return a["all"]["success"]>b["all"]["success"] and all(a[k]["success"]>=b[k]["success"] and all(a[k][j]<=b[k][j] for j in ("contacts","exits","falls")) for k in ("negative","positive","fixed","irregular"))
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);ref=fetch_reference(ref)
    report={"scope":"isolated original second gap; legacy height vs corrected nonpenetrating initial state; native branch teacher only train; no live resets or route claim","seeds":SPLITS,"classes":CLASSES,"horizon_controls":H}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def evaluate(split,mode,w=None):
            result=list(pool.map(worker,[(cache,ref,s,side,mode,w) for s in SPLITS[split] for side in (-1,1)]))
            rows=[r for r,l in result];q={"summary":metrics(rows),"trials":rows}
            print(split,mode,q["summary"]["all"],flush=True);return q,result
        q,rs=evaluate("train","teacher")
        rows=[(r["seed"],r["side"],i,x,k,c) for r,ll in rs for i,(x,k,c) in enumerate(ll)]
        a={k:np.asarray([r[i] for r in rows]) for i,k in enumerate(("seed","side","window","x","action","scores"))}
        np.savez_compressed(out/"train.npz",**a)
        w,curve=fit(a);np.savez_compressed(out/"student.npz",**w)
        report["train"]={**q,"labels":len(rows),"class_counts":np.bincount(a["action"],minlength=len(CLASSES)).tolist(),"updates":1000,"loss_curve":curve,
          "array_hashes":{k:digest(v) for k,v in a.items()},"branch_substeps":sum(r["branch_substeps"] for r,l in rs),"live_substeps":sum(r["live_substeps"] for r,l in rs)}
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        for split in ("validation","test"):
            q={}
            for arm in ("legacy","corrected","student"):
                q[arm],_=evaluate(split,arm,w)
            report[split]=q;report[split+"_gate"]=gate(q["student"]["summary"],q["corrected"]["summary"])
            (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        report["isolated_gate"]=bool(report["validation_gate"] and report["test_gate"]);report["route_promotion"]=False
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
