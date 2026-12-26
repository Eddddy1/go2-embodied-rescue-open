# SPDX-License-Identifier: Apache-2.0
"""Learn short-horizon lateral body envelope from native MuJoCo gait data.

Simulation-only diagnostic. Conservative transformed collision-geom AABBs sampled
at 2 ms, not exact swept surfaces or a safety guarantee. Group-by-seed split,
training-only fitting, validation-only episode-wise calibration, frozen test.
"""
import argparse, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco
import torch
from benchmark.fetch_assets import ROOT, ensure_assets
from benchmark.physics_benchmark import DEFAULT, DECIMATION, STEP
from training_public.rough_reference_v04 import ReferenceTerrain, fetch_reference, C as RC
from training_public.terrain_distill_v04 import C as PRIOR

SPLITS = {"train": list(range(10300,10332)),
          "validation": list(range(10400,10416)),
          "test": list(range(10500,10524))}
WINDOW = 20  # 0.4 s
NW = 7
BUDGETS = np.array([.25,.30,.35,.40,.45,.50,.60,.70,.80])
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class Envelope:
    def __init__(self, m):
        self.ids=np.flatnonzero((m.geom_bodyid>0)&((m.geom_contype!=0)|(m.geom_conaffinity!=0)))
        if not len(self.ids):raise ValueError("missing collidable robot geometry")
        self.box=m.geom_aabb[self.ids].copy()
        if self.box.shape!=(len(self.ids),6) or np.any(self.box[:,3:]<0) or not np.isfinite(self.box).all():
            raise ValueError("invalid collision AABB")
    def bounds(self,d):
        R=d.geom_xmat[self.ids].reshape(-1,3,3)
        center=d.geom_xpos[self.ids]+np.einsum('nij,nj->ni',R,self.box[:,:3])
        half=np.einsum('nij,nj->ni',np.abs(R),self.box[:,3:])
        lo=(center-half).min(0);hi=(center+half).max(0)
        return lo,hi
    def lateral(self,d,y):
        lo,hi=self.bounds(d)
        return np.maximum(0.,np.array([y-lo[1],hi[1]-y]))

class Probe(ReferenceTerrain):
    def __init__(self,cache,mode,path):
        self.cmd=np.zeros(3);self.sampling=False
        super().__init__(cache,mode,path,PRIOR["joint_order"])
        self.envelope=Envelope(self.model)
        self.lo_lim,self.hi_lim=self.model.jnt_range[[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in __import__("benchmark.physics_benchmark",fromlist=["NAMES"]).NAMES]].T
    def proprio(self):
        o,R,v=super().proprio()
        o[6:9]=self.cmd*min(1.,self.t/25.)
        return o,R,v
    def advance(self):
        d,m=self.data,self.model
        ob=self.reference_observation();raw=self.reference_action(ob)
        self.reference_last=raw.astype(np.float32).copy()
        mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy()
        target=np.clip(DEFAULT+RC["action_scale_rad"]*mapped,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            vel=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*vel
            effort=RC["actuator_effort_limit_Nm"];limit=RC["actuator_velocity_limit_rad_s"]
            low=np.clip(-effort*(1+vel/limit),-effort,0.);hi=np.clip(effort*(1-vel/limit),0.,effort)
            d.ctrl[self.aids]=np.clip(np.clip(tau,low,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d)
            self.substeps+=1
            if self.sampling:
                mujoco.mj_kinematics(m,d)
                self.peak=np.maximum(self.peak,self.envelope.lateral(d,self.origin_y))
        self.t+=1

def worker(task):
    cache,path,seed,*extra=task
    stress=bool(extra and extra[0])
    torch.set_num_threads(1)
    mode="fixed" if seed%2==0 else "irregular"
    rng=np.random.default_rng(seed+200000)
    e=Probe(cache,mode,path);e.reset(seed=seed);e.substeps=0
    e.cmd=np.array([.35,0.,0.])
    for _ in range(25):e.advance()
    rows=[];d=e.data
    for k in range(NW):
        if k%3==0:cmd=np.array([rng.uniform(.18,.65),0.,rng.uniform(-.12,.12)])
        elif k%3==1:cmd=np.array([rng.uniform(.10,.55),rng.choice([-1,1])*rng.uniform(.12,.38),rng.uniform(-.5,.5)])
        else:cmd=np.array([rng.uniform(.02,.35),rng.uniform(-.32,.32),rng.choice([-1,1])*rng.uniform(.4,.8)])
        if stress:
            cmd[0]=min(.85,cmd[0]*1.3);cmd[1]=np.clip(cmd[1]*1.35,-.46,.46);cmd[2]=np.clip(cmd[2]*1.4,-1.1,1.1)
        e.cmd=cmd.copy()
        mujoco.mj_kinematics(e.model,d)
        origin=d.qpos[:2].copy();initial=e.envelope.lateral(d,origin[1])
        o,R,vel=e.proprio();yaw=np.arctan2(R[1,0],R[0,0])
        # 45D native proprio + local-yaw sine/cosine, world planar velocity,
        # current collision AABB extents, root height, 6 measured terrain rays.
        hx=e.heights()
        x=np.r_[o,np.sin(yaw),np.cos(yaw),d.qvel[:2],initial,d.qpos[2],hx].astype(np.float32)
        # Baseline: current envelope; measured + requested velocity extrapolation.
        desired=(R@np.r_[cmd[:2],0.])[1]
        shift=.4*(.5*d.qvel[1]+.5*desired)
        kinematic=initial+np.array([max(0.,-shift),max(0.,shift)])
        e.sampling=True;e.origin_y=origin[1];e.peak=initial.copy();valid=True
        for _ in range(WINDOW):
            e.advance()
            if not np.isfinite(d.qpos).all() or not np.isfinite(e.peak).all():valid=False;break
        e.sampling=False
        fell=bool(d.xmat[e.base,8]<.55 or d.qpos[2]<.19)
        if not valid:break
        rows.append(dict(seed=seed,mode=mode,k=k,x=x,actual=e.peak.copy(),static=initial,kinematic=kinematic,
                         command=cmd,origin=origin,final=d.qpos[:2].copy(),fell=fell))
        if fell or abs(d.qpos[1])>1.4 or d.qpos[0]>4.8:break
    return dict(seed=seed,mode=mode,rows=rows,substeps=e.substeps,collider_ids=e.envelope.ids.tolist())

def arrays(episodes):
    rows=[r for e in episodes for r in e["rows"]]
    return {k:np.asarray([r[k] for r in rows]) for k in ("seed","k","x","actual","static","kinematic","command","origin","final","fell")}
def calibrate(pred,target,seeds):
    # One max residual per independent held-out episode, then conservative max.
    # No guarantee for unseen command/terrain distributions.
    return float(max(0.,max(float(np.max((target-pred)[seeds==s])) for s in np.unique(seeds))))
def metrics(pred,data,margin=0.):
    y=data["actual"];p=pred+margin;seed=data["seed"];err=y-p
    # Directed clearance queries: actual swept AABB exceeds available clearance.
    target=y[:,:,None]>BUDGETS;admit=p[:,:,None]<=BUDGETS
    unsafe=int((target&admit).sum());total=int(target.sum())
    return {"windows":len(y),"episodes":len(np.unique(seed)),"miss_windows":int(np.any(err>1e-6,axis=1).sum()),
      "covered_episodes":sum(bool(np.max(err[seed==s])<=1e-6) for s in np.unique(seed)),
      "mae_m":float(np.mean(np.abs(y-p))),"mean_positive_excess_m":float(np.maximum(p-y,0.).mean()),
      "worst_underprediction_m":float(max(0.,err.max())),"clearance_queries":int(target.size),
      "unsafe_queries":total,"unsafe_admitted":unsafe,"safe_admitted":int((~target&admit).sum()),"admitted":int(admit.sum())}
class Net(torch.nn.Module):
    def __init__(self,n):
        super().__init__()
        self.m=torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.SiLU(),torch.nn.Linear(64,32),torch.nn.SiLU(),torch.nn.Linear(32,2))
    def forward(self,x):return self.m(x)
def fit(a):
    torch.manual_seed(1010);torch.set_num_threads(1)
    x=a["x"];y=a["actual"];mu=x.mean(0);sd=np.maximum(x.std(0),.03)
    tx=torch.from_numpy(((x-mu)/sd).astype(np.float32));ty=torch.from_numpy(y.astype(np.float32))
    net=Net(tx.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0001)
    rng=np.random.default_rng(1010);curve=[]
    for step in range(1200):
        ix=rng.integers(len(x),size=64);pred=net(tx[ix]);loss=torch.nn.functional.smooth_l1_loss(pred,ty[ix],beta=.03)
        opt.zero_grad();loss.backward();opt.step()
        if step%100==0 or step==1199:curve.append([step+1,float(loss.detach())])
    net.eval()
    def predict(t):
        with torch.no_grad():return np.maximum(0.,net(torch.from_numpy(((t["x"]-mu)/sd).astype(np.float32))).numpy())
    weights={"mu":mu,"sd":sd,**{k:v.detach().numpy() for k,v in net.state_dict().items()}}
    return predict,weights,curve
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    data={};episodes={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("train","validation","test"):
            # collect validation after fitting and test after calibrating below
            episodes[split]=list(pool.map(worker,[(cache,path,s) for s in SPLITS[split]]))
            data[split]=arrays(episodes[split]);print(split,len(data[split]["x"]),"windows",sum(e["substeps"] for e in episodes[split]),"native substeps",flush=True)
            np.savez_compressed(out/(split+".npz"),**data[split])
            if split=="train":
                predict,weights,curve=fit(data[split])
            if split=="validation":
                v=data[split];cal={k:calibrate(p,v["actual"],v["seed"]) for k,p in {"static":v["static"],"kinematic":v["kinematic"],"learned":predict(v)}.items()}
                np.savez_compressed(out/"envelope_model.npz",**weights,calibration_m=np.array(cal["learned"]))
    report={"scope":"future world-Y robot collision-AABB envelope, native gait, no obstacle route or physical guarantee",
    "split_seeds":SPLITS,"windows_per_episode":NW,"horizon_control_steps":WINDOW,"native_step_s":STEP/DECIMATION,
    "clearance_budgets_m":BUDGETS.tolist(),"train_updates":1200,"loss_curve":curve,"calibration_m":cal,
    "episodes":{s:[{**{k:v for k,v in e.items() if k!="rows"},"windows":len(e["rows"])} for e in es] for s,es in episodes.items()},
    "array_hashes":{s:{k:digest(v) for k,v in a.items()} for s,a in data.items()},"metrics":{}}
    for s,a in data.items():
        preds={"static":a["static"],"kinematic":a["kinematic"],"learned":predict(a)}
        report["metrics"][s]={k:{"raw":metrics(v,a),"calibrated":metrics(v,a,cal[k])} for k,v in preds.items()}
    print("calibration",cal,"test",report["metrics"]["test"],flush=True)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
def stress_test(cache,ref,source,out,workers,seed_start=10600):
    """Frozen model and validation offsets; unseen larger command range."""
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    seeds=list(range(seed_start,seed_start+24))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        es=list(pool.map(worker,[(cache,path,s,True) for s in seeds]))
    a=arrays(es);np.savez_compressed(out/"stress.npz",**a)
    original=json.loads((source/"report.json").read_text());cal=original["calibration_m"]
    with np.load(source/"envelope_model.npz",allow_pickle=False) as z:
        mu=z["mu"].copy();sd=z["sd"].copy();net=Net(len(mu));net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in net.state_dict()})
    net.eval()
    with torch.no_grad():
        pred=np.maximum(0.,net(torch.from_numpy(((a["x"]-mu)/sd).astype(np.float32))).numpy())
    preds={"static":a["static"],"kinematic":a["kinematic"],"learned":pred}
    # Declared after first stress diagnostic, tested independently on later
    # seed group. Abstention is query-level, not a physically verified stop.
    domain=(a["command"][:,0]<=.65+1e-8)&(np.abs(a["command"][:,1])<=.38+1e-8)&(np.abs(a["command"][:,2])<=.8+1e-8)
    target=a["actual"][:,:,None]>BUDGETS
    admission=(pred[:,:,None]+cal["learned"]<=BUDGETS)&domain[:,None,None]
    screening={"domain_windows":int(domain.sum()),"abstained_windows":int((~domain).sum()),
        "unsafe_queries":int(target.sum()),"unsafe_admitted":int((target&admission).sum()),
        "safe_admitted":int((~target&admission).sum()),"admitted":int(admission.sum())}
    rep={"domain_screening_posthoc_on_10600_only":seed_start==10600,
          "domain_screening":screening,"scope":"locked post-calibration shift test; larger commands, same fixed/irregular terrain families; not route test",
          "seeds":seeds,"command_multipliers":[1.3,1.35,1.4],"command_caps":[.85,.46,1.1],"calibration_m":cal,
          "episodes":[{**{k:v for k,v in e.items() if k!="rows"},"windows":len(e["rows"])} for e in es],
          "array_hashes":{k:digest(v) for k,v in a.items()},
          "metrics":{k:{"raw":metrics(v,a),"calibrated":metrics(v,a,cal[k])} for k,v in preds.items()}}
    (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n");print("stress",rep["metrics"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--stress-from",type=Path);p.add_argument("--stress-seed-start",type=int,default=10600)
    a=p.parse_args();stress_test(a.cache,a.reference_cache,a.stress_from,a.output,a.workers,a.stress_seed_start) if a.stress_from else run(a.cache,a.reference_cache,a.output,a.workers)
