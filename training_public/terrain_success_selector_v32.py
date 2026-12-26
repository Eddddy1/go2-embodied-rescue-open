# SPDX-License-Identifier: Apache-2.0
"""Learn a high-level first-gap envelope feedback selector from native successful reference passages."""
import argparse,hashlib,json,lzma
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,mujoco,torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public.terrain_envelope_v10 import digest
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_corridor_route_v27 as v27
C={"seed":320981,"train":{d:list(range(320700+20*i,320703+20*i)) for i,d in enumerate(v21.DOMAINS)},"validation":{d:list(range(320940+20*i,320942+20*i)) for i,d in enumerate(v21.DOMAINS)},"test":{d:list(range(321100+20*i,321102+20*i)) for i,d in enumerate(v21.DOMAINS)},"workers":3,"updates":1000,"margin_fallback":.04}
EXPERTS=("baseline","feedback_baseline","reacquire_baseline")
DIM=20;PHASES=("APPROACH","TRAVERSE","SECOND","GOAL")
def feature(e):
    d=e.data;lo,hi,mid,margin=v30.state(e);f,_=e.foot_info();psi=yaw(e)
    x=np.r_[d.qpos[0],v30.CENTER-d.qpos[1],np.sin(psi),np.cos(psi),d.qvel[:2],d.qvel[5],d.xmat[e.base,8],lo[1]-v30.LANE[0],v30.LANE[1]-hi[1],v30.CENTER-mid[1],hi[1]-lo[1],f[:,0]/40.,f[:,4]/.13].astype(np.float32)
    assert x.shape==(DIM,)
    return x
def alpha_rule(margin):return float(np.clip((.085-margin)/.065,0.,1.))
class Actor(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(DIM));self.register_buffer("std",torch.ones(DIM));self.net=nn.Sequential(nn.Linear(DIM,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,x):return torch.sigmoid(self.net((x-self.mean)/self.std)).squeeze(-1)
def load_actor(path):
    net=Actor();sd=net.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(sd):raise ValueError("schema")
        for k,v in sd.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=np.float32 or not np.isfinite(a).all() or (k=="std" and np.any(a<=0)):raise ValueError(k)
            sd[k]=torch.tensor(a)
    net.load_state_dict(sd);net.eval()
    def actor(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(DIM,) or not np.isfinite(x).all():return None
        with torch.no_grad():
            t=torch.from_numpy(x)
            if torch.max(torch.abs((t-net.mean)/net.std))>6.:return None
            return float(net(t[None])[0])
    return actor
def choose_alpha(e,actor):
    _,_,_,margin=v30.state(e);rule=alpha_rule(margin)
    if margin>=.11:return 0.,"outside_guard"
    x=feature(e);pred=actor(x)
    if pred is None or not np.isfinite(pred):return rule,"ood_fallback"
    if margin<C["margin_fallback"]:return max(rule,float(np.clip(pred,0,1))),"tight_margin_floor"
    return float(np.clip(pred,0,1)),"learned"
def first_prefix(e,actor):
    """Original approach, reacquire admission and strict exit; learned scalar only."""
    d=e.data;origin=d.qpos[:2].copy();goal=np.array([origin[0]+.10,v30.CENTER]);rows=[];commands=[];stable=0;entry=False;passed=False;hold=False;hold_stable=0
    diag={"approach_controls":0,"traverse_controls":0,"reacquire_entries":0,"reacquire_controls":0,"reacquire_releases":0,"entry_accepted":False,"entry_margin_m":None,"min_actual_lane_margin_m":None,"first_rear_clear":False,"approach_aligned":False,"guard_stop":False,"guard_controls":0,"learned_controls":0,"ood_fallback":0,"tight_margin_floor":0,"outside_guard":0}
    e.first_v30_diag=diag
    for _ in range(22):
        c=v14.approach(e,goal,"analytic",None);st,z=v14.move(e,c,10);rows+=z;commands.extend([c.tolist()]*len(z));diag["approach_controls"]+=len(z)
        if st!="RUNNING":return st,rows,commands
        if abs(d.qpos[1]-v30.CENTER)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:diag["approach_aligned"]=True;break
    else:return "APPROACH_TIMEOUT",rows,commands
    for _ in range(v30.TRAVERSE):
        lo,hi,mid,margin=v30.state(e);psi=yaw(e);old_ok=bool(abs(d.qpos[1]-v30.CENTER)<.085 and abs(psi)<.20);robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-v30.CENTER)<.08)
        if not entry:
            if not hold and d.qpos[0]>=v30.ENTRY_X-.07 and not robust_ok:hold=True;hold_stable=0;diag["reacquire_entries"]+=1
            if hold:
                if hi[0]>=v30.FACE_X-.02 and not robust_ok:diag["guard_stop"]=True;return "REALIGN_FRONT_GUARD",rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=v30.REACQUIRE_STABLE:hold=False;diag["reacquire_releases"]+=1
            if not hold and d.qpos[0]>=v30.ENTRY_X:
                if not old_ok or not robust_ok:hold=True;hold_stable=0;diag["reacquire_entries"]+=1
                else:entry=True;diag["entry_accepted"]=True;diag["entry_margin_m"]=margin
        if d.qpos[0]>=v14.TARGET1:passed=True
        base=np.array([.42,np.clip(2.3*(v30.CENTER-d.qpos[1]),-.14,.14)])
        if passed:c=np.r_[0.,0.,np.clip(-2*psi,-.6,.6)]
        elif hold:c=v30.first_command(e,False,True)
        else:
            alpha,mode=choose_alpha(e,actor);diag["learned_controls" if mode=="learned" else mode]+=1
            if alpha>0:
                vy=v27.project_velocity(3.5*(v30.CENTER-mid[1])-.5*d.qvel[1],lo,hi,v30.LANE,horizon=.2)
                world=np.array([.42-.06*alpha,(1-alpha)*base[1]+alpha*vy]);c=np.r_[rot(psi).T@world,np.clip(-(2+.6*alpha)*psi-.12*alpha*d.qvel[5],-.65,.65)];diag["guard_controls"]+=1
            else:c=np.r_[rot(psi).T@base,np.clip(-2*psi,-.6,.6)]
        st,z=v14.move(e,c,1);rows+=z;commands.append(np.asarray(c).tolist());diag["traverse_controls"]+=1;diag["reacquire_controls"]+=int(hold)
        lo,hi,mid,margin=v30.state(e)
        if hi[0]>=v30.FACE_X and lo[0]<=v30.FACE_REAR:diag["min_actual_lane_margin_m"]=margin if diag["min_actual_lane_margin_m"] is None else min(diag["min_actual_lane_margin_m"],margin)
        diag["first_rear_clear"]=bool(lo[0]>=v30.FACE_REAR+.02)
        if st!="RUNNING":return st,rows,commands
        if z:
            row=z[-1];stable=stable+1 if passed and diag["first_rear_clear"] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:return "SUCCESS",rows,commands
    return "GAP_TIMEOUT",rows,commands
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
def capture(e):
    a=np.empty(mujoco.mj_stateSize(e.model,STATE));mujoco.mj_getState(e.model,e.data,a,STATE);return a
def worker(task):
    cache,ref,seed,domain,arm,split,out,weight=task;torch.set_num_threads(1);oldprefix=v14.prefix;oldmove=v14.move;oldclass=v21.CourseProbe;holder=[]
    class Capture(oldclass):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);self.capture_stage="APPROACH";self.samples=[];holder.append(self)
        def advance(self):
            if split!="train":return super().advance()
            pre=capture(self);f,nf=self.foot_info();feat=feature(self);cmd=self.cmd.copy();psi=yaw(self);phase=self.capture_stage if self.course_phase=="PREFIX" else self.course_phase
            world=rot(psi)@cmd[:2]
            alpha=float(np.clip((.42-world[0])/.06,0,1))
            eligible=bool(phase=="TRAVERSE" and .355<=world[0]<=.425 and self.data.qpos[0]<v14.TARGET1 and np.isfinite(feat).all())
            n0=self.substeps
            try:return super().advance()
            finally:
                target=np.clip(DEFAULT+RC["action_scale_rad"]*self.last,self.lo_lim,self.hi_lim)
                self.samples.append({"state":pre,"next":capture(self),"feature":feat,"command":cmd.astype(np.float32),"mapped_action":self.last.astype(np.float32),"q_target":target.astype(np.float32),"final_ctrl":self.data.ctrl[self.aids].astype(np.float32),"foot":f.astype(np.float32),"nonfoot":float(nf),"phase":PHASES.index(phase),"alpha":alpha,"label_eligible":eligible,"substeps":self.substeps-n0})
    def move(e,c,n=1):
        e.capture_stage="APPROACH" if n==10 else "TRAVERSE"
        return oldmove(e,c,n)
    def prefix(e):
        if arm=="baseline":return oldprefix(e)
        if arm=="learned":return first_prefix(e,load_actor(weight))
        return v30.prefix(e,arm=="reacquire_baseline")
    v21.CourseProbe=Capture;v14.move=move;v14.prefix=prefix
    try:r=v21.worker((cache,ref,seed,domain,"baseline"))
    finally:v21.CourseProbe=oldclass;v14.move=oldmove;v14.prefix=oldprefix
    r["arm"]=arm;e=holder[0];r["first_feedback"]=getattr(e,"first_v30_diag",{})
    # Only genuine first- or full-goal-success trajectories eligible; all
    # other attempts are retained as outcome/trace hashes, not imitation labels.
    if split=="train":
        samples=e.samples;r["captured_controls"]=len(samples);r["eligible_reference"]=bool(r["first_status"]=="SUCCESS" and r["numeric_valid"]);r["dataset"]=[];r["label_controls"]=0
        if r["eligible_reference"] and samples:
            chain=np.asarray([q["state"] for q in samples]+[samples[-1]["next"]],np.float64)
            assert np.array_equal(chain[1:],np.asarray([q["next"] for q in samples])),"noncontinuous physical trajectory"
            folder=out/"reference";folder.mkdir(exist_ok=True);n=len(samples)
            data={k:np.asarray([q[k] for q in samples]) for k in samples[0] if k not in ("state","next")}
            r["label_controls"]=int(np.sum(data["label_eligible"]));r["initial_chain_sha256"]=digest(chain[0]);r["final_chain_sha256"]=digest(chain[-1])
            for start in range(0,n,300):
                stop=min(start+300,n);p=folder/f"{domain}_{seed}_{arm}_{start:04}.npz"
                np.savez_compressed(p,state_chain=chain[start:stop+1],**{k:x[start:stop] for k,x in data.items()})
                r["dataset"].append({"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"rows":stop-start,"bytes":p.stat().st_size})
    return r
def fit(rows,out):
    # Only successful first passages; full-course successful episodes weighted
    # twice, each eligible episode sampled first to balance trajectory length.
    refs=[];xs=[];ys=[];meta=[]
    for r in rows:
        if not r.get("eligible_reference") or not r.get("dataset"):continue
        x=[];y=[]
        for f in r["dataset"]:
            p=out/"reference"/f["file"];assert hashlib.sha256(p.read_bytes()).hexdigest()==f["sha256"]
            with np.load(p,allow_pickle=False) as z:
                ix=z["label_eligible"].astype(bool);x.append(z["feature"][ix]);y.append(z["alpha"][ix])
        x=np.concatenate(x).astype(np.float32);y=np.concatenate(y).astype(np.float32)
        if len(y):
            refs.append((x,y,2. if r["success"] else 1.));xs.append(x);ys.append(y)
            meta.append({"seed":r["seed"],"arm":r["arm"],"domain":r["domain"],"goal_success":bool(r["success"]),"labels":len(y),"positive_alpha":int(np.sum(y>.01))})
    if len(refs)<2:raise RuntimeError("insufficient actual successful references")
    x=np.concatenate(xs);y=np.concatenate(ys);torch.manual_seed(C["seed"]);net=Actor();rng=np.random.default_rng(C["seed"]);net.mean.copy_(torch.tensor(x).mean(0));net.std.copy_(torch.tensor(x).std(0).clamp_min(.025));opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003);losses=[]
    weights=np.array([w for _,_,w in refs]);weights/=weights.sum()
    for i in range(C["updates"]):
        idx=rng.choice(len(refs),size=32,p=weights);xb=[];yb=[]
        for j in idx:
            xx,yy,_=refs[j];k=rng.integers(len(yy));xb.append(xx[k]);yb.append(yy[k])
        xx=torch.tensor(np.asarray(xb));yy=torch.tensor(np.asarray(yb));pred=net(xx);loss=((1.+2.*yy)*(pred-yy)**2).mean();opt.zero_grad();loss.backward();opt.step()
        if i%100==0 or i==C["updates"]-1:losses.append([i+1,float(loss)])
    np.savez_compressed(out/"model.npz",**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    # Labels shard for exact regeneration and hash audit.
    labels=[]
    for i in range(0,len(y),5000):
        f=out/f"labels_{i//5000:02}.npz";np.savez_compressed(f,features=x[i:i+5000],alpha=y[i:i+5000]);labels.append({"file":f.name,"rows":len(y[i:i+5000]),"sha256":hashlib.sha256(f.read_bytes()).hexdigest()})
    return {"reference_episodes":len(refs),"goal_reference_episodes":sum(m["goal_success"] for m in meta),"labels":len(y),"positive_alpha":int(np.sum(y>.01)),"alpha_mean":float(np.mean(y)),"features_sha256":digest(x),"alpha_sha256":digest(y),"label_files":labels,"episodes":meta,"updates":C["updates"],"curve":losses}
def metrics(rows):
    return v30.stats(rows)
def gate(a,b):
    return v30.gate(a,b)
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("train","test"),default="train");a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(a.reference_cache);torch.set_num_threads(1)
    if a.mode=="train":
        a.output.mkdir(parents=True,exist_ok=False);tasks=[(cache,ref,s,d,arm,"train",a.output,None) for d,seeds in C["train"].items() for s in seeds for arm in EXPERTS];rows=[]
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for r in pool.map(worker,tasks):rows.append(r);print("train",r["seed"],r["arm"],r["first_status"],r["status"],r.get("label_controls"),flush=True)
        info=fit(rows,a.output)
        # Full receipts include complete v21 second/goal traces; retain failed attempts.
        report={"config":C,"arms":{k:metrics([r for r in rows if r["arm"]==k]) for k in EXPERTS},"fit":info,"trials":rows}
        (a.output/"training.json.xz").write_bytes(lzma.compress(json.dumps(report,separators=(",",":")).encode()));print("fit",info["reference_episodes"],info["goal_reference_episodes"],info["labels"],info["positive_alpha"],flush=True)
    split="validation" if a.mode=="train" else "test";arms=(*EXPERTS,"learned");tasks=[(cache,ref,s,d,arm,split,a.output,a.output/"model.npz") for d,seeds in C[split].items() for s in seeds for arm in arms]
    rr=[]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(worker,tasks):rr.append(r);print(split,r["seed"],r["arm"],r["first_status"],r["status"],flush=True)
    by={k:[r for r in rr if r["arm"]==k] for k in arms};assert all(v30.match_setup(by["baseline"],by[k]) for k in arms[1:]);common=[all(by[k][i]["numeric_valid"] for k in arms) for i in range(len(by["baseline"]))]
    metrics_all={k:metrics(v) for k,v in by.items()};metrics_common={k:metrics([r for i,r in enumerate(v) if common[i]]) for k,v in by.items()}
    passed=all(gate(q["learned"],q[k]) for q in (metrics_all,metrics_common) for k in EXPERTS)
    rep={"config":C,"split":split,"trials":rr,"all":metrics_all,"common":metrics_common,"common_n":sum(common),"gate":passed}
    (a.output/f"{split}.json.xz").write_bytes(lzma.compress(json.dumps(rep,separators=(",",":")).encode()));print(split,{k:z["all"] for k,z in metrics_all.items()},passed,flush=True)
if __name__=="__main__":main()
