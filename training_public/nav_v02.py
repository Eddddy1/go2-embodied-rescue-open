# SPDX-License-Identifier: Apache-2.0
"""Recurrent direct-command distillation from a map-free teacher; public simulations only.

Goal-frame polar scan is a deterministic coordinate transform, not an obstacle
decision. The learner directly emits bounded vx/vy/yaw rate. At runtime no
teacher, obstacle mask, side hysteresis or global map is evaluated.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training_public.nav_v01 import (ROOT, CFG, ANG, layout, rays_analytic, local_features, ReactiveGuidance,
                                      command, wrap, model_for, rollout, load_weights)
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session

C=json.loads((ROOT/"configs/learned_nav_v02.json").read_text())
SCALE=np.array([.55,.22,.8],np.float32)
def inputs(feat,previous):
    # Rotation aligns local range signal with the target bearing. Preserve raw sensor scan.
    ga=np.arctan2(feat[73],feat[72])
    indices=(np.arange(72)+ga*72/(2*np.pi))%72
    j=np.floor(indices).astype(int)%72; frac=indices-np.floor(indices)
    goal_scan=feat[j]*(1-frac)+feat[(j+1)%72]*frac
    return np.r_[feat[:72],goal_scan,np.cos(ga),np.sin(ga),feat[74],previous/SCALE].astype(np.float32)

class DirectGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(150,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.gru=nn.GRU(64,C["hidden"],batch_first=True)
        self.out=nn.Sequential(nn.Linear(C["hidden"],64),nn.SiLU(),nn.Linear(64,3),nn.Tanh())
        self.side=nn.Linear(C["hidden"],3)
    def forward(self,x,h=None):
        z,h=self.gru(self.encoder(x),h)
        return self.out(z),self.side(z),h
    def infer(self,feat,previous,h):
        x=torch.from_numpy(inputs(feat,previous))[None,None]
        out,_,h=self(x,h)
        return out[0,0].numpy()*SCALE,h

def save(model,path):
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
def load(path):
    net=DirectGRU();expected=net.state_dict()
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(expected):raise ValueError("checkpoint key mismatch")
        values={}
        for k,v in expected.items():
            a=f[k]
            if a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all():raise ValueError(k)
            values[k]=torch.from_numpy(a.copy())
    net.load_state_dict(values,strict=True)
    return net.eval()
def range_seeds(name):
    a,b=C[name];return range(a,b+1)

def kinematic(seed):
    rng=np.random.default_rng(seed);rows=[]
    boxes=layout(seed);goal=np.array([3.6,0.])
    for j in range(2):
        p=rng.uniform(-.12,.12,2);yaw=rng.uniform(-.3,.3)
        teacher=ReactiveGuidance();prev=np.zeros(3);x=[];y=[];s=[]
        for t in range(260):
            scan=rays_analytic(boxes,p,yaw)
            scan=np.clip(scan+rng.normal(0,.014,72),.01,4.)
            # Mild missing ranges during training only.
            scan[rng.random(72)<.008]=4.
            feat=local_features(scan,p,yaw,goal)
            dist=np.linalg.norm(goal-p);angle=wrap(math.atan2(goal[1]-p[1],goal[0]-p[0])-yaw)
            a,allow=teacher.step(angle,dist,scan);cmd=command(a,dist)
            if not allow:cmd[:2]=0.
            if dist<.24:cmd[:]=0.
            x.append(inputs(feat,prev));y.append(cmd/SCALE);s.append(teacher.side+1)
            if dist<.28:break
            # Simple delayed, randomized velocity approximation, not physics.
            actual=cmd*.8+prev*.2
            c,z=math.cos(yaw),math.sin(yaw)
            p+=.1*(np.array([c*actual[0]-z*actual[1],z*actual[0]+c*actual[1]])*rng.uniform(.65,1.15)+rng.normal(0,.008,2))
            yaw=wrap(yaw+.1*(actual[2]*rng.uniform(.7,1.1)+rng.normal(0,.03)))
            prev=cmd
        rows.append((np.asarray(x,np.float32),np.asarray(y,np.float32),np.asarray(s,np.int64)))
    return rows

def native(job):
    cache,layout_seed,robot_seed,mode,weights=job
    torch.set_num_threads(1)
    cache=Path(cache);name=f"holdout_{layout_seed}";m=model_for(cache,name,layout(layout_seed))
    ppo=policy_session(cache)
    net=load(Path(weights)) if weights else None
    x=[];y=[];s=[]
    def capture(feat,previous,target,side):
        x.append(inputs(feat,previous));y.append(target/SCALE);s.append(side+1)
    r=rollout(m,ppo,None,name,robot_seed,mode,continuous_model=net,command_observer=capture,
              teacher_probability=C["teacher_probability"])
    return (np.asarray(x,np.float32),np.asarray(y,np.float32),np.asarray(s,np.int64)),r

def collect_jobs(cache,layouts,seeds,mode,weights,workers):
    # A separate directory is used for each generated model layout by model_for;
    # submit one robot seed at a time to avoid writing identical XML concurrently.
    episodes=[];rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed in seeds:
            for ep,r in pool.map(native,[(str(cache),l,seed,mode,str(weights) if weights else None) for l in layouts]):
                episodes.append(ep);rows.append(r);print(json.dumps(r),flush=True)
    return episodes,rows
def archive(path,episodes):
    np.savez_compressed(path,x=np.concatenate([e[0] for e in episodes]),y=np.concatenate([e[1] for e in episodes]),
                        side=np.concatenate([e[2] for e in episodes]),lengths=np.array([len(e[0]) for e in episodes],np.int32))
def restore(path):
    with np.load(path,allow_pickle=False) as f:
        # Load each compressed array once; repeated f["x"] inside a loop
        # decompresses the full buffer per episode and retains every backing
        # allocation through slicing, producing O(episodes × dataset) memory.
        x,y,side,lengths=(f[k] for k in ("x","y","side","lengths"))
    if lengths.ndim!=1 or not np.issubdtype(lengths.dtype,np.integer) or np.any(lengths<=0):
        raise ValueError("invalid episode lengths")
    if int(lengths.sum())!=len(x) or len(y)!=len(x) or len(side)!=len(x):
        raise ValueError("episode length mismatch")
    starts=np.r_[0,np.cumsum(lengths)]
    return [(x[a:b],y[a:b],side[a:b]) for a,b in zip(starts[:-1],starts[1:])]
def windows(episodes,T,step=12):
    x=[];y=[];s=[];mask=[]
    for a,b,c in episodes:
        if not len(a):continue
        for i in range(0,len(a),step):
            n=min(T,len(a)-i)
            if n<8:continue
            xx=np.zeros((T,150),np.float32);yy=np.zeros((T,3),np.float32);ss=np.zeros(T,np.int64);mm=np.zeros(T,np.float32)
            xx[:n]=a[i:i+n];yy[:n]=b[i:i+n];ss[:n]=c[i:i+n];mm[:n]=1
            # Warm-up is learned as well; the first 5 timesteps have lower loss weight.
            mm[:min(n,5)]*=.4
            x.append(xx);y.append(yy);s.append(ss);mask.append(mm)
    return tuple(torch.from_numpy(np.stack(t)) for t in (x,y,s,mask))
def score(net,val):
    with torch.no_grad():
        x,y,s,m=val;err=[];acc=[]
        for i in range(0,len(x),128):
            p,side,_=net(x[i:i+128]);mask=m[i:i+128]>0
            err.append((p-y[i:i+128]).abs()[mask]);acc.append((side.argmax(-1)==s[i:i+128])[mask])
        return {"normalized_command_mae":torch.cat(err).mean(0).tolist(),"auxiliary_side_accuracy":float(torch.cat(acc).float().mean())}
def fit(kin,native_eps,val_eps,out,updates,initial=None,extra=None):
    torch.set_num_threads(2);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
    T=C["sequence_length"];k=windows(kin,T);n=windows(native_eps,T,6);v=windows(val_eps,T,8)
    z=windows(extra,T,5) if extra else None
    net=load(initial).train() if initial else DirectGRU();opt=torch.optim.AdamW(net.parameters(),lr=C["learning_rate"]*(.4 if initial else 1))
    hist=[];best=float("inf")
    for i in range(updates):
        groups=[(k,16),(n,32)] if z is None else [(k,8),(n,16),(z,24)]
        # IMPORTANT: select a common index across x/y/side/mask per data group.
        idx=[rng.integers(len(g[0]),size=count) for g,count in groups]
        x,y,s,m=[torch.cat([g[j][ix] for (g,_),ix in zip(groups,idx)]) for j in range(4)]
        p,q,_=net(x)
        loss=((nn.functional.smooth_l1_loss(p,y,reduction="none",beta=.15).mean(-1)+.18*nn.functional.cross_entropy(q.transpose(1,2),s,reduction="none"))*m).sum()/m.sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%100==0 or i+1==updates:
            net.eval();row={"update":i+1,"loss":float(loss.detach()),"validation":score(net,v)};net.train()
            hist.append(row);print(json.dumps(row),flush=True)
            metric=sum(row["validation"]["normalized_command_mae"])
            if metric<best:best=metric;save(net,out)
    return hist
def collect_train(root,cache,workers):
    root.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        kin=[ep for group in pool.map(kinematic,range_seeds("kinematic_train_layouts")) for ep in group]
    archive(root/"kinematic.npz",kin);print("kinematic",sum(len(e[0]) for e in kin),flush=True)
    tr,rows=collect_jobs(cache,range_seeds("native_train_layouts"),C["native_train_robot_seeds"],"continuous_teacher",None,workers)
    va,valrows=collect_jobs(cache,range_seeds("native_validation_layouts"),C["native_validation_robot_seeds"],"continuous_teacher",None,workers)
    archive(root/"native.npz",tr);archive(root/"validation.npz",va)
    report={"kinematic_episodes":len(kin),"kinematic_steps":sum(len(e[0]) for e in kin),"native_train":rows,"native_validation":valrows,
            "native_train_steps":sum(len(e[0]) for e in tr),"native_validation_steps":sum(len(e[0]) for e in va)}
    (root/"collection.json").write_text(json.dumps(report,indent=2)+"\n")
def train(root,cache,workers):
    kin,tr,va=[restore(root/f"{p}.npz") for p in ("kinematic","native","validation")]
    hist=fit(kin,tr,va,root/"nav_v02_bc.npz",C["train_updates"])
    (root/"bc_train.json").write_text(json.dumps(hist,indent=2)+"\n")
def aggregate(root,cache,workers):
    kin,tr,va=[restore(root/f"{p}.npz") for p in ("kinematic","native","validation")]
    d,rows=collect_jobs(cache,range_seeds("aggregation_layouts"),C["aggregation_robot_seeds"],"continuous_mix",root/"nav_v02_bc.npz",workers)
    archive(root/"aggregation.npz",d)
    (root/"aggregation_collection.json").write_text(json.dumps({"episodes":rows,"steps":sum(len(e[0]) for e in d)},indent=2)+"\n")
    hist=fit(kin,tr,va,root/"nav_v02_dagger.npz",C["aggregation_updates"],root/"nav_v02_bc.npz",d)
    (root/"aggregation_train.json").write_text(json.dumps(hist,indent=2)+"\n")
def validate(job):
    cache,ls,rs,method,weights,*stress=job;torch.set_num_threads(1)
    cache=Path(cache);name=f"holdout_{ls}";m=model_for(cache,name,layout(ls));ppo=policy_session(cache)
    n=load(Path(weights)) if weights else None
    old=load_weights(ROOT/"models/nav_v01.npz") if method=="learned_raw" else None
    r=rollout(m,ppo,old,name,rs,"continuous_raw" if n else method,continuous_model=n,range_noise_m=C["stress_range_noise_m"] if stress else 0.,range_dropout=C["stress_dropout"] if stress else 0.)
    r["method"]=method;return r
def development(root,cache,workers):
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for method,weights in [("v02_bc",root/"nav_v02_bc.npz"),("v02_dagger",root/"nav_v02_dagger.npz")]:
            if not weights.exists():continue
            for r in pool.map(validate,[(str(cache),ls,193,method,str(weights)) for ls in range_seeds("native_validation_layouts")]):
                rows.append(r);print(json.dumps(r),flush=True)
    (root/"development.json").write_text(json.dumps({"scope":"development layouts, not final test","trials":rows},indent=2)+"\n")
def stress(root,cache,workers):
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rs in C["stress_robot_seeds"]:
            for method,weights in [("heuristic",None),("v02_bc",root/"nav_v02_bc.npz"),("v02_dagger",root/"nav_v02_dagger.npz")]:
                for r in pool.map(validate,[(str(cache),ls,rs,method,str(weights) if weights else None,True) for ls in C["stress_layouts"]]):
                    rows.append(r);print(json.dumps(r),flush=True)
    (root/"stress.json").write_text(json.dumps({"scope":"fresh layouts with range Gaussian noise and missing returns; no test tuning","trials":rows},indent=2)+"\n")
def evaluate(root,cache,workers):
    # Fixed fresh test layout and robot seed matrix; all candidate checkpoints are reported.
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rs in C["test_robot_seeds"]:
            for method,weights in [("learned_raw",None),("heuristic",None),("v02_bc",root/"nav_v02_bc.npz"),("v02_dagger",root/"nav_v02_dagger.npz")]:
                for r in pool.map(validate,[(str(cache),ls,rs,method,str(weights) if weights else None) for ls in C["test_layouts"]]):
                    rows.append(r);print(json.dumps(r),flush=True)
    (root/"test.json").write_text(json.dumps({"scope":"native MuJoCo; all four methods use same sensors, limits, PPO, odometry; v02 emits body commands without teacher at evaluation","trials":rows},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["collect","train","aggregate","development","evaluate","stress"]);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();{"collect":collect_train,"train":train,"aggregate":aggregate,"development":development,"evaluate":evaluate,"stress":stress}[a.mode](a.output,a.cache,a.workers)
