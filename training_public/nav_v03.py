# SPDX-License-Identifier: Apache-2.0
"""Train and compare direct GRU navigation on new rotated, multi-barrier layouts.

All navigation runtime observations are identical to v0.2 (range rays, estimated
relative goal, previous command). The procedural geometry is only for native scene
generation and the kinematic teaching environment, not student inference.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training_public.nav_v01 import (ROOT,CFG,ANG,local_features,ReactiveGuidance,command,wrap,rollout,layout as legacy_layout, model_for)
from training_public.nav_v02 import (DirectGRU,inputs,SCALE,save,load,archive,restore,windows,score)
from benchmark.fetch_assets import ensure_assets
from benchmark.physics_benchmark import policy_session,scene_xml
import mujoco

C=json.loads((ROOT/"configs/learned_nav_v03.json").read_text())
def span(key):
    x,y=C[key];return range(x,y+1)
def family(seed):
    """Four map families, with rotated obstacles and varied goal. Distinct from v0.2."""
    rng=np.random.default_rng(seed);kind=seed%4
    goal=np.array([rng.uniform(3.8,4.05),rng.uniform(-.55,.55)])
    boxes=[]
    if kind==1:
        boxes.append([rng.uniform(1.25,1.85),rng.uniform(-.3,.3),rng.uniform(.12,.21),rng.uniform(.40,.68),.25,rng.uniform(-.75,.75)])
    if kind==2:
        side=rng.choice([-1,1])
        boxes.append([rng.uniform(1.0,1.35),side*rng.uniform(.05,.45),rng.uniform(.13,.2),rng.uniform(.34,.60),.25,rng.uniform(-.55,.55)])
        boxes.append([rng.uniform(2.25,2.65),-side*rng.uniform(.15,.50),rng.uniform(.13,.2),rng.uniform(.34,.60),.25,rng.uniform(-.55,.55)])
    if kind==3:
        # Three compact rotated rubble blocks, with alternating offset. Not a maze guarantee.
        side=rng.choice([-1,1])
        for i,x in enumerate([1.0,2.02,3.0]):
            boxes.append([x+rng.uniform(-.08,.08),side*(-1)**i*rng.uniform(.1,.5),rng.uniform(.12,.18),rng.uniform(.25,.43),.24,rng.uniform(-.55,.55)])
    return np.asarray(boxes,float).reshape(-1,6),goal
def model_scene(cache,name,boxes,goal):
    xml=scene_xml("open").replace('pos="3.6 0 .008"',f'pos="{goal[0]} {goal[1]} .008"')
    geoms="".join(f'<geom name="obstacle_{i}" type="box" pos="{x} {y} {hz}" size="{hx} {hy} {hz}" quat="{math.cos(angle/2)} 0 0 {math.sin(angle/2)}" rgba=".42 .48 .55 1" friction=".9 .01 .001"/>' for i,(x,y,hx,hy,hz,angle) in enumerate(boxes))
    xml=xml.replace("</worldbody>",geoms+"</worldbody>")
    p=cache/"go2"/f"nav_v03_{name}.xml";p.write_text(xml)
    return mujoco.MjModel.from_xml_path(str(p))
def rotated_scan(boxes,p,yaw):
    origin=p+CFG["sensor_origin_forward_m"]*np.array([math.cos(yaw),math.sin(yaw)])
    ray=np.stack([np.cos(ANG+yaw),np.sin(ANG+yaw)],1);dist=np.full(72,4.)
    for x,y,hx,hy,_,angle in boxes:
        c,s=math.cos(angle),math.sin(angle);R=np.array([[c,-s],[s,c]])
        o=(origin-np.array([x,y]))@R;v=ray@R
        lower=-np.array([hx,hy]);upper=-lower
        with np.errstate(divide="ignore",invalid="ignore"):
            a=(lower-o)/v;b=(upper-o)/v
        zero=np.abs(v)<1e-10;slab=(o>=lower)&(o<=upper)
        near=np.where(zero,-np.inf,np.minimum(a,b)).max(1);far=np.where(zero,np.inf,np.maximum(a,b)).min(1)
        hit=(far>=np.maximum(near,0))&~np.any(zero&~slab,1)
        dist=np.minimum(dist,np.where(hit,np.maximum(near,0),np.inf))
    return dist
def kinematic(seed):
    rng=np.random.default_rng(seed);boxes,goal=family(seed);rows=[]
    for j in range(2):
        p=rng.uniform(-.25,.25,2);yaw=rng.uniform(-.4,.4)
        teacher=ReactiveGuidance();prev=np.zeros(3);xs=[];ys=[];ss=[]
        for t in range(330):
            ranges=rotated_scan(boxes,p,yaw);ranges=np.clip(ranges+rng.normal(0,C["train_noise_m"],72),.01,4.)
            ranges[rng.random(72)<C["train_dropout"]]=4.
            feat=local_features(ranges,p,yaw,goal)
            d=np.linalg.norm(goal-p);angle=wrap(math.atan2(goal[1]-p[1],goal[0]-p[0])-yaw)
            a,allowed=teacher.step(angle,d,ranges);target=command(a,d)
            if not allowed:target[:2]=0.
            if d<.24:target[:]=0.
            xs.append(inputs(feat,prev));ys.append(target/SCALE);ss.append(teacher.side+1)
            if d<.28:break
            actual=.8*target+.2*prev;c,s=math.cos(yaw),math.sin(yaw)
            p+=.1*(np.array([c*actual[0]-s*actual[1],s*actual[0]+c*actual[1]])*rng.uniform(.6,1.15)+rng.normal(0,.012,2))
            yaw=wrap(yaw+.1*(actual[2]*rng.uniform(.65,1.15)+rng.normal(0,.035)))
            prev=target
            if abs(p[1])>2.45 or p[0]<-1.45 or p[0]>4.95:break
        rows.append((np.asarray(xs,np.float32),np.asarray(ys,np.float32),np.asarray(ss,np.int64)))
    return rows
def native(job):
    cache,ls,rs,method,weights,stress,retention=job
    torch.set_num_threads(1);cache=Path(cache)
    if retention:
        goal=np.array([3.6,0.]);name=f"holdout_{ls}";m=model_for(cache,name,legacy_layout(ls))
    else:
        boxes,goal=family(ls);name=f"v03_{ls}";m=model_scene(cache,name,boxes,goal)
    model=load(Path(weights)) if weights else None
    ppo=policy_session(cache);xs=[];ys=[];ss=[]
    def record(feat,prev,target,side):
        xs.append(inputs(feat,prev));ys.append(target/SCALE);ss.append(side+1)
    data_mode=method in ("continuous_teacher","continuous_mix")
    mode=method if data_mode else "heuristic" if method=="heuristic" else "continuous_raw"
    # Collect training with realistic measurement noise, same held-out noise for all methods.
    noisy=data_mode or stress
    r=rollout(m,ppo,None,name,rs,mode,continuous_model=model,
        command_observer=record if data_mode else None,teacher_probability=C["teacher_probability"],
        range_noise_m=C["stress_noise_m"] if stress else C["train_noise_m"] if noisy else 0.,
        range_dropout=C["stress_dropout"] if stress else C["train_dropout"] if noisy else 0.,
        goal_override=goal,start_offset_m=.07 if retention else C["initial_offset_m"],
        initial_yaw_range=.1 if retention else C["initial_yaw_range_rad"],timeout_s=32 if retention else C["timeout_s"])
    r["method"]=method;r["family"]=int(ls%4);r["layout_seed"]=ls;r["goal"]=goal.tolist()
    ep=(np.asarray(xs,np.float32),np.asarray(ys,np.float32),np.asarray(ss,np.int64))
    return ep,r
def jobs(cache,layouts,seeds,method,weights,workers,stress=False,retention=False):
    eps=[];rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed in seeds:
            args=[(str(cache),ls,seed,method,str(weights) if weights else None,stress,retention) for ls in layouts]
            for e,r in pool.map(native,args):
                eps.append(e);rows.append(r);print(json.dumps(r),flush=True)
    return eps,rows
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n")
def collect(root,cache,workers):
    root.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        kin=[e for grp in pool.map(kinematic,span("kinematic_layouts")) for e in grp]
    archive(root/"kinematic.npz",kin)
    tr,rows=jobs(cache,span("native_train_layouts"),C["native_train_robot_seeds"],"continuous_teacher",None,workers)
    va,val=jobs(cache,span("validation_layouts"),C["validation_robot_seeds"],"continuous_teacher",None,workers)
    archive(root/"native.npz",tr);archive(root/"validation.npz",va)
    write(root/"collection.json",{"kinematic_episodes":len(kin),"kinematic_steps":sum(len(x[0]) for x in kin),"native_train_steps":sum(len(x[0]) for x in tr),"native_validation_steps":sum(len(x[0]) for x in va),"native_train":rows,"native_validation":val})
class EpisodeSampler:
    """Store each original episode once; build only sampled recurrent windows."""
    def __init__(self,episodes,step,T=48):
        self.episodes=episodes;self.T=T
        self.indices=[(j,i) for j,(x,_,_) in enumerate(episodes) for i in range(0,len(x),step) if len(x)-i>=8]
        if not self.indices:raise ValueError("empty episode sampler")
    def sample(self,rng,count):
        X=np.zeros((count,self.T,150),np.float32);Y=np.zeros((count,self.T,3),np.float32)
        S=np.zeros((count,self.T),np.int64);M=np.zeros((count,self.T),np.float32)
        for j,ix in enumerate(rng.integers(len(self.indices),size=count)):
            ep,i=self.indices[ix];x,y,s=self.episodes[ep];n=min(self.T,len(x)-i)
            X[j,:n]=x[i:i+n];Y[j,:n]=y[i:i+n];S[j,:n]=s[i:i+n];M[j,:n]=1
            M[j,:min(n,5)]*=.4
        return tuple(torch.from_numpy(x) for x in (X,Y,S,M))
def fit(root,initial,out,updates,extra=None):
    torch.set_num_threads(2);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
    k=EpisodeSampler(restore(root/"kinematic.npz"),12)
    n=EpisodeSampler(restore(root/"native.npz"),8)
    v=windows(restore(root/"validation.npz"),48,8)
    # Rehearse only previously published training data, never v0.2 validation/heldout.
    old=EpisodeSampler(restore(ROOT/"datasets/nav_v02_native.npz")+restore(ROOT/"datasets/nav_v02_aggregation.npz"),8)
    z=EpisodeSampler(extra,6) if extra else None
    net=load(initial).train();opt=torch.optim.AdamW(net.parameters(),lr=C["learning_rate"]*(.55 if z else 1))
    hist=[];best=float("inf")
    for i in range(updates):
        groups=[(k,12),(n,28),(old,8)] if z is None else [(k,8),(n,14),(old,6),(z,20)]
        sampled=[g.sample(rng,count) for g,count in groups]
        x,y,s,m=[torch.cat([g[j] for g in sampled]) for j in range(4)]
        # Mild observation and previous-action augmentation in feature space.
        # Both training ray representations receive small bounded perturbations.
        x[:,:,:144]=torch.clamp(x[:,:,:144]+torch.randn_like(x[:,:,:144])*.005,0,1)
        x[:,:,147:150]=torch.clamp(x[:,:,147:150]+torch.randn_like(x[:,:,147:150])*.02,-1,1)
        p,q,_=net(x)
        loss=((nn.functional.smooth_l1_loss(p,y,reduction="none",beta=.15).mean(-1)+.18*nn.functional.cross_entropy(q.transpose(1,2),s,reduction="none"))*m).sum()/m.sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%100==0 or i+1==updates:
            net.eval();row={"update":i+1,"loss":float(loss.detach()),"validation":score(net,v)};net.train()
            hist.append(row);print(json.dumps(row),flush=True)
            metric=sum(row["validation"]["normalized_command_mae"])
            if metric<best:best=metric;save(net,out)
    return hist
def train(root,cache,workers):
    hist=fit(root,ROOT/"models/nav_v02_bc.npz",root/"nav_v03_bc.npz",C["bc_updates"])
    write(root/"bc_train.json",hist)
def aggregate(root,cache,workers):
    d,rows=jobs(cache,span("aggregation_layouts"),C["aggregation_robot_seeds"],"continuous_mix",root/"nav_v03_bc.npz",workers)
    archive(root/"aggregation.npz",d);write(root/"aggregation_collection.json",{"episodes":rows,"steps":sum(len(x[0]) for x in d)})
    hist=fit(root,root/"nav_v03_bc.npz",root/"nav_v03_dagger.npz",C["dagger_updates"],d)
    write(root/"aggregation_train.json",hist)
def evaluate(root,cache,workers,kind):
    sets={"test":(C["test_layouts"],C["test_robot_seeds"],False,False),
          "stress":(C["stress_layouts"],C["stress_robot_seeds"],True,False),
          "retention":(C["retention_layouts"],C["retention_robot_seeds"],False,True),
          "development":(span("validation_layouts"),[206],False,False)}
    layouts,seeds,stress,retention=sets[kind];rows=[]
    models=[("heuristic",None),("v02_bc",ROOT/"models/nav_v02_bc.npz"),("v02_dagger",ROOT/"models/nav_v02_dagger.npz"),("v03_bc",root/"nav_v03_bc.npz"),("v03_dagger",root/"nav_v03_dagger.npz")]
    for mode,weights in models:
        if weights and not weights.exists():continue
        _,r=jobs(cache,layouts,seeds,mode,weights,workers,stress,retention);rows+=r
    write(root/f"{kind}.json",{"scope":f"{kind} native MuJoCo, paired models with identical sensor/goal/pose protocol; no map in learned runtime","trials":rows})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["collect","train","aggregate","development","test","stress","retention"])
    p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if a.mode in ("collect","train","aggregate"):globals()[a.mode](a.output,a.cache,a.workers)
    else:evaluate(a.output,a.cache,a.workers,a.mode)
