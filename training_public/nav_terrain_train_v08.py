# SPDX-License-Identifier: Apache-2.0
"""Native high-level GRU adaptation with measured 235D terrain gait and replay."""
import argparse,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,onnxruntime as ort
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session
from training_public.nav_terrain_bridge_v07 import make_model
from training_public.nav_terrain_adapter_v07 import BodyTracker
from training_public.nav_v01 import rollout
from training_public.nav_v02 import load,save,inputs,SCALE,archive,restore,windows,score
from training_public.nav_v03 import EpisodeSampler
from training_public.rough_reference_v04 import fetch_reference,verify_graph

C=json.loads((ROOT/"configs/nav_terrain_train_v08.json").read_text())
OLD=ROOT/"models/nav_v03_dagger.npz"
def launch(layout_seed,mode):
    if mode=="nominal":return [0.,0.],0.
    if mode!="off_center_yaw":raise ValueError("unknown synthetic launch")
    # A shifted and rotated upright launch is a re-acquisition proxy,
    # NOT an actual recovered physics state.
    r=np.random.default_rng(layout_seed+8000000)
    return [float(r.uniform(.12,.30)),float(r.choice([-1,1])*r.uniform(.25,.48))],float(r.choice([-1,1])*r.uniform(.65,1.25))
def native(task):
    cache,ref,layout_seed,robot_seed,mode,method,weights=task
    torch.set_num_threads(1);m,goal,digest,boxes,strips=make_model(cache,layout_seed)
    ppo=policy_session(cache);opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    terrain=ort.InferenceSession(str(ref),sess_options=opts,providers=["CPUExecutionProvider"])
    net=load(Path(weights)) if weights else None
    x=[];y=[];s=[]
    def record(feat,prev,target,side):
        x.append(inputs(feat,prev));y.append(target/SCALE);s.append(side+1)
    p,yaw=launch(layout_seed,mode)
    collecting=method in ("continuous_teacher","continuous_mix")
    r=rollout(m,ppo,None,f"nav_terrain_v08_{layout_seed}",robot_seed,method,
              continuous_model=net,command_observer=record if collecting else None,teacher_probability=C["teacher_probability"],
              range_noise_m=C["range_noise_m"],range_dropout=C["range_dropout"],goal_override=goal,
              start_offset_m=.06,initial_yaw_range=.12,timeout_s=C["timeout_s"],terrain_policy=terrain,
              terrain_command_adapter=BodyTracker(C["adaptation_params"]),start_xy=p,start_yaw=yaw)
    r.update(layout_seed=layout_seed,family=layout_seed%4,launch=mode,launch_xy=p,launch_yaw=yaw,scene_sha256=digest)
    ep=(np.asarray(x,np.float32).reshape(-1,150),np.asarray(y,np.float32).reshape(-1,3),np.asarray(s,np.int64))
    return ep,r
def jobs(pool,cache,ref,split,method,weights=None):
    tasks=[(cache,ref,l,C["robot_seeds"][split][i],mode,method,str(weights) if weights else None)
           for l in C[split+"_layouts"] for i,mode in enumerate(C["launches"])]
    data=[];rows=[]
    for e,r in pool.map(native,tasks):
        data.append(e);rows.append(r)
    print(split,method,weights and Path(weights).name,metrics(rows)["all"],"labels",sum(len(e[0]) for e in data),flush=True)
    return data,rows
def metrics(rows):
    statuses=("REACHED","FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS","TIMEOUT")
    filt={"all":lambda r:True,**{str(f):(lambda r,f=f:r["family"]==f) for f in range(4)},
          **{k:(lambda r,k=k:r["launch"]==k) for k in C["launches"]}}
    return {m:{k:sum(r["status"]==k and fn(r) for r in rows) for k in statuses} for m,fn in filt.items()}
def gate(a,b):
    x,y=metrics(a),metrics(b)
    return x["all"]["REACHED"]>y["all"]["REACHED"] and all(x[m][k]<=y[m][k] for m in ("0","1","2","3") for k in ("FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS"))
def rank(a):
    m=metrics(a)["all"];return (m["REACHED"],-m["OBSTACLE_CONTACT"],-m["OUT_OF_BOUNDS"],-m["FALL"])
def write(path,x):path.write_text(json.dumps(x,indent=2)+"\n")
def shard(root,name,episodes):
    folder=root/name;folder.mkdir()
    out=[]
    for i in range(0,len(episodes),4):
        p=folder/f"part_{i//4:03d}.npz";archive(p,episodes[i:i+4])
        out.append({"file":p.name,"episodes":len(episodes[i:i+4]),"samples":sum(len(e[0]) for e in episodes[i:i+4]),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    return out
def fit(train,validation,old,out,updates,initial,extra=None):
    torch.set_num_threads(2);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"]+(1 if extra else 0))
    # Replay old *training only* trajectories to preserve v0.3 task skills.
    groups=[(EpisodeSampler(train,8),24),(EpisodeSampler(old,12),8)] if extra is None else [(EpisodeSampler(train,8),12),(EpisodeSampler(old,12),8),(EpisodeSampler(extra,6),12)]
    val=windows(validation,48,10);net=load(initial).train()
    opt=torch.optim.AdamW(net.parameters(),lr=C["learning_rate"]*(.6 if extra else 1.));hist=[];best=float("inf")
    for i in range(updates):
        sampled=[g.sample(rng,count) for g,count in groups]
        x,y,s,mask=[torch.cat([g[j] for g in sampled]) for j in range(4)]
        x[:,:,:144]=torch.clamp(x[:,:,:144]+torch.randn_like(x[:,:,:144])*.005,0,1)
        pred,side,_=net(x)
        loss=((nn.functional.smooth_l1_loss(pred,y,reduction="none",beta=.15).mean(-1)+.10*nn.functional.cross_entropy(side.transpose(1,2),s,reduction="none"))*mask).sum()/mask.sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%100==0 or i+1==updates:
            net.eval();r={"step":i+1,"loss":float(loss.detach()),"offline_validation":score(net,val)}
            metric=sum(r["offline_validation"]["normalized_command_mae"])
            if metric<best:best=metric;save(net,out)
            hist.append(r);print("fit",out.name,i+1,metric,flush=True);net.train()
    return hist
def run(out,cache,ref):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);ref=fetch_reference(ref);verify_graph(ref)
    groups=[set(C[k+"_layouts"]) for k in ("train","validation","aggregation","test")]
    assert len(set.union(*groups))==sum(map(len,groups))
    rep={"scope":"native supervised adaptation of v0.3 GRU to terrain-gait interface; synthetic off-center rotated upright launches are not recovered physical states; same actual physics, no oracle map input to student; ideal integrated odometry and semantic ray groups","config":C}
    with ProcessPoolExecutor(max_workers=3) as pool:
        tr,trr=jobs(pool,cache,ref,"train","continuous_teacher")
        va,var=jobs(pool,cache,ref,"validation","continuous_teacher")
        rep["collection"]={"train":{"rollouts":trr,"samples":sum(len(e[0]) for e in tr),"shards":shard(out,"train",tr)},
                           "validation":{"rollouts":var,"samples":sum(len(e[0]) for e in va),"shards":shard(out,"validation",va)}}
        write(out/"report.json",rep)
        old=[ep for stem in ("nav_v03_native","nav_v03_aggregation") for p in sorted((ROOT/"datasets"/stem).glob("part_*.npz")) for ep in restore(p)]
        bc=out/"nav_terrain_bc_v08.npz";dagger=out/"nav_terrain_dagger_v08.npz"
        rep["bc_curve"]=fit(tr,va,old,bc,C["bc_updates"],OLD)
        write(out/"report.json",rep)
        agg,rr=jobs(pool,cache,ref,"aggregation","continuous_mix",bc)
        rep["collection"]["aggregation"]={"rollouts":rr,"samples":sum(len(e[0]) for e in agg),"shards":shard(out,"aggregation",agg)}
        rep["dagger_curve"]=fit(tr,va,old,dagger,C["dagger_updates"],bc,extra=agg)
        write(out/"report.json",rep)
        rep["validation"]={}
        arms=[("old",OLD),("bc",bc),("dagger",dagger)]
        for arm,p in arms:
            _,r=jobs(pool,cache,ref,"validation","continuous_raw",p);rep["validation"][arm]={"metrics":metrics(r),"trials":r}
        eligible=[k for k in ("bc","dagger") if gate(rep["validation"][k]["trials"],rep["validation"]["old"]["trials"])]
        rep["validation_gate_passed"]=bool(eligible);chosen=max(eligible,key=lambda k:rank(rep["validation"][k]["trials"])) if eligible else "old"
        rep["selected_validation"]=chosen;write(out/"report.json",rep)
        rep["test"]={}
        for arm,p in arms+[("teacher",None)]:
            _,r=jobs(pool,cache,ref,"test","continuous_teacher" if arm=="teacher" else "continuous_raw",p)
            rep["test"][arm]={"metrics":metrics(r),"trials":r};write(out/"report.json",rep)
        rep["test_gate_passed"]=chosen!="old" and gate(rep["test"][chosen]["trials"],rep["test"]["old"]["trials"])
        rep["selected"]=chosen if rep["test_gate_passed"] else "old"
        for split in ("validation","test"):
            d={(r["layout_seed"],r["launch"],r["seed"]):r["scene_sha256"] for r in rep[split]["old"]["trials"]}
            for a in rep[split].values():
                assert all(d[(r["layout_seed"],r["launch"],r["seed"])]==r["scene_sha256"] for r in a["trials"])
        rep["paired_xml_verified"]=True;write(out/"report.json",rep)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
