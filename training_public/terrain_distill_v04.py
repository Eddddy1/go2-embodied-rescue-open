# SPDX-License-Identifier: Apache-2.0
"""Train direct 12-action student by behavior cloning and DAgger-style mixed rollouts.

Teacher: pinned Apache-2.0 third-party 235D Isaac Lab export, experimental MuJoCo
adapter. Weights trained from scratch on new observations and teacher outputs,
not the original checkpoint. Derivative research artifact, not hardware control.
"""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v03 import MODES
from training_public.rough_reference_v04 import fetch_reference,verify_graph,evaluate_one
from training_public.rough_reference_guided_v04 import GuidedReference,GuidedBaseline

C=json.loads((ROOT/"configs/terrain_distill_v04.json").read_text())
class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(235,192),nn.ELU(),nn.Linear(192,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,12))
    def forward(self,x):return self.net(x)

def save(net,path):
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
def load(path):
    m=Student();expected=m.state_dict()
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(expected):raise ValueError("checkpoint keys")
        state={}
        for k,x in expected.items():
            a=f[k]
            if a.shape!=tuple(x.shape) or a.dtype!=x.numpy().dtype or not np.isfinite(a).all():raise ValueError(k)
            state[k]=torch.from_numpy(a.copy())
    m.load_state_dict(state,strict=True);return m.eval()
class StudentEnv(GuidedReference):
    def __init__(self,cache,mode,path,student=None,collect=False,mixed=False):
        super().__init__(cache,mode,path,C["joint_order"]);self.student=student;self.collect=collect;self.mixed=mixed
        self.frames=[];self.targets=[];self.teacher_actions=0;self.student_actions=0
        self.set_gains(C["shared_guidance"])
    def reset(self,*,seed=None,options=None):
        self.frames=[];self.targets=[];self.teacher_actions=0;self.student_actions=0
        return super().reset(seed=seed,options=options)
    def reference_action(self,o):
        if self.collect or self.student is None:
            teacher=super().reference_action(o)
        if self.collect:
            self.frames.append(o.copy());self.targets.append(teacher.copy())
        if self.student is None or (self.mixed and self.np_random.random()<C["teacher_probability"]):
            self.teacher_actions+=1;return teacher
        with torch.no_grad():a=self.student(torch.from_numpy(o)[None])[0].numpy()
        self.student_actions+=1;return a

def worker(task):
    cache,path,mode,seed,arm,weights=task
    torch.set_num_threads(1);cache=Path(cache);path=Path(path)
    if arm=="baseline":
        e=GuidedBaseline(cache,mode);e.set_gains(C["shared_guidance"])
    else:
        e=StudentEnv(cache,mode,path,load(weights) if weights else None,arm in ("teacher_data","mixed_data"),arm=="mixed_data")
    r=evaluate_one(e,seed,arm);r["terrain"]=mode
    if isinstance(e,StudentEnv):
        r["teacher_steps"]=e.teacher_actions;r["student_steps"]=e.student_actions
        if e.collect:return (np.asarray(e.frames,np.float32),np.asarray(e.targets,np.float32)),r
    return None,r
def jobs(cache,path,seeds,arm,weights,workers):
    result=[];rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for mode in MODES:
            args=[(str(cache),str(path),mode,seed,arm,str(weights) if weights else None) for seed in seeds[mode]]
            for e,r in pool.map(worker,args):
                if e is not None:result.append(e)
                rows.append(r)
    return result,rows
def archive(path,eps):
    np.savez_compressed(path,x=np.concatenate([x for x,y in eps]),y=np.concatenate([y for x,y in eps]),lengths=np.array([len(x) for x,y in eps],np.int32))
def data(path):
    with np.load(path,allow_pickle=False) as f:return torch.from_numpy(f["x"]),torch.from_numpy(f["y"])
def report(path,obj):path.write_text(json.dumps(obj,indent=2)+"\n")

def fit(out,updates,init=None,extra=None):
    torch.set_num_threads(2);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
    x,y=data(out/"train.npz");vx,vy=data(out/"validation.npz");z=data(extra) if extra else None
    net=load(init).train() if init else Student();opt=torch.optim.AdamW(net.parameters(),lr=C["learning_rate"]*(.45 if init else 1.))
    history=[];best=float("inf")
    for i in range(updates):
        idx=rng.integers(len(x),size=C["batch"] if z is None else C["batch"]//2)
        bx=x[idx].clone();by=y[idx]
        if z is not None:
            j=rng.integers(len(z[0]),size=C["batch"]//2);bx=torch.cat([bx,z[0][j]]);by=torch.cat([by,z[1][j]])
        # Augment only small sensor and action-history perturbations; no teacher is used at student inference.
        bx[:,:3]+=torch.randn_like(bx[:,:3])*.01;bx[:,3:6]+=torch.randn_like(bx[:,3:6])*.035
        bx[:,12:24]+=torch.randn_like(bx[:,12:24])*.005;bx[:,24:36]+=torch.randn_like(bx[:,24:36])*.03
        bx[:,36:48]+=torch.randn_like(bx[:,36:48])*.015;bx[:,48:]=torch.clamp(bx[:,48:]+torch.randn_like(bx[:,48:])*.008,-1,1)
        pred=net(bx);loss=nn.functional.smooth_l1_loss(pred,by,beta=.25)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%100==0 or i+1==updates:
            with torch.no_grad():
                e=net(vx)-vy;mae=float(e.abs().mean());mse=float(e.square().mean())
            row={"update":i+1,"train_loss":float(loss.detach()),"validation_mae":mae,"validation_mse":mse}
            print(json.dumps(row),flush=True);history.append(row)
            if mae<best:
                best=mae;save(net,out/("terrain_distill_dagger_v04.npz" if init else "terrain_distill_bc_v04.npz"))
    report(out/("dagger_train.json" if init else "bc_train.json"),history)

def run(mode,out,cache,reference,workers):
    cache=ensure_assets(cache);path=fetch_reference(reference);verify_graph(path)
    if mode=="collect":
        out.mkdir(parents=True,exist_ok=False)
        tr,trr=jobs(cache,path,C["train"],"teacher_data",None,workers);va,var=jobs(cache,path,C["validation"],"teacher_data",None,workers)
        archive(out/"train.npz",tr);archive(out/"validation.npz",va)
        report(out/"collection.json",{"train":trr,"validation":var,"train_samples":sum(len(x) for x,y in tr),"validation_samples":sum(len(x) for x,y in va)})
    elif mode=="train":fit(out,C["updates"])
    elif mode=="aggregate":
        w=out/"terrain_distill_bc_v04.npz";d,rows=jobs(cache,path,C["aggregation"],"mixed_data",w,workers)
        archive(out/"aggregation.npz",d);report(out/"aggregation_collection.json",{"trials":rows,"samples":sum(len(x) for x,y in d)})
        fit(out,C["aggregation_updates"],w,out/"aggregation.npz")
    else:
        result={}
        for k,w in [("baseline",None),("teacher",None),("student_bc",out/"terrain_distill_bc_v04.npz"),("student_dagger",out/"terrain_distill_dagger_v04.npz")]:
            _,rows=jobs(cache,path,C["test"],k,w,workers);result[k]=rows;report(out/"test.json",result)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["collect","train","aggregate","test"]);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();run(a.mode,a.output,a.cache,a.reference_cache,a.workers)
