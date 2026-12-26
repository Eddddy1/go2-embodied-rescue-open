# SPDX-License-Identifier: Apache-2.0
"""Random-init native student via BC then DAgger from frozen external companion teacher. No teacher tensors bundled."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_getup_frnet_transfer_v06 import TransferEnv,extract,load as load_teacher, evaluate as eval_policy, SHA
C=json.loads((ROOT/"configs/terrain_getup_student_v06.json").read_text())
class Student(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer("mean",torch.zeros(45));self.register_buffer("std",torch.ones(45));self.net=nn.Sequential(nn.Linear(45,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,12))
    def forward(self,x):return self.net((x-self.mean)/self.std)
def save(m,p):np.savez_compressed(p,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
def load(p):
    m=Student();sd=m.state_dict()
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!=set(sd):raise ValueError("keys")
        for k,v in sd.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all() or (k=="std" and np.any(a<=0)):raise ValueError(k)
            sd[k]=torch.from_numpy(a.copy())
        m.load_state_dict(sd)
    return m.eval()
def collect(cache,seeds,teacher,behavior):
    x=[];y=[];rows=[]
    for cond in ("side_left","side_right"):
        e=TransferEnv(cache,cond)
        for seed in seeds:
            o,_=e.reset(seed=seed)
            for t in range(220):
                with torch.no_grad():
                    ti=torch.from_numpy(o)[None];target=np.clip(teacher(ti)[0].numpy(),-10,10);action=behavior(ti)[0].numpy()
                x.append(o.copy());y.append(target.copy());o,done,info=e.source_step(action)
                if done:break
            rows.append(info)
    return np.stack(x),np.stack(y),rows
def train_phase(model,x,y,epochs,opt,rng,log,label):
    xx=torch.from_numpy(x);yy=torch.from_numpy(y)
    for ep in range(epochs):
        model.train();errs=[]
        for idx in np.array_split(rng.permutation(len(y)),max(1,len(y)//C["batch"])):
            loss=torch.nn.functional.mse_loss(model(xx[idx]),yy[idx]);opt.zero_grad();loss.backward();opt.step();errs.append(float(loss))
        log.append({"phase":label,"epoch":ep+1,"loss":float(np.mean(errs)),"updates":max(1,len(y)//C["batch"])})
    model.eval()
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--temporary-npz",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);cache=ensure_assets(a.cache);torch.set_num_threads(1);torch.manual_seed(C["seed"]);rng=np.random.default_rng(C["seed"])
    extract(a.checkpoint,a.temporary_npz);teacher=load_teacher(a.temporary_npz)
    x,y,rows=collect(cache,C["train"],teacher,teacher);print("BC labels",len(y),"success",sum(r["success"] for r in rows),flush=True)
    model=Student();model.mean.copy_(torch.from_numpy(x).mean(0));model.std.copy_(torch.from_numpy(x).std(0).clamp_min(.05))
    opt=torch.optim.AdamW(model.parameters(),lr=C["lr"],weight_decay=.0001);curve=[]
    train_phase(model,x,y,C["bc_epochs"],opt,rng,curve,"BC")
    save(model,a.output/"bc.npz");bc=eval_policy(cache,model,C["validation"]);print("bc val",bc["summary"],flush=True)
    dx,dy,drows=collect(cache,C["dagger"],teacher,model);print("DAgger labels",len(dy),"student success",sum(r["success"] for r in drows),flush=True)
    train_phase(model,np.concatenate([x,dx]),np.concatenate([y,dy]),C["dagger_epochs"],opt,rng,curve,"DAgger")
    save(model,a.output/"dagger.npz");dagger=eval_policy(cache,model,C["validation"]);print("dagger val",dagger["summary"],flush=True)
    chosen="dagger" if dagger["summary"]["all"]["success"]>bc["summary"]["all"]["success"] else "bc"
    model=load(a.output/(chosen+".npz"));save(model,a.output/"terrain_getup_student_v06.npz")
    res={"scope":"random-init original architecture teacher-supervised native recovery; dependent on upstream plain PPO, no independent RL claim","teacher_sha256":SHA,"config":C,"labels":{"bc":len(y),"dagger":len(dy)},"updates":sum(v["updates"] for v in curve),"collection":{"bc":rows,"dagger":drows},"curves":curve,"validation":{"bc":bc,"dagger":dagger},"selected":chosen,"test":{"student":eval_policy(cache,model,C["test"]),"teacher":eval_policy(cache,teacher,C["test"]),"source_pd_direct":eval_policy(cache,None,C["test"])}}
    print("test",{k:v["summary"] for k,v in res["test"].items()},flush=True);(a.output/"report.json").write_text(json.dumps(res,indent=2)+"\n")
if __name__=="__main__":main()
