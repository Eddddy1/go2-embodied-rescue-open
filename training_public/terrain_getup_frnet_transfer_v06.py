# SPDX-License-Identifier: Apache-2.0
"""Limited frozen FR-Net companion plain-PPO transfer; user obtains pinned checkpoint separately."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import NAMES,DECIMATION,DEFAULT
from training_public.terrain_getup_ppo_v05 import RecoveryEnv

CFG=json.loads((ROOT/"configs/terrain_getup_curriculum_v06.json").read_text())
SHA="e19fb55a201b99c104018763d1354bf1a52d6d4e11752a75118f360b71faf505"
GIT_BLOB="59d35fd9d025f0c529de010c3c16ba61fdaff85a"
CURLED=np.tile([0.,1.5,-2.4],4)
class Actor(nn.Module):
    def __init__(self):
        super().__init__();self.actor=nn.Sequential(nn.Linear(45,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,12))
    def forward(self,x):return self.actor(x)
def extract(checkpoint,output):
    raw=Path(checkpoint).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=GIT_BLOB:raise ValueError("checkpoint provenance mismatch")
    # Restricted loader only; never import or execute upstream code, don't
    # whitelist pickle globals or load optimizer/critic onto a module.
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)["model_state_dict"]
    model=Actor();expected=model.state_dict();out={}
    for k,v in expected.items():
        a=state[k]
        if not torch.is_tensor(a) or a.dtype!=torch.float32 or a.shape!=v.shape or not torch.isfinite(a).all():raise ValueError("invalid actor tensor "+k)
        out[k]=a.detach().numpy().copy()
    np.savez_compressed(output,**out)
def load(path):
    a=Actor();expected=a.state_dict()
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(expected):raise ValueError("unexpected tensors")
        state={}
        for k,v in expected.items():
            x=z[k]
            if x.dtype!=np.float32 or x.shape!=tuple(v.shape) or not np.isfinite(x).all():raise ValueError(k)
            state[k]=torch.from_numpy(x.copy())
        a.load_state_dict(state)
    return a.eval()
class TransferEnv(RecoveryEnv):
    def reset(self,**kw):
        self.external=None;self.prev=np.zeros(12,np.float32);super().reset(**kw);return self.source_obs(),{}
    def source_obs(self):
        d=self.d;R=d.xmat[self.base].reshape(3,3);vel=np.zeros(6)
        mujoco.mj_objectVelocity(self.m,d,mujoco.mjtObj.mjOBJ_BODY,self.base,vel,1)
        return np.clip(np.r_[vel[:3]*.25,R.T@np.array([0.,0.,-1.]),np.zeros(3),d.qpos[self.qa]-CURLED,d.qvel[self.va]*.05,self.prev],-100,100).astype(np.float32)
    def advance(self,target):
        if self.external is None:return super().advance(target)
        target=np.clip(CURLED+.25*self.external,self.lo,self.hi);m,d=self.m,self.d
        for _ in range(DECIMATION):
            tau=30*(target-d.qpos[self.qa])-.8*d.qvel[self.va]
            d.ctrl[self.ai]=np.clip(tau,m.actuator_ctrlrange[self.ai,0],m.actuator_ctrlrange[self.ai,1]);mujoco.mj_step(m,d)
    def source_step(self,a):
        self.external=np.clip(np.asarray(a),-10,10);self.prev=self.external.copy()
        # Parent evaluates the unchanged stable-contact/displacement criterion;
        # actual motor command is overridden in advance above.
        _,_,done,_,info=super().step(np.zeros(12,np.float32))
        return self.source_obs(),done,info
def evaluate(cache,actor,seeds):
    rows=[]
    for cond in CFG["conditions"]:
        env=TransferEnv(cache,cond)
        for seed in seeds:
            o,_=env.reset(seed=seed)
            for t in range(220):
                if actor is None:a=(DEFAULT-CURLED)/.25
                else:
                    with torch.no_grad():a=actor(torch.from_numpy(o)[None])[0].numpy()
                o,done,info=env.source_step(a)
                if done:break
            rows.append(info)
    from training_public.terrain_getup_curriculum_v06 import C
    return {"trials":rows,"summary":{s:{"success":sum(q["success"] for q in rows if filt(q)),"total":sum(filt(q) for q in rows)} for s,filt in [("all",lambda q:True),("side_left",lambda q:q["condition"]=="side_left"),("side_right",lambda q:q["condition"]=="side_right"),("flat",lambda q:q["terrain"]=="open"),("strip",lambda q:q["terrain"]=="rubble")]}}
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--temporary-npz",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();torch.set_num_threads(1)
    extract(a.checkpoint,a.temporary_npz);actor=load(a.temporary_npz);cache=ensure_assets(a.cache)
    report={"scope":"frozen plain PPO companion simulator transfer only; no FR-Net mass-contact model, no external weights distributed","source":"https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/docs/go2_recovery.md","checkpoint_sha256":SHA,"git_blob":GIT_BLOB,"joint_order":NAMES,"config":CFG}
    for split in ("validation","test"):
        report[split]={"external_ppo":evaluate(cache,actor,CFG[split]),"source_pd_direct_stand":evaluate(cache,None,CFG[split])};print(split,{k:v["summary"] for k,v in report[split].items()},flush=True)
        a.output.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
