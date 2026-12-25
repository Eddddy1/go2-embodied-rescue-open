# SPDX-License-Identifier: Apache-2.0
"""Direct low-level 235D→12 PPO transfer from the pinned terrain-scan teacher.

No residual action scalar. Actor means initialized exactly from external ONNX
MLP; critic randomly initialized. Native MuJoCo interaction trains all actor
layers under a tiny learning rate. Checkpoints are numeric and attributed.
Simulation research only; no hardware output.
"""
import argparse,json
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
import mujoco
import onnx
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from training_public.terrain_v03 import MODES
from training_public.rough_reference_guided_v04 import GuidedReference,GuidedBaseline
from training_public.rough_reference_v04 import fetch_reference,verify_graph,evaluate_one
from training_public.terrain_distill_v04 import C as SUPERVISED_C
from benchmark.fetch_assets import ROOT,ensure_assets
C=json.loads((ROOT/"configs/terrain_transfer_ppo_v04.json").read_text())
class DirectNet(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(235,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,12))
    def forward(self,x):return self.net(x)
def init_teacher(path):
    verify_graph(path);m=onnx.load(str(path));params={x.name:onnx.numpy_helper.to_array(x).copy() for x in m.graph.initializer}
    net=DirectNet()
    with torch.no_grad():
        for i,j in enumerate((0,2,4,6)):
            layer=net.net[j];layer.weight.copy_(torch.from_numpy(params[f"mlp.{j}.weight"]));layer.bias.copy_(torch.from_numpy(params[f"mlp.{j}.bias"]))
    return net.eval()
def net_from_ppo(model):
    net=DirectNet()
    layers=[x for x in model.policy.mlp_extractor.policy_net if isinstance(x,nn.Linear)]+[model.policy.action_net]
    with torch.no_grad():
        for src,dst in zip(layers,[x for x in net.net if isinstance(x,nn.Linear)]):dst.load_state_dict(src.state_dict())
    return net.eval()
def save(net,path):
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
def load(path):
    net=DirectNet();expected=net.state_dict()
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(expected):raise ValueError("checkpoint keys")
        state={}
        for k,x in expected.items():
            a=f[k]
            if a.shape!=tuple(x.shape) or a.dtype!=x.numpy().dtype or not np.isfinite(a).all():raise ValueError(k)
            state[k]=torch.from_numpy(a.copy())
    net.load_state_dict(state,strict=True);return net.eval()
class ActionEnv(GuidedReference):
    def __init__(self,cache,mode,path,train=True,rank=0,net=None):
        super().__init__(cache,mode,path,SUPERVISED_C["joint_order"]);self.set_gains(SUPERVISED_C["shared_guidance"])
        self.action_space=spaces.Box(-C["action_clip"],C["action_clip"],shape=(12,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(235,),dtype=np.float32)
        self.train_mode=train;self.rank=rank;self.count=0;self.net=net;self.external=np.zeros(12,np.float32)
        # Identify actual strip contacts that do not involve any named foot collider.
        self.foot_geoms={i for i in range(self.model.ngeom) if "foot" in (mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,i) or "").lower()}
        # Menagerie foot geometry may be unnamed; calf body sphere has class foot.
        for i in range(self.model.ngeom):
            body=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,int(self.model.geom_bodyid[i])) or ""
            if "calf" in body.lower() and int(self.model.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_SPHERE):self.foot_geoms.add(i)
    def reset(self,*,seed=None,options=None):
        if self.train_mode:
            seed=C["train_base_seed"]+self.rank*10000+self.count;self.count+=1
        super().reset(seed=seed,options=options)
        self.external=np.zeros(12,np.float32);return self.reference_observation(),{}
    def reference_action(self,o):
        if self.net is not None:
            with torch.no_grad():return np.clip(self.net(torch.from_numpy(o)[None])[0].numpy(),-C["action_clip"],C["action_clip"])
        return self.external
    def step(self,action):
        self.external=np.clip(np.asarray(action,np.float32),-C["action_clip"],C["action_clip"])
        d,m=self.data,self.model;x0=float(d.qpos[0])
        _,_,term,trunc,info=super().step(action)
        if not self.train_mode:return self.reference_observation(),0.,term,trunc,info
        R=d.xmat[self.base].reshape(3,3);local=R.T@d.qvel[:3];upright=float(R[2,2])
        strip=set(self.terrain_ids.tolist());snag=0.
        for i,c in enumerate(d.contact[:d.ncon]):
            a,b=int(c.geom1),int(c.geom2)
            if (a in strip)^(b in strip):
                other=b if a in strip else a
                if other not in self.foot_geoms and int(m.geom_bodyid[other])!=0:
                    force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force);snag+=max(0.,float(force[0]))
        progress=(float(d.qpos[0])-x0)/.02
        # Reward progress and tracking while penalizing corridor drift, tilt and loaded body collision.
        reward=1.2*progress+.4*np.exp(-((local[0]-.7)/.35)**2)+.15*upright-.5*abs(float(d.qpos[1]))-.3*min(snag/50.,2.)-.15*(1-upright)
        reward+=20 if info["reached"] else -25 if info["status"] in ("FALL","OUT_OF_CORRIDOR") else -8 if info["status"]=="STALL" else 0
        return self.reference_observation(),float(reward),term,trunc,info
class Log(BaseCallback):
    def __init__(self):super().__init__();self.steps=[];self.episodes=[]
    def _on_step(self):
        for info,d in zip(self.locals["infos"],self.locals["dones"]):
            if d:self.episodes.append({"step":self.num_timesteps,"status":info.get("status"),"progress":info.get("progress_x_m")})
        return True
    def _on_rollout_end(self):
        r=self.model.rollout_buffer.rewards
        self.steps.append({"step":self.num_timesteps,"mean_reward":float(np.mean(r)),"episodes":len(self.episodes),"successes":sum(x["status"]=="SUCCESS" for x in self.episodes),"falls":sum(x["status"]=="FALL" for x in self.episodes)})
        print(json.dumps(self.steps[-1]),flush=True)

def evaluate(cache,path,net,seeds,arm):
    rows=[]
    for mode in MODES:
        e=GuidedBaseline(cache,mode) if arm=="frozen" else ActionEnv(cache,mode,path,train=False,net=net)
        if arm=="frozen":e.set_gains(SUPERVISED_C["shared_guidance"])
        for seed in seeds[mode]:
            r=evaluate_one(e,seed,arm);r["terrain"]=mode;rows.append(r)
    return rows

def metrics(rows):
    return {terrain:{k:sum(r["status"]==k for r in rows if terrain=="all" or r["terrain"]==terrain) for k in ("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL","TIMEOUT")} for terrain in ("all",)+MODES}
def run(out,cache,ref):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    torch.set_num_threads(1)
    teacher=init_teacher(path)
    # Verify transferred mean exactly against ORT, using actual simulated observation.
    env=ActionEnv(cache,"fixed",path,train=False);sample,_=env.reset(seed=C["validation"]["fixed"][0])
    ref_action=env.reference.run(None,{"obs":sample[None]})[0]
    with torch.no_grad():mean=teacher(torch.from_numpy(sample)[None]).numpy()
    parity=float(np.max(np.abs(ref_action-mean)))
    if parity>1e-4:raise RuntimeError("teacher transfer mismatch")
    def make(mode,rank):
        def factory():return ActionEnv(cache,mode,path,train=True,rank=rank)
        return factory
    vec=SubprocVecEnv([make(mode,i) for i,mode in enumerate(MODES)],start_method="spawn")
    ppo=PPO("MlpPolicy",vec,n_steps=C["n_steps"],batch_size=C["batch_size"],n_epochs=C["n_epochs"],learning_rate=C["learning_rate"],gamma=.995,gae_lambda=.95,clip_range=.12,ent_coef=0.,max_grad_norm=.5,
            policy_kwargs={"net_arch":{"pi":[512,256,128],"vf":[128,128]},"activation_fn":nn.ELU,"log_std_init":-2.5,"ortho_init":False},seed=C["seed"],device="cpu",verbose=0)
    src=[v for v in teacher.net if isinstance(v,nn.Linear)]
    dst=[v for v in ppo.policy.mlp_extractor.policy_net if isinstance(v,nn.Linear)]+[ppo.policy.action_net]
    for s,d in zip(src,dst):d.load_state_dict(s.state_dict())
    with torch.no_grad():got=net_from_ppo(ppo)(torch.from_numpy(sample)[None]).numpy()
    assert float(np.max(np.abs(got-ref_action)))<1e-4
    cb=Log();ppo.learn(total_timesteps=C["training_steps"],callback=cb);vec.close()
    net=net_from_ppo(ppo);save(net,out/"terrain_transfer_ppo_v04.npz")
    (out/"training.json").write_text(json.dumps({"parity_max_abs":parity,"steps":int(ppo.num_timesteps),"rollouts":cb.steps,"episodes":cb.episodes},indent=2)+"\n")
    evaluate_checkpoint(out,cache,path,teacher,net,parity,int(ppo.num_timesteps))

def validation_gate(validation):
    a=validation["transfer"]["metrics"];b=validation["frozen"]["metrics"]
    return a["all"]["SUCCESS"]>b["all"]["SUCCESS"] and all(a[m]["FALL"]<=b[m]["FALL"] and a[m]["OUT_OF_CORRIDOR"]<=b[m]["OUT_OF_CORRIDOR"] for m in MODES)

def evaluate_checkpoint(out,cache,path,teacher,net,parity=None,steps=None):
    rep={"scope":"direct terrain-aware actor, PPO fine-tuned from attributed third-party source; fresh independent paired validation/test","initialization_max_abs_error":parity,"steps":steps,"validation":{},"test":{}}
    for split in ("validation","test"):
        for arm,n in [("frozen",None),("teacher",teacher),("transfer",net)]:
            rows=evaluate(cache,path,n,C[split],arm);rep[split][arm]={"metrics":metrics(rows),"trials":rows}
            (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
        if split=="validation":
            rep["validation_gate_passed"]=bool(validation_gate(rep["validation"]))
            rep["selected_default"]="transfer" if rep["validation_gate_passed"] else "frozen"
            (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    if a.checkpoint:
        a.output.mkdir(parents=True,exist_ok=False);cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache);torch.set_num_threads(1)
        evaluate_checkpoint(a.output,cache,path,init_teacher(path),load(a.checkpoint))
    else:run(a.output,a.cache,a.reference_cache)
