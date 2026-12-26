# SPDX-License-Identifier: Apache-2.0
"""Native closed-loop recovery PPO, simulation only, separate matched pose cohorts."""
import argparse
import json
from pathlib import Path
import math
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,NAMES,DEFAULT,STEP,DECIMATION
from training_public.terrain_getup_v05 import REST,CONDITIONS,summary

C=json.loads((ROOT/"configs/terrain_getup_ppo_v05.json").read_text())
SCALE=np.tile([1.,1.8,1.25],4).astype(np.float32)
class RecoveryEnv(gym.Env):
    def __init__(self,cache,condition,rank=0,train=False):
        super().__init__()
        self.models={mode:make_model(mode,cache) for mode in ("open","rubble")}
        self.condition=condition;self.rank=rank;self.train=train;self.count=0
        self.action_space=spaces.Box(-1.,1.,shape=(12,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(48,),dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        if self.train:
            seed=C["train_base_seed"]+self.rank*10000+self.count;self.count+=1
        super().reset(seed=seed)
        rng=self.np_random
        self.seed_value=int(seed)
        self.terrain="open" if seed%2==0 else "rubble"
        m=self.m=self.models[self.terrain];d=self.d=mujoco.MjData(m)
        self.base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
        js=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES])
        self.qa,self.va=m.jnt_qposadr[js],m.jnt_dofadr[js]
        self.ai=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
        self.lo,self.hi=m.jnt_range[js].T
        self.feet={i for i in range(m.ngeom) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or "") in ("FL","FR","RL","RR")}
        self.floor=.05 if self.terrain=="rubble" else 0.
        x=1.0 if self.terrain=="rubble" else 0.
        roll={"crouched":0.,"side_left":math.pi/2,"side_right":-math.pi/2}[self.condition]
        # Train-only curriculum: begin side initializations at 35–65 degrees
        # and shift to the evaluation full side roll after 60 episodes/worker.
        if self.train and self.condition!="crouched":
            frac=min(1.,self.count/60.)
            roll*=rng.uniform(.40+.60*frac,.75+.25*frac)
        roll+=float(rng.uniform(-.12,.12))
        d.qpos[:3]=[x+float(rng.uniform(-.05,.05)),float(rng.uniform(-.08,.08)),self.floor+(.16 if self.condition=="crouched" else .30)]
        d.qpos[3:7]=[math.cos(roll/2),math.sin(roll/2),0,0]
        d.qpos[self.qa]=np.clip(REST+rng.uniform(-.12,.12,12),self.lo,self.hi)
        mujoco.mj_forward(m,d)
        for _ in range(20):self.advance(np.clip(REST,self.lo,self.hi))
        self.initial=d.qpos[:3].copy();self.initial_up=float(d.xmat[self.base,8])
        self.target=d.qpos[self.qa].copy();self.last=np.zeros(12,np.float32)
        self.stable=self.max_stable=self.t=0
        self.initial_height=float(d.qpos[2])
        return self.obs(),{}
    def advance(self,target):
        d,m=self.d,self.m
        for _ in range(DECIMATION):
            tau=25*(target-d.qpos[self.qa])-.5*d.qvel[self.va]
            d.ctrl[self.ai]=np.clip(tau,m.actuator_ctrlrange[self.ai,0],m.actuator_ctrlrange[self.ai,1])
            mujoco.mj_step(m,d)
    def obs(self):
        d=self.d;R=d.xmat[self.base].reshape(3,3)
        return np.r_[R.T@np.array([0.,0.,-1.]),d.qvel[3:6]*.2,(d.qpos[self.qa]-DEFAULT),d.qvel[self.va]*.05,
                     self.last,d.qpos[2]-self.floor,(d.qpos[:2]-self.initial[:2]),R.T@d.qvel[:3]].astype(np.float32)
    def step(self,action):
        a=np.clip(np.asarray(action,np.float32),-1,1)
        d,m=self.d,self.m
        target=np.clip(DEFAULT+a*SCALE,self.lo,self.hi)
        self.target+=np.clip(target-self.target,-.12,.12)
        self.advance(self.target);self.last=a;self.t+=1
        up=float(d.xmat[self.base,8]);z=float(d.qpos[2]-self.floor)
        speed=float(np.linalg.norm(d.qvel[:3]));omega=float(np.linalg.norm(d.qvel[3:6]))
        shift=float(np.linalg.norm(d.qpos[:2]-self.initial[:2]))
        feet=set()
        for i,c in enumerate(d.contact[:d.ncon]):
            a1,b1=int(c.geom1),int(c.geom2)
            if a1 in self.feet and int(m.geom_bodyid[b1])==0:foot=a1
            elif b1 in self.feet and int(m.geom_bodyid[a1])==0:foot=b1
            else:continue
            f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
            if f[0]>1.:feet.add(foot)
        pose=up>.94 and .24<z<.43 and speed<.18 and omega<.4 and len(feet)>=3 and shift<.65
        self.stable=self.stable+1 if pose else 0;self.max_stable=max(self.max_stable,self.stable)
        done=bool(self.t>=220 or shift>1.50 or not np.isfinite(d.qpos).all())
        success=bool(done and self.stable*STEP>=1.0 and shift<.65)
        # Dense measured posture, stance, height and bounded excursion reward.
        # Success and failure terms count only at the terminal step.
        reward=1.5*up+2.0*np.clip(z,0,.33)+.15*len(feet)+.6*float(pose)-.12*speed-.06*omega-.7*shift-.03*float(np.mean(self.last**2))
        if done:reward+=15 if success else -8
        info=dict(condition=self.condition,seed=self.seed_value,terrain=self.terrain,success=success,
                  initial_upright=self.initial_up,initial_height_m=self.initial_height,
                  final_upright=up,final_height_m=z,final_stable_s=self.stable*STEP,max_stable_s=self.max_stable*STEP,displacement_m=shift)
        return self.obs(),float(reward),done,False,info

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(48,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,12))
    def forward(self,x):return self.net(x)
def extract(model):
    actor=Actor();src=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,nn.Linear)]+[model.policy.action_net]
    with torch.no_grad():
        for a,b in zip([l for l in actor.net if isinstance(l,nn.Linear)],src):a.load_state_dict(b.state_dict())
    return actor.eval()
def save(actor,path):
    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in actor.state_dict().items()})
def load(path):
    a=Actor();expected=a.state_dict()
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(expected):raise ValueError("checkpoint keys")
        state={}
        for k,v in expected.items():
            arr=f[k]
            if arr.shape!=tuple(v.shape) or arr.dtype!=np.float32 or not np.isfinite(arr).all():raise ValueError(k)
            state[k]=torch.from_numpy(arr.copy())
    a.load_state_dict(state);return a.eval()
class Log(BaseCallback):
    def __init__(self):
        super().__init__();self.rows=[];self.episodes=[]
    def _on_step(self):
        for done,info in zip(self.locals["dones"],self.locals["infos"]):
            if done:self.episodes.append({k:info[k] for k in ("condition","seed","success","initial_upright","final_upright","final_stable_s","displacement_m")})
        return True
    def _on_rollout_end(self):
        r=dict(step=self.num_timesteps,completed=len(self.episodes),successes=sum(x["success"] for x in self.episodes),mean_reward=float(np.mean(self.model.rollout_buffer.rewards)))
        self.rows.append(r);print(r,flush=True)
def eval_actor(cache,seeds,actor):
    rows=[]
    for c in CONDITIONS:
        e=RecoveryEnv(cache,c)
        for seed in seeds:
            o,_=e.reset(seed=seed)
            for t in range(220):
                if actor is None:
                    # Same zero residual standing target, rate-limited from reset.
                    a=np.zeros(12,np.float32)
                else:
                    with torch.no_grad():a=actor(torch.from_numpy(o)[None])[0].numpy()
                o,_,done,_,info=e.step(a)
                if done:break
            rows.append(info)
    return {"trials":rows,"summary":summary(rows)}
def run(out,cache,checkpoint=None):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);torch.set_num_threads(1)
    assert not set(C["test"])&set(C["validation"])
    if checkpoint:actor=load(checkpoint);steps=None
    else:
        def factory(c,r):
            return lambda:RecoveryEnv(cache,c,r,True)
        v=SubprocVecEnv([factory(c,r) for r,c in enumerate(CONDITIONS)],start_method="spawn")
        model=PPO("MlpPolicy",v,n_steps=C["n_steps"],batch_size=C["batch_size"],n_epochs=C["n_epochs"],learning_rate=C["learning_rate"],
                  gamma=.995,gae_lambda=.95,clip_range=.15,ent_coef=.002,device="cpu",seed=C["seed"],
                  policy_kwargs=dict(net_arch=dict(pi=[128,64],vf=[128,64]),activation_fn=nn.Tanh,log_std_init=-1.4),verbose=0)
        # Start from the direct standing target (zero mean correction).
        with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
        cb=Log();model.learn(total_timesteps=C["training_steps"],callback=cb);v.close()
        actor=extract(model);steps=int(model.num_timesteps)
        save(actor,out/"terrain_getup_ppo_v05.npz")
        (out/"training.json").write_text(json.dumps({"steps":steps,"rollouts":cb.rows,"episodes":cb.episodes},indent=2)+"\n")
    rep={"scope":"simulation-only pose recovery, proprioceptive PPO; no locomotion handoff or hardware claim","config":C,"training_steps":steps}
    for split in ("validation","test"):
        arms={k:eval_actor(cache,C[split],a) for k,a in (("direct_stand",None),("ppo",actor))}
        rep[split]=arms
        print(split,{k:v["summary"] for k,v in arms.items()},flush=True)
        if split=="validation":
            a,b=arms["ppo"]["summary"],arms["direct_stand"]["summary"]
            rep["validation_gate_passed"]=a["all"]["success"]>b["all"]["success"] and all(a[c]["success"]>=b[c]["success"] for c in CONDITIONS)
            rep["selected"]="ppo" if rep["validation_gate_passed"] else "direct_stand"
        (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();run(a.output,a.cache,a.checkpoint)
