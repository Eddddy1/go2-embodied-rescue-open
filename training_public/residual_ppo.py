# SPDX-License-Identifier: Apache-2.0
"""Public-scene residual PPO using the frozen, licensed third-party Go2 actor.

New simulator-only training adapter, inspired by residual RL. Not the
historical phase-actor/RSL-RL descent run. No hardware interfaces.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,policy_session,DEFAULT,NAMES,STEP,DECIMATION

class ResidualEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,cache,scene="rubble",horizon=500):
        super().__init__()
        self.model=make_model(scene,cache);self.data=mujoco.MjData(self.model)
        self.policy=policy_session(cache);self.input_name=self.policy.get_inputs()[0].name
        self.base=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"base")
        joints=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES]
        self.qa=self.model.jnt_qposadr[joints];self.va=self.model.jnt_dofadr[joints]
        self.aids=np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
        self.observation_space=spaces.Box(-np.inf,np.inf,(45,),np.float32)
        self.action_space=spaces.Box(-1.,1.,(12,),np.float32)
        self.horizon=horizon
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model,self.data)
        y=float(self.np_random.uniform(-.07,.07)); yaw=float(self.np_random.uniform(-.1,.1))
        self.data.qpos[:3]=[float(self.np_random.uniform(-.07,.07)),y,.34]
        self.data.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
        self.data.qpos[self.qa]=DEFAULT;mujoco.mj_forward(self.model,self.data)
        self.last=np.zeros(12);self.t=0
        return self.obs(),{}
    def obs(self):
        d=self.data;R=d.xmat[self.base].reshape(3,3);vel=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,self.base,vel,1)
        return np.r_[vel[:3]*.2,R.T@np.array([0.,0.,-1.]),[.5*min(1,self.t/25),0.,0.],d.qpos[self.qa]-DEFAULT,d.qvel[self.va]*.05,self.last].astype(np.float32)
    def step(self,action):
        d=self.data;m=self.model;x=float(d.qpos[0]);o=self.obs()
        self.last=self.policy.run(None,{self.input_name:o[None]})[0].reshape(-1)
        correction=np.clip(np.asarray(action),-1,1)*.12
        target=DEFAULT+.25*np.clip(self.last,-100,100)+correction
        for _ in range(DECIMATION):
            u=25*(target-d.qpos[self.qa])-.5*d.qvel[self.va]
            d.ctrl[self.aids]=np.clip(u,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1]);mujoco.mj_step(m,d)
        self.t+=1;upright=float(d.xmat[self.base].reshape(3,3)[2,2])
        progress=float(d.qpos[0])-x
        fallen=self.t>15 and (d.qpos[2]<.19 or upright<.55)
        reached=d.qpos[0]>=3.25 and abs(d.qpos[1])<.6
        reward=2*progress/STEP+.1*upright-.03*float(np.mean(np.square(action)))-.05*abs(float(d.qpos[1]))
        reward+=-8 if fallen else 3 if reached else 0
        info={"progress_x_m":float(d.qpos[0]),"fallen":bool(fallen),"reached":bool(reached),"steps":self.t}
        return self.obs(),float(reward),bool(fallen or reached),bool(self.t>=self.horizon),info

def evaluate(env,policy,seeds):
    rows=[]
    for seed in seeds:
        o,_=env.reset(seed=seed);ret=0.
        while True:
            action=np.zeros(12,np.float32) if policy is None else policy.predict(o,deterministic=True)[0]
            o,r,terminated,truncated,info=env.step(action);ret+=r
            if terminated or truncated:break
        rows.append({"seed":seed,"return":round(ret,3),**info})
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--eval-seeds",nargs="+",type=int,default=[101,202,303])
    a=p.parse_args()
    if a.steps<128 or a.steps%128:p.error("steps must be a positive multiple of 128")
    if a.seed in a.eval_seeds:p.error("training seed cannot be an evaluation seed")
    a.output.mkdir(parents=True,exist_ok=False)
    env=ResidualEnv(ensure_assets(a.cache))
    base=evaluate(env,None,a.eval_seeds)
    model=PPO("MlpPolicy",env,n_steps=128,batch_size=64,n_epochs=4,learning_rate=3e-4,
              gamma=.99,gae_lambda=.95,clip_range=.2,policy_kwargs={"net_arch":[64,64]},
              seed=a.seed,device="cpu",verbose=0)
    # Limit the initial residual mean: a near-zero correction is a meaningful frozen-backbone baseline.
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
    model.learn(total_timesteps=a.steps)
    model.save(a.output/"residual_ppo")
    trained=evaluate(env,model,a.eval_seeds)
    report={"scope":"short simulation-only residual learning smoke; not original competition policy",
            "environment_steps":model.num_timesteps,"train_seed":a.seed,"eval_seeds":a.eval_seeds,
            "base_policy_frozen":True,"residual_limit_rad":.12,"baseline":base,"trained":trained}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
