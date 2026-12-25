# SPDX-License-Identifier: Apache-2.0
"""Simulation-only height-aware residual locomotion over transverse rubble strips."""
import argparse
import json
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from benchmark.fetch_assets import ROOT, ensure_assets
from benchmark.physics_benchmark import make_model, policy_session, DEFAULT, NAMES, STEP, DECIMATION, SPEC

class TerrainEnv(gym.Env):
    """Oracle geometry samples plus proprioception; frozen public PPO underneath."""
    metadata={"render_modes":[]}
    def __init__(self, cache, scale=1., speed=.70, randomize=False, horizon=1000):
        super().__init__()
        self.model=make_model("rubble",cache)
        self.data=mujoco.MjData(self.model)
        self.policy=policy_session(cache)
        self.input_name=self.policy.get_inputs()[0].name
        m=self.model
        self.base=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"base")
        joints=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in NAMES]
        self.qa=m.jnt_qposadr[joints];self.va=m.jnt_dofadr[joints]
        self.aids=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,n.removesuffix("_joint")) for n in NAMES])
        self.terrain_ids=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f"terrain_{i}") for i in range(4)])
        self.orig=np.array(SPEC["scenes"]["rubble"]["terrain"],dtype=float)
        self.observation_space=spaces.Box(-np.inf,np.inf,(54,),np.float32)
        self.action_space=spaces.Box(-1.,1.,(13,),np.float32)
        self.scale=scale;self.speed=speed;self.randomize=randomize;self.horizon=horizon
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        m,d=self.model,self.data
        self.layout=self.orig.copy()
        if self.randomize:
            self.layout[:,0]+=self.np_random.uniform(-.075,.075,4)
            self.layout[:,4]*=self.np_random.uniform(.85,1.12,4)
        self.layout[:,4]*=self.scale
        for i,(x,y,hx,hy,hz) in zip(self.terrain_ids,self.layout):
            m.geom_pos[i]=[x,y,hz];m.geom_size[i]=[hx,hy,hz]
        mujoco.mj_setConst(m,d)
        mujoco.mj_resetData(m,d)
        x,y=self.np_random.uniform(-.07,.07,2);yaw=self.np_random.uniform(-.1,.1)
        d.qpos[:3]=[x,y,.34];d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
        d.qpos[self.qa]=DEFAULT;mujoco.mj_forward(m,d)
        self.last=np.zeros(12);self.t=0;self.max_x=float(x);self.stall=0
        return self.obs(),{}
    def heights(self):
        x,y=self.data.qpos[:2]
        out=[]
        for dx in [-.25,0.,.15,.30,.45,.60]:
            h=max([2*hz for cx,cy,hx,hy,hz in self.layout if abs(x+dx-cx)<=hx and abs(y-cy)<=hy] or [0.])
            out.append(h/.13)
        return np.array(out)
    def proprio(self):
        d=self.data
        R=d.xmat[self.base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0])
        vel=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,self.base,vel,1)
        cmd=np.array([self.speed,-np.clip(.6*d.qpos[1],-.20,.20),np.clip(-1.5*yaw,-.8,.8)])*min(1,self.t/25)
        o=np.r_[vel[:3]*.2,R.T@np.array([0.,0.,-1.]),cmd,d.qpos[self.qa]-DEFAULT,d.qvel[self.va]*.05,self.last].astype(np.float32)
        return o, R, vel
    def obs(self):
        o,R,vel=self.proprio()
        return np.r_[o,self.heights(),vel[3]*2.,self.data.qpos[1],self.data.qpos[2]].astype(np.float32)
    def step(self,action):
        d,m=self.data,self.model
        x0=float(d.qpos[0]);action=np.clip(np.asarray(action),-1.,1.)
        o,R,vel=self.proprio()
        o[6]=np.clip(o[6]+action[-1]*.25*min(1.,self.t/25),0.,.95)
        self.last=self.policy.run(None,{self.input_name:o[None]})[0].reshape(-1)
        target=DEFAULT+.25*np.clip(self.last,-100,100)+action[:12]*.15
        for _ in range(DECIMATION):
            torque=25*(target-d.qpos[self.qa])-.5*d.qvel[self.va]
            d.ctrl[self.aids]=np.clip(torque,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d)
        self.t+=1;upright=float(d.xmat[self.base].reshape(3,3)[2,2])
        x,y,z=map(float,d.qpos[:3])
        if x>self.max_x+.015:self.max_x=x;self.stall=0
        else:self.stall+=1
        fallen=self.t>15 and (z<.19 or upright<.55)
        out=abs(y)>.8 or x<-.5
        reached=x>=3.25 and abs(y)<.35 and not fallen
        stuck=self.stall>=200
        reward=2*(x-x0)/STEP+.06*upright-.08*abs(y)-.02*float(np.mean(np.square(action)))-.05*abs(1-upright)
        reward+=-30 if fallen or out else -12 if stuck else 30 if reached else 0
        info={"progress_x_m":x,"lateral_m":y,"max_progress_x_m":self.max_x,"fallen":bool(fallen),"reached":bool(reached),"steps":self.t,"status":"FALL" if fallen else "OUT_OF_CORRIDOR" if out else "SUCCESS" if reached else "STALL" if stuck else "TIMEOUT" if self.t>=self.horizon else "RUNNING"}
        return self.obs(),float(reward),bool(fallen or out or reached or stuck),bool(self.t>=self.horizon),info

def evaluate(env, actor, seeds):
    rows=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed);ret=0.
        while True:
            a=np.zeros(13,np.float32) if actor is None else actor(obs)
            obs,r,term,trunc,info=env.step(a);ret+=r
            if term or trunc:break
        rows.append({"seed":seed,"return":round(ret,3),**info})
    return rows


DEFAULT_SEEDS=[101,202,303,404,505,606]
def export_actor(model, path):
    import torch
    layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    arrays={f"{key}{i}":getattr(layer,attr).detach().cpu().numpy() for i,layer in enumerate(layers) for key,attr in [("w","weight"),("b","bias")]}
    np.savez_compressed(path,**arrays)

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:
        layers=[(z[f"w{i}"],z[f"b{i}"]) for i in range(3)]
    if [(w.shape,b.shape) for w,b in layers]!=[((64,54),(64,)),((64,64),(64,)),((13,64),(13,))]:
        raise ValueError("Invalid terrain actor shapes")
    if any(not (np.isfinite(w).all() and np.isfinite(b).all()) for w,b in layers):
        raise ValueError("Nonfinite terrain weights")
    def actor(x):
        for i,(w,b) in enumerate(layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1.,1.)
    return actor

def main():
    import torch
    from stable_baselines3 import PPO
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps-per-stage",type=int,default=8192)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--eval-seeds",nargs="+",type=int,default=DEFAULT_SEEDS)
    p.add_argument("--checkpoint",type=Path,help="evaluate existing actor, no training")
    a=p.parse_args()
    if a.seed in a.eval_seeds or a.steps_per_stage<128 or a.steps_per_stage%128:p.error("use disjoint eval seed(s) and step counts divisible by 128")
    torch.set_num_threads(1)
    a.output.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(a.cache)
    train_env=TerrainEnv(cache,scale=.5,randomize=True)
    baseline=TerrainEnv(cache)
    if a.checkpoint:
        actor=load_actor(a.checkpoint);phases=[];trained_steps=None
    else:
        model=PPO("MlpPolicy",train_env,n_steps=512,batch_size=128,n_epochs=5,learning_rate=3e-4,gamma=.995,gae_lambda=.95,clip_range=.2,
                  policy_kwargs={"net_arch":[64,64],"log_std_init":-1.2}, seed=a.seed,device="cpu",verbose=0)
        with torch.no_grad():model.policy.action_net.weight.zero_(); model.policy.action_net.bias.zero_()
        phases=[]
        for i,scale in enumerate([.5,.75,1.]):
            train_env.scale=scale
            if i: model._last_obs=None
            model.learn(total_timesteps=a.steps_per_stage,reset_num_timesteps=(i==0))
            phase={"scale":scale,"total_steps":int(model.num_timesteps)}
            phases.append(phase);print(phase,flush=True)
        export_actor(model,a.output/"terrain_residual.npz")
        actor=load_actor(a.output/"terrain_residual.npz")
        obs,_=baseline.reset(seed=123456)
        np.testing.assert_allclose(actor(obs),model.predict(obs,deterministic=True)[0],rtol=1e-4,atol=1e-5)
        trained_steps=model.num_timesteps
    results={}
    for label,randomize in [("fixed_rubble",False),("perturbed_rubble",True)]:
        ev=TerrainEnv(cache,randomize=randomize)
        results[label]={"baseline":evaluate(ev,None,a.eval_seeds),"trained":evaluate(ev,actor,a.eval_seeds)}
        print(label,results[label],flush=True)
    report={"scope":"simulation only; oracle terrain profile and proprioceptive observations, frozen third-party base; no independent low-level controller claim",
        "train_seed":a.seed,"eval_seeds":a.eval_seeds,"environment_steps":trained_steps,"curriculum":phases,
        "base_speed_m_s":.7,"residual_limit_rad":.15,"velocity_residual_limit_m_s":.25,"horizon_s":20., "results":results}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
