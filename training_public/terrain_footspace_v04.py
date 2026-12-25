# SPDX-License-Identifier: Apache-2.0
"""Learned per-leg Cartesian foot residual with contact-snag and clearance signals."""
import argparse
import csv
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.terrain_joint_ppo_v04 import JointResidualEnv,MODES,summary,gate
from training_public.terrain_contact_v04 import LEGS
from training_public.terrain_v02 import RAY_GROUP,RAY_DOWN

CONFIG=Path(__file__).with_name("terrain_footspace_v04.json")
OBS_DIM=82
ACT_DIM=12
FOOT_LIMITS=np.array([.035,.020,.055])
JOINT_LIMITS=np.array([.10,.22,.25])
DLS_DAMPING=.055

def damped_map(jac,delta):
    """Local differential kinematic mapping, not an inverse-dynamics controller."""
    jac=np.asarray(jac,dtype=np.float64);delta=np.asarray(delta,dtype=np.float64)
    if jac.shape!=(3,3) or delta.shape!=(3,) or not np.isfinite(jac).all() or not np.isfinite(delta).all():
        raise ValueError("invalid Jacobian or displacement")
    return np.clip(jac.T@np.linalg.solve(jac@jac.T+DLS_DAMPING**2*np.eye(3),delta),-JOINT_LIMITS,JOINT_LIMITS)

class FootspaceEnv(JointResidualEnv):
    def __init__(self,cache,mode=None,train_seed=4701):
        super().__init__(cache,True,mode,train_seed)
        self.observation_space=spaces.Box(-10.,10.,(OBS_DIM,),np.float32)
        self.jac=np.zeros((3,self.native.model.nv))
        self.foot_ids=[mujoco.mj_name2id(self.native.model,mujoco.mjtObj.mjOBJ_GEOM,leg) for leg in LEGS]
        self.hit=np.array([-1],dtype=np.int32)
    def reset(self,*,seed=None,options=None):
        # Different training-layout seed namespace, independent of matched PPO experiment.
        if self.fixed_mode is None:
            e=self.native
            modes=[["fixed","perturbed"],["fixed","perturbed","irregular"],list(MODES)][self.stage]
            e.mode=modes[int(self.episode_rng.integers(len(modes)))];e.scale=[.65,.85,1.][self.stage];e.randomize=e.mode!="fixed"
            use_seed=int(self.episode_rng.integers(20000000,30000000))
            e.reset(seed=use_seed)
            self.prev=np.zeros(12,np.float32);self.load,self.slip,self.nonfoot,_=self.probe.sample()
            self.ep_return=0.;self.ep_slip=0.;self.ep_nonfoot=0.;self.ep_act=0.;self.ep_vx_error=0.;self.episode_seed=use_seed
            self.ep_clearance=0.;self.ep_snag=0.
            return self.obs(),{}
        obs,info=super().reset(seed=seed,options=options)
        self.ep_clearance=0.;self.ep_snag=0.
        return obs,info
    def foot_clearance(self):
        e=self.native;m,d=e.model,e.data
        result=[]
        for gid in self.foot_ids:
            pos=d.geom_xpos[gid].copy();origin=pos.copy();origin[2]+=.35
            dist=mujoco.mj_ray(m,d,origin,RAY_DOWN,RAY_GROUP,True,-1,self.hit)
            # Collision sphere radius and downward range at actual foot projection.
            result.append(-.20 if dist<0 else float(pos[2]-m.geom_size[gid,0]-(origin[2]-dist)))
        return np.array(result)
    def obs(self):
        e=self.native;o,R,v=e.proprio()
        return np.clip(np.r_[o,v[3:]*2.,np.clip(self.load/30.,0.,3.),np.clip(self.slip,0.,3.),
            np.clip(self.probe.leg_nonfoot/30.,0.,3.),self.foot_clearance()/.13,self.prev,e.heights()],-10.,10.).astype(np.float32)
    def joint_delta(self,act):
        e=self.native;m,d=e.model,e.data
        R=d.xmat[e.base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0])
        c,s=math.cos(yaw),math.sin(yaw)
        planar=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        out=np.zeros(12)
        for i,gid in enumerate(self.foot_ids):
            # Each action represents continuous desired foot displacement, not a joint target.
            body=int(m.geom_bodyid[gid]);mujoco.mj_jac(m,d,self.jac,None,d.geom_xpos[gid],body)
            loaded=self.load[i]>5.;snag=self.probe.leg_nonfoot[i]>5.
            gate=.30 if loaded else 1.
            if snag:gate=max(gate,.6)
            target=planar@(act[i*3:i*3+3]*FOOT_LIMITS*gate)
            J=self.jac[:,e.va[i*3:i*3+3]]
            out[i*3:i*3+3]=damped_map(J,target)
        return out
    def step(self,action):
        e=self.native;m,d=e.model,e.data;x0=float(d.qpos[0]);a=np.clip(np.asarray(action,np.float32),-1.,1.)
        prev=self.prev.copy();self.prev=.70*self.prev+.30*a
        delta=self.joint_delta(self.prev)*min(1.,e.t/25.)
        if e.t<25:delta[:]=0.
        o,R,v=e.proprio();cmd_x=float(o[6]);e.last=e.policy.run(None,{e.input_name:o[None]})[0].reshape(-1)
        target=DEFAULT+.25*np.clip(e.last,-100,100)+delta
        for _ in range(DECIMATION):
            torque=25*(target-d.qpos[e.qa])-.5*d.qvel[e.va]
            d.ctrl[e.aids]=np.clip(torque,m.actuator_ctrlrange[e.aids,0],m.actuator_ctrlrange[e.aids,1]);mujoco.mj_step(m,d)
        e.t+=1;R=d.xmat[e.base].reshape(3,3);upright=float(R[2,2]);v=R.T@d.qvel[:3]
        x,y,z=map(float,d.qpos[:3])
        if x>e.max_x+.015:e.max_x=x;e.stall=0
        else:e.stall+=1
        fallen=e.t>15 and (z<.19 or upright<.55)
        out=abs(y)>.8 or x<-.5 or x>=5.
        reached=3.25<=x<5. and abs(y)<.35 and not fallen and not out
        stuck=e.stall>=200;timeout=e.t>=e.horizon
        status="FALL" if fallen else "OUT_OF_CORRIDOR" if out else "SUCCESS" if reached else "STALL" if stuck else "TIMEOUT" if timeout else "RUNNING"
        self.load,self.slip,self.nonfoot,max_slip=self.probe.sample();clearance=self.foot_clearance();tracking=abs(cmd_x-float(v[0]))
        # Snag-specific penalty stronger than the earlier joint PPO.
        reward=2*(x-x0)/STEP+.05*upright-.15*tracking-.10*abs(y)-.12*(1-upright)
        reward-=.08*float(np.mean(self.slip))+.35*min(self.nonfoot/40.,3.)
        swing=self.load<=5.
        reward-=.06*float(np.mean(np.maximum(0.,.018-clearance[swing])/.13)) if np.any(swing) else 0.
        reward-=.02*float(np.mean(self.prev**2))+.04*float(np.mean((self.prev-prev)**2))
        reward+=-45 if fallen or out else -15 if stuck else 40 if reached else 0
        self.ep_return+=reward;self.ep_slip+=float(np.mean(self.slip));self.ep_nonfoot+=self.nonfoot>5.
        self.ep_act+=float(np.mean(np.abs(delta)));self.ep_vx_error+=tracking;self.ep_clearance+=float(np.mean(clearance));self.ep_snag+=float(np.sum(self.probe.leg_nonfoot))
        info={"seed":self.episode_seed,"mode":e.mode,"progress_x_m":x,"max_progress_x_m":max(x,e.max_x),"lateral_m":y,
              "fallen":bool(fallen),"reached":bool(reached),"steps":e.t,"status":status,"return":float(self.ep_return),
              "mean_foot_slip_m_s":self.ep_slip/e.t,"nonfoot_contact_fraction":self.ep_nonfoot/e.t,"mean_abs_joint_residual_rad":self.ep_act/e.t,
              "mean_abs_vx_error_m_s":self.ep_vx_error/e.t,"mean_clearance_m":self.ep_clearance/e.t,"mean_leg_nonfoot_force_n":self.ep_snag/e.t}
        return self.obs(),float(reward),bool(fallen or out or reached or stuck),bool(timeout),info

def export_actor(model,path):
    import torch
    layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    np.savez_compressed(path,**{f"{key}{i}":getattr(layer,attr).detach().cpu().numpy() for i,layer in enumerate(layers) for key,attr in [("w","weight"),("b","bias")]})

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:layers=[(z[f"w{i}"],z[f"b{i}"]) for i in range(3)]
    if [(w.shape,b.shape) for w,b in layers]!=[((64,OBS_DIM),(64,)),((64,64),(64,)),((12,64),(12,))] or any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in layers):
        raise ValueError("invalid footspace actor")
    def actor(o):
        x=np.asarray(o,np.float32)
        if x.shape!=(OBS_DIM,) or not np.isfinite(x).all():return np.zeros(12,np.float32)
        for i,(w,b) in enumerate(layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1.,1.)
    return actor

def evaluate(cache,actor,seeds):
    rows={}
    for mode in MODES:
        env=FootspaceEnv(cache,mode);trials=[]
        for seed in seeds[mode]:
            o,_=env.reset(seed=seed)
            while True:
                a=np.zeros(12,np.float32) if actor is None else actor(o)
                o,r,t,u,info=env.step(a)
                if t or u:break
            trials.append(info)
        rows[mode]=trials
    return rows

def train(cache,c,out):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    torch.set_num_threads(1);env=FootspaceEnv(cache,train_seed=c["layout_rng_seed"]);mon=Monitor(env);curve=[]
    class Recorder(BaseCallback):
        def _on_step(self):
            for done,inf in zip(self.locals["dones"],self.locals["infos"]):
                if done:
                    row={k:v for k,v in inf.items() if k not in ("terminal_observation","episode","TimeLimit.truncated")}
                    row.update({"environment_steps":int(self.num_timesteps),"stage":env.stage});curve.append(row)
            return True
    model=PPO("MlpPolicy",mon,n_steps=512,batch_size=128,n_epochs=4,learning_rate=2.5e-4,gamma=.995,gae_lambda=.95,
            policy_kwargs={"net_arch":[64,64],"log_std_init":-1.5},seed=c["ppo_seed"],device="cpu",verbose=0)
    with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
    cb=Recorder()
    for stage in range(3):
        env.stage=stage
        if stage:model._last_obs=None
        model.learn(total_timesteps=c["steps_per_stage"],reset_num_timesteps=stage==0,callback=cb)
        print("stage",stage,"steps",model.num_timesteps,"completed",sum(x["stage"]==stage for x in curve),flush=True)
        (out/"training_curve.json").write_text(json.dumps(curve,indent=2)+"\n")
        export_actor(model,out/"terrain_footspace_v04.npz")
    actor=load_actor(out/"terrain_footspace_v04.npz")
    test=FootspaceEnv(cache,"fixed");o,_=test.reset(seed=9000002)
    np.testing.assert_allclose(model.predict(o,deterministic=True)[0],actor(o),atol=1e-5,rtol=1e-4)
    return actor,curve,int(model.num_timesteps)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--config",type=Path,default=CONFIG)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();c=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
    assert c["steps_per_stage"]%512==0
    assert not(set(sum(c["validation"].values(),[]))&set(sum(c["test"].values(),[])))
    cache=ensure_assets(a.cache)
    if a.checkpoint:actor=load_actor(a.checkpoint);curve=[];steps=None
    else:actor,curve,steps=train(cache,c,a.output)
    validation={k:evaluate(cache,policy,c["validation"]) for k,policy in [("baseline",None),("footspace",actor)]}
    selected="footspace" if gate(validation["footspace"],validation["baseline"]) else "baseline"
    print("validation",selected,{k:summary(v) for k,v in validation.items()},flush=True)
    test={k:evaluate(cache,policy,c["test"]) for k,policy in [("baseline",None),("footspace",actor)]}
    print("test",{k:summary(v) for k,v in test.items()},flush=True)
    (a.output/"report.json").write_text(json.dumps({"scope":"simulation-only learned Cartesian foot-target residual via DLS differential IK, frozen actor; contact and ray sensor proxies",
            "config":c,"steps":steps,"training_curve":curve,"validation":validation,"selected":selected,"test":test},indent=2)+"\n")
    if curve:
        with (a.output/"training_curve.csv").open("w") as f:
            fields=["environment_steps","stage","mode","seed","return","reached","fallen","steps","status","mean_foot_slip_m_s","mean_abs_joint_residual_rad","mean_abs_vx_error_m_s","mean_clearance_m","mean_leg_nonfoot_force_n"]
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(curve)
if __name__=="__main__":main()
