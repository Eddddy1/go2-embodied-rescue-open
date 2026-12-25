# SPDX-License-Identifier: Apache-2.0
"""Matched-budget native physics learned joint residuals: contact vs contact+range."""
import argparse
import csv
import json
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.terrain_v03 import MultiTerrainEnv,MODES
from training_public.terrain_contact_v04 import ContactProbe
from training_public.terrain_v02 import summarize

CONFIG=Path(__file__).with_name("terrain_joint_ppo_v04.json")
OBS_DIM=74
ACT_DIM=12
RESIDUAL_LIMITS=np.tile([.08,.12,.12],4)
class JointResidualEnv(gym.Env):
    """Frozen base gait plus learned per-joint target deltas, not command changes."""
    metadata={"render_modes":[]}
    def __init__(self,cache,ray=True,mode=None,train_seed=4101):
        super().__init__()
        self.ray=ray;self.fixed_mode=mode;self.stage=0
        self.native=MultiTerrainEnv(cache,mode or "fixed")
        self.probe=ContactProbe(self.native)
        self.episode_rng=np.random.default_rng(train_seed)
        self.observation_space=spaces.Box(-10.,10.,(OBS_DIM,),np.float32)
        self.action_space=spaces.Box(-1.,1.,(ACT_DIM,),np.float32)
        self.prev=np.zeros(12,np.float32)
        self.load=np.zeros(4);self.slip=np.zeros(4)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        e=self.native
        if self.fixed_mode is None:
            modes=[["fixed","perturbed"],["fixed","perturbed","irregular"],list(MODES)][self.stage]
            e.mode=modes[int(self.episode_rng.integers(len(modes)))]
            e.scale=[.65,.85,1.][self.stage]
            # Unique training range disjoint from validation/test/other agents.
            use_seed=int(self.episode_rng.integers(10000000,20000000))
        else:
            e.mode=self.fixed_mode;e.scale=1.;use_seed=seed
        e.randomize=e.mode!="fixed"
        e.reset(seed=use_seed)
        self.prev=np.zeros(12,np.float32);self.load,self.slip,self.nonfoot,_=self.probe.sample()
        self.ep_return=0.;self.ep_slip=0.;self.ep_nonfoot=0.;self.ep_act=0.
        self.ep_vx_error=0.;self.episode_seed=use_seed
        return self.obs(),{}
    def obs(self):
        e=self.native
        o,R,v=e.proprio()
        contact=np.clip(self.load/30.,0.,3.)
        slip=np.clip(self.slip,0.,3.)
        rays=e.heights() if self.ray else np.zeros(6)
        return np.clip(np.r_[o,v[3:]*2.,contact,slip,self.prev,rays],-10.,10.).astype(np.float32)
    def step(self,action):
        e=self.native;m,d=e.model,e.data;x0=float(d.qpos[0])
        a=np.clip(np.asarray(action,dtype=np.float32),-1.,1.)
        # Residual is low-pass filtered to prevent motor target jumps. Loaded stance legs
        # receive smaller correction than unloaded legs, with the same learned actor.
        prev=self.prev.copy();self.prev=.65*self.prev+.35*a
        ramp=min(1.,e.t/25.)
        load_gate=np.repeat(np.where(self.load>5.,.6,1.),3)
        delta=RESIDUAL_LIMITS*self.prev*load_gate*ramp
        if e.t<25:delta[:]=0.
        o,R,v=e.proprio();cmd_x=float(o[6])
        e.last=e.policy.run(None,{e.input_name:o[None]})[0].reshape(-1)
        target=DEFAULT+.25*np.clip(e.last,-100,100)+delta
        for _ in range(DECIMATION):
            torque=25*(target-d.qpos[e.qa])-.5*d.qvel[e.va]
            d.ctrl[e.aids]=np.clip(torque,m.actuator_ctrlrange[e.aids,0],m.actuator_ctrlrange[e.aids,1])
            mujoco.mj_step(m,d)
        e.t+=1;R=d.xmat[e.base].reshape(3,3);upright=float(R[2,2]);v=R.T@d.qvel[:3]
        x,y,z=map(float,d.qpos[:3])
        if x>e.max_x+.015:e.max_x=x;e.stall=0
        else:e.stall+=1
        fallen=e.t>15 and (z<.19 or upright<.55)
        out=abs(y)>.8 or x<-.5 or x>=5.
        reached=3.25<=x<5. and abs(y)<.35 and not fallen and not out
        stuck=e.stall>=200;timeout=e.t>=e.horizon
        status="FALL" if fallen else "OUT_OF_CORRIDOR" if out else "SUCCESS" if reached else "STALL" if stuck else "TIMEOUT" if timeout else "RUNNING"
        self.load,self.slip,self.nonfoot,max_slip=self.probe.sample()
        tracking=abs(cmd_x-float(v[0]))
        # Measured progress, tracking, contact slip and non-foot load. No privileged
        # terrain oracle in either actor; both have the same contact-proxy and reward.
        reward=2*(x-x0)/STEP+.05*upright-.15*tracking-.10*abs(y)-.12*(1-upright)
        reward-=.06*float(np.mean(self.slip))+.12*min(self.nonfoot/40.,2.)
        reward-=.02*float(np.mean(self.prev**2))+.04*float(np.mean((self.prev-prev)**2))
        reward+=-45 if fallen or out else -15 if stuck else 40 if reached else 0
        self.ep_return+=reward;self.ep_slip+=float(np.mean(self.slip));self.ep_nonfoot+=self.nonfoot>5.
        self.ep_act+=float(np.mean(np.abs(delta)));self.ep_vx_error+=tracking
        info={"seed":self.episode_seed,"mode":e.mode,"progress_x_m":x,"max_progress_x_m":max(x,e.max_x),"lateral_m":y,
              "fallen":bool(fallen),"reached":bool(reached),"steps":e.t,"status":status,"return":float(self.ep_return),
              "mean_foot_slip_m_s":self.ep_slip/e.t,"nonfoot_contact_fraction":self.ep_nonfoot/e.t,
              "mean_abs_joint_residual_rad":self.ep_act/e.t,"mean_abs_vx_error_m_s":self.ep_vx_error/e.t}
        return self.obs(),float(reward),bool(fallen or out or reached or stuck),bool(timeout),info

def export_actor(model,path,ray):
    import torch
    layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    arrays={f"{key}{i}":getattr(layer,attr).detach().cpu().numpy() for i,layer in enumerate(layers) for key,attr in [("w","weight"),("b","bias")]}
    arrays["ray"]=np.array(int(ray),np.uint8)
    np.savez_compressed(path,**arrays)

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:
        layers=[(z[f"w{i}"],z[f"b{i}"]) for i in range(3)]
        ray=int(z["ray"])
    if ray not in (0,1) or [(w.shape,b.shape) for w,b in layers]!=[((64,OBS_DIM),(64,)),((64,64),(64,)),((ACT_DIM,64),(ACT_DIM,))]:
        raise ValueError("invalid low-level actor shape")
    if any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in layers):raise ValueError("nonfinite weights")
    def actor(x):
        x=np.asarray(x,dtype=np.float32)
        if x.shape!=(OBS_DIM,) or not np.isfinite(x).all():return np.zeros(ACT_DIM,np.float32)
        for i,(w,b) in enumerate(layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1.,1.)
    return actor,bool(ray)

def evaluate(cache,actor,ray,seeds):
    rows={}
    for mode in MODES:
        env=JointResidualEnv(cache,ray,mode)
        trials=[]
        for seed in seeds[mode]:
            o,_=env.reset(seed=seed)
            while True:
                a=np.zeros(ACT_DIM,np.float32) if actor is None else actor(o)
                o,r,term,trunc,info=env.step(a)
                if term or trunc:break
            trials.append(info)
        rows[mode]=trials
    return rows

def summary(rows):
    return {"all":summarize([r for m in MODES for r in rows[m]]),**{m:summarize(rows[m]) for m in MODES}}
def gate(rows,base):
    a,b=summary(rows),summary(base)
    return a["all"]["success"]>b["all"]["success"] and all(a[m]["fall"]<=b[m]["fall"] and a[m]["out"]<=b[m]["out"] for m in MODES)

def train_one(cache,c,out,ray):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    torch.set_num_threads(1)
    label="ray_contact" if ray else "proprio_contact"
    env=JointResidualEnv(cache,ray,train_seed=c["layout_rng_seed"])
    mon=Monitor(env)
    curve=[]
    class Recorder(BaseCallback):
        def _on_step(self):
            for done,inf in zip(self.locals["dones"],self.locals["infos"]):
                if done:
                    row={k:v for k,v in inf.items() if k not in ("terminal_observation","episode","TimeLimit.truncated")}
                    row.update({"environment_steps":int(self.num_timesteps),"stage":env.stage,"actor":label})
                    curve.append(row)
            return True
    model=PPO("MlpPolicy",mon,n_steps=c["rollout_steps"],batch_size=128,n_epochs=4,learning_rate=2.5e-4,gamma=.995,gae_lambda=.95,
              policy_kwargs={"net_arch":[64,64],"log_std_init":-1.5}, seed=c["ppo_seed"],device="cpu",verbose=0)
    with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
    callback=Recorder()
    for stage in range(3):
        env.stage=stage
        if stage:model._last_obs=None
        model.learn(total_timesteps=c["steps_per_stage"],reset_num_timesteps=stage==0,callback=callback)
        stage_rows=[x for x in curve if x["stage"]==stage]
        print(label,"stage",stage,"steps",model.num_timesteps,"episodes",len(stage_rows),"successes",sum(x["reached"] for x in stage_rows),"falls",sum(x["fallen"] for x in stage_rows),flush=True)
        (out/(label+"_training.json")).write_text(json.dumps(curve,indent=2)+"\n")
        export_actor(model,out/(label+".npz"),ray)
    actor,mask=load_actor(out/(label+".npz"))
    test=JointResidualEnv(cache,ray,"fixed");o,_=test.reset(seed=9000001)
    np.testing.assert_allclose(actor(o),model.predict(o,deterministic=True)[0],atol=1e-5,rtol=1e-4)
    return actor,mask,curve,int(model.num_timesteps)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--config",type=Path,default=CONFIG)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint-dir",type=Path)
    a=p.parse_args();c=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
    assert c["steps_per_stage"]%c["rollout_steps"]==0
    assert not(set(sum(c["validation"].values(),[]))&set(sum(c["test"].values(),[])))
    cache=ensure_assets(a.cache)
    models={};curves={};steps={}
    for label,ray in [("proprio_contact",False),("ray_contact",True)]:
        if a.checkpoint_dir:
            models[label]=load_actor(a.checkpoint_dir/(label+".npz"))
        else:
            actor,mask,curve,n=train_one(cache,c,a.output,ray)
            models[label]=(actor,mask);curves[label]=curve;steps[label]=n
    validation={"baseline":evaluate(cache,None,False,c["validation"])}
    for label,(actor,ray) in models.items():validation[label]=evaluate(cache,actor,ray,c["validation"])
    valid=[label for label in models if gate(validation[label],validation["baseline"])]
    selected=max(valid,key=lambda label:(summary(validation[label])["all"]["success"],-summary(validation[label])["all"]["fall"])) if valid else "baseline"
    print("validation",selected,{k:summary(v) for k,v in validation.items()},flush=True)
    # Selection is frozen before test. All predeclared arms evaluated, not chosen on test.
    test={"baseline":evaluate(cache,None,False,c["test"])}
    for label,(actor,ray) in models.items():test[label]=evaluate(cache,actor,ray,c["test"])
    print("test",{k:summary(v) for k,v in test.items()},flush=True)
    report={"scope":"matched 12-joint residual PPO on frozen actor with contact-proxy signals; ray arm uses six simulated range rays; simulation only",
            "config":c,"steps":steps,"training_curve":curves,"validation":validation,"selected":selected,"test":test}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    if curves:
        with (a.output/"training_curve.csv").open("w") as f:
            fields=["actor","environment_steps","stage","mode","seed","return","reached","fallen","steps","status","mean_foot_slip_m_s","mean_abs_joint_residual_rad","mean_abs_vx_error_m_s"]
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
            for rows in curves.values():w.writerows(rows)
if __name__=="__main__":main()
