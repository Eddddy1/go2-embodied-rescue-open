# SPDX-License-Identifier: Apache-2.0
"""Matched combined guidance/residual ablation and contact-risk PPO, simulation only."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v03 import MODES
from training_public.rough_reference_v04 import fetch_reference
from training_public.rough_reference_guided_v04 import GuidedBaseline
from training_public.terrain_yaw_v05 import Env,load as load_v05,metrics,gate,PRIOR,DIM,export
CONFIG=Path(__file__).with_name("terrain_combined_v06.json")
NEW_DIM=252
ARMS=("frozen","reference","decoupled","v05_residual","combined_v05","contact_risk_v06")

class Combined(Env):
    def __init__(self,cache,path,mode=None,decoupled=True):
        super().__init__(cache,path,mode,train_seed=60000001)
        self.decoupled=decoupled
        with np.load(ROOT/"models/terrain_guidance_v05.npz",allow_pickle=False) as z:self.params=z["params"].copy()
        if self.params.shape!=(7,) or not np.isfinite(self.params).all():raise ValueError("invalid guidance")
    def reset(self,*,seed=None,options=None):
        if self.fixed_mode is None:
            self.mode=MODES[int(self.rng.integers(3))];self.randomize=self.mode!="fixed";seed=int(self.rng.integers(60000000,61000000))
            # Parent selection disabled only for this reset; restore training mode.
            self.fixed_mode=self.mode
            try:return super().reset(seed=seed,options=options)
            finally:self.fixed_mode=None
        return super().reset(seed=seed,options=options)
    def proprio(self):
        o,R,vel=super().proprio()
        if not getattr(self,"decoupled",False) or not hasattr(self,"params"):return o,R,vel
        d=self.data;y=float(d.qpos[1]);yaw=math.atan2(R[1,0],R[0,0]);c,s=math.cos(yaw),math.sin(yaw)
        k,damp,ki,ky,lim,slow,couple=self.params
        lateral=float(np.clip(-k*y-damp*d.qvel[1]-ki*self.cross_integral,-lim,lim))
        speed=self.speed*(1-slow*np.clip(abs(y)/.65,0,1))
        heading=couple*math.atan2(lateral,max(.1,speed))
        err=math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
        cmd=np.array([c*speed+s*lateral,-s*speed+c*lateral,np.clip(ky*err,-.8,.8)])
        o[6:9]=np.clip(cmd,[0.,-.4,-.8],[.95,.4,.8])*min(1.,self.t/25.)
        return o,R,vel

class ContactRisk(Combined):
    def __init__(self,cache,path,mode=None):
        super().__init__(cache,path,mode,True)
        self.observation_space=spaces.Box(-np.inf,np.inf,(NEW_DIM,),np.float32)
    def state(self):
        o=super().state();loads,slip,_,_=self.probe.sample()
        return np.r_[o,np.clip(loads/30.,0,3),np.clip(slip,0,3),np.clip(self.probe.leg_nonfoot/30.,0,3)].astype(np.float32)
    def step(self,a):
        o,reward,t,u,info=super().step(a)
        R=self.data.xmat[self.base].reshape(3,3);upright=float(R[2,2]);angular=self.data.qvel[3:6]
        _,slip,snag,maxslip=self.probe.sample()
        # Graded warning before the hard fall threshold; no abrupt brake or gait override.
        warn=max(0.,.96-upright)/.41
        penalty=2.5*warn**2+.12*float(np.linalg.norm(angular[:2]))+.22*min(snag/40.,3.)+.14*min(maxslip,3.)
        if info["fallen"]:penalty+=40.
        if info["status"]=="OUT_OF_CORRIDOR":penalty+=20.
        reward-=penalty;self.ep_return-=penalty;info["return_"]=self.ep_return
        info["upright"]=upright;info["nonfoot_force_n"]=snag
        return o,float(reward),t,u,info

def load_new(path):
    with np.load(path,allow_pickle=False) as z:layers=[(z[f"w{i}"],z[f"b{i}"]) for i in range(3)]
    if [(w.shape,b.shape) for w,b in layers]!=[((64,NEW_DIM),(64,)),((64,64),(64,)),((12,64),(12,))] or any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in layers):raise ValueError("invalid checkpoint")
    def f(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(NEW_DIM,) or not np.isfinite(x).all():return np.zeros(12,np.float32)
        for i,(w,b) in enumerate(layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1,1)
    return f

def evaluate(cache,path,seeds,arm,new=None):
    rows=[];old=load_v05(ROOT/"models/terrain_yaw_v05.npz")
    for m in MODES:
        if arm=="frozen":env=GuidedBaseline(cache,m);env.set_gains(PRIOR["shared_guidance"])
        elif arm=="contact_risk_v06":env=ContactRisk(cache,path,m)
        else:env=Combined(cache,path,m,arm in ("decoupled","combined_v05"))
        policy=old if arm in ("v05_residual","combined_v05") else new if arm=="contact_risk_v06" else None
        for seed in seeds[m]:
            o,_=env.reset(seed=seed);ys=[];yaws=[];min_upright=1.
            while True:
                R=env.data.xmat[env.base].reshape(3,3);ys.append(abs(float(env.data.qpos[1])));yaws.append(abs(math.atan2(R[1,0],R[0,0])));min_upright=min(min_upright,float(R[2,2]))
                a=policy(o) if policy is not None else np.zeros(15 if arm=="frozen" else 12,np.float32)
                o,r,t,u,info=env.step(a)
                if t or u:break
            rows.append({**info,"seed":seed,"terrain":m,"mean_abs_y":float(np.mean(ys)),"mean_abs_yaw":float(np.mean(yaws)),"min_upright":min_upright})
    return rows

def train(cache,path,out,c):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1);env=ContactRisk(cache,path);curve=[];episodes=[]
    class Log(BaseCallback):
        def _on_step(self):
            for d,i in zip(self.locals["dones"],self.locals["infos"]):
                if d:episodes.append({k:v for k,v in i.items() if k not in ("terminal_observation","TimeLimit.truncated")})
            return True
        def _on_rollout_end(self):
            x={"steps":self.num_timesteps,"mean_reward":float(np.mean(self.model.rollout_buffer.rewards)),"episodes":len(episodes),"successes":sum(i["reached"] for i in episodes),"falls":sum(i["fallen"] for i in episodes),"exits":sum(i["status"]=="OUT_OF_CORRIDOR" for i in episodes)}
            curve.append(x);print(x,flush=True)
    model=PPO("MlpPolicy",env,n_steps=512,batch_size=128,n_epochs=4,learning_rate=.00015,gamma=.995,gae_lambda=.95,policy_kwargs={"net_arch":[64,64],"log_std_init":-1.8},seed=c["ppo_seed"],device="cpu",verbose=0)
    layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    with np.load(ROOT/"models/terrain_yaw_v05.npz",allow_pickle=False) as z,torch.no_grad():
        for i,l in enumerate(layers):
            l.weight.zero_()
            if i==0:l.weight[:,:DIM].copy_(torch.from_numpy(z[f"w{i}"]))
            else:l.weight.copy_(torch.from_numpy(z[f"w{i}"]))
            l.bias.copy_(torch.from_numpy(z[f"b{i}"]))
    o,_=env.reset()
    np.testing.assert_allclose(model.predict(o,deterministic=True)[0],load_v05(ROOT/"models/terrain_yaw_v05.npz")(o[:DIM]),atol=1e-5,rtol=1e-4)
    model.learn(total_timesteps=c["steps"],callback=Log());steps=int(model.num_timesteps)
    export(model,out/"terrain_combined_v06.npz");actor=load_new(out/"terrain_combined_v06.npz")
    o,_=env.reset();np.testing.assert_allclose(actor(o),model.predict(o,deterministic=True)[0],atol=1e-5,rtol=1e-4)
    (out/"training.json").write_text(json.dumps({"steps":steps,"curve":curve,"episodes":episodes},indent=2))
    return actor,steps,curve,episodes

def run(cache,path,out,c,checkpoint=None):
    out.mkdir(parents=True,exist_ok=False)
    if checkpoint:new=load_new(checkpoint);steps=None;curve=[];episodes=[]
    else:new,steps,curve,episodes=train(cache,path,out,c)
    report={"scope":"native simulation six-arm matched ablation, contact-risk fine-tuning of v05 residual with decoupled guidance","config":c,"steps":steps,"curve":curve,"episodes":episodes,"selected":"frozen"}
    for split in ("validation","test"):
        rows={};report[split]=rows
        for arm in ARMS:
            rows[arm]=evaluate(cache,path,c[split],arm,new)
            print(split,arm,metrics(rows[arm]),flush=True);(out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        ok=gate(rows["contact_risk_v06"],[rows["frozen"],rows["reference"]])
        report[split+"_gate_passed"]=bool(ok)
        if split=="test" and ok and report["validation_gate_passed"]:report["selected"]="contact_risk_v06"
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,json.loads(CONFIG.read_text()),a.checkpoint)
