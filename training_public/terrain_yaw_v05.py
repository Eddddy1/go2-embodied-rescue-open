# SPDX-License-Identifier: Apache-2.0
"""Simulation-only risk-aware neural joint residual around frozen 235D terrain actor."""
import argparse,json,math,csv
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v03 import MODES
from training_public.rough_reference_guided_v04 import GuidedReference,GuidedBaseline
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_distill_v04 import C as PRIOR
from training_public.terrain_contact_v04 import ContactProbe
CONFIG=Path(__file__).with_name("terrain_yaw_v05.json")
DIM=240
LIMIT=.40
class Env(GuidedReference):
    def __init__(self,cache,path,mode=None,train_seed=55000001):
        super().__init__(cache,mode or "fixed",path,PRIOR["joint_order"])
        self.set_gains(PRIOR["shared_guidance"]);self.fixed_mode=mode;self.rng=np.random.default_rng(train_seed)
        self.observation_space=spaces.Box(-np.inf,np.inf,(DIM,),np.float32)
        self.action_space=spaces.Box(-1.,1.,(12,),np.float32)
        self.res=np.zeros(12,np.float32);self.probe=ContactProbe(self)
    def reset(self,*,seed=None,options=None):
        if self.fixed_mode is None:
            self.mode=MODES[int(self.rng.integers(3))];self.randomize=self.mode!="fixed";seed=int(self.rng.integers(50000000,51000000))
        self.ep_seed=seed;self.res[:]=0
        super().reset(seed=seed,options=options)
        self.ep_y=0.;self.ep_yaw=0.;self.ep_err=0.;self.ep_return=0.
        return self.state(),{}
    def state(self):
        o=self.reference_observation();d=self.data;R=d.xmat[self.base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0])
        return np.r_[o,d.qpos[1],math.sin(yaw),math.cos(yaw),d.qvel[1],self.cross_integral].astype(np.float32)
    def reference_action(self,o):
        raw=super().reference_action(o)
        return raw+LIMIT*self.res*min(1.,self.t/25)
    def step(self,a):
        old=self.res.copy();self.res=.65*self.res+.35*np.clip(np.asarray(a,np.float32),-1,1)
        x0=float(self.data.qpos[0]);_,_,term,trunc,info=super().step(a)
        d=self.data;R=d.xmat[self.base].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0]);y=float(d.qpos[1])
        local=R.T@d.qvel[:3];cmd=self.proprio()[0][6:9];_,slip,snag,_=self.probe.sample()
        # Strong lateral risk shaping well before strict boundary; retain forward motion.
        progress=(float(d.qpos[0])-x0)/.02
        yaw_err=abs(math.atan2(math.sin(yaw),math.cos(yaw)))
        lateral_risk=max(0.,abs(y)-.28)/.52
        reward=1.5*progress+.15*R[2,2]-.7*abs(y)-2.5*lateral_risk**2-.25*yaw_err-.25*abs(local[1]-cmd[1])-.15*abs(d.qvel[5]-cmd[2])
        reward-=.12*min(snag/40.,3)+.06*float(np.mean(slip))+.02*float(np.mean(self.res**2))+.03*float(np.mean((self.res-old)**2))
        reward+=30 if info["reached"] else -50 if info["status"] in ("FALL","OUT_OF_CORRIDOR") else -12 if info["status"]=="STALL" else 0
        self.ep_y+=abs(y);self.ep_yaw+=yaw_err;self.ep_err+=abs(local[1]-cmd[1]);self.ep_return+=reward
        info.update(seed=self.ep_seed,terrain=self.mode,mean_abs_y=self.ep_y/self.t,mean_abs_yaw=self.ep_yaw/self.t,mean_lateral_tracking_error=self.ep_err/self.t,return_=self.ep_return)
        return self.state(),float(reward),term,trunc,info

def export(model,path):
    import torch
    layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    np.savez_compressed(path,**{f"{k}{i}":getattr(l,a).detach().cpu().numpy() for i,l in enumerate(layers) for k,a in [("w","weight"),("b","bias")]})
def load(path):
    with np.load(path,allow_pickle=False) as z:layers=[(z[f"w{i}"],z[f"b{i}"]) for i in range(3)]
    if [(w.shape,b.shape) for w,b in layers]!=[((64,DIM),(64,)),((64,64),(64,)),((12,64),(12,))] or any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in layers):raise ValueError("invalid actor")
    def f(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(DIM,) or not np.isfinite(x).all():return np.zeros(12,np.float32)
        for i,(w,b) in enumerate(layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1,1)
    return f
def evaluate(cache,path,seeds,arm,actor=None):
    rows=[]
    for m in MODES:
        env=GuidedBaseline(cache,m) if arm=="frozen" else Env(cache,path,m)
        if arm=="frozen":env.set_gains(PRIOR["shared_guidance"])
        for seed in seeds[m]:
            o,_=env.reset(seed=seed);ys=[];ya=[]
            while True:
                R=env.data.xmat[env.base].reshape(3,3);ys.append(abs(float(env.data.qpos[1])));ya.append(abs(math.atan2(R[1,0],R[0,0])))
                a=np.zeros(15 if arm=="frozen" else 12,np.float32) if actor is None else actor(o)
                o,r,t,u,info=env.step(a)
                if t or u:break
            rows.append({**info,"seed":seed,"terrain":m,"mean_abs_y":float(np.mean(ys)),"mean_abs_yaw":float(np.mean(ya))})
    return rows
def metrics(rows):
    return {m:{s:sum(r["status"]==s for r in rows if m=="all" or r["terrain"]==m) for s in ("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL","TIMEOUT")} for m in ("all",)+MODES}
def gate(candidate,others):
    a=metrics(candidate)
    return all(a["all"]["SUCCESS"]>metrics(b)["all"]["SUCCESS"] and all(a[m][s]<=metrics(b)[m][s] for m in MODES for s in ("FALL","OUT_OF_CORRIDOR")) for b in others)
def run(cache,path,out,c,checkpoint=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);curve=[];episodes=[]
    if checkpoint:actor=load(checkpoint);steps=None
    else:
        class Log(BaseCallback):
            def _on_step(self):
                for d,i in zip(self.locals["dones"],self.locals["infos"]):
                    if d:episodes.append({k:v for k,v in i.items() if k not in ("terminal_observation","TimeLimit.truncated")})
                return True
            def _on_rollout_end(self):
                x={"steps":self.num_timesteps,"mean_reward":float(np.mean(self.model.rollout_buffer.rewards)),"episodes":len(episodes),"successes":sum(i["reached"] for i in episodes),"falls":sum(i["fallen"] for i in episodes)}
                curve.append(x);print(x,flush=True)
        env=Env(cache,path)
        model=PPO("MlpPolicy",env,n_steps=512,batch_size=128,n_epochs=4,learning_rate=.00025,gamma=.995,gae_lambda=.95,policy_kwargs={"net_arch":[64,64],"log_std_init":-1.5},seed=c["ppo_seed"],device="cpu",verbose=0)
        with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
        model.learn(total_timesteps=c["steps"],callback=Log());steps=int(model.num_timesteps)
        export(model,out/"terrain_yaw_v05.npz");actor=load(out/"terrain_yaw_v05.npz")
        o,_=env.reset();np.testing.assert_allclose(actor(o),model.predict(o,deterministic=True)[0],atol=1e-5,rtol=1e-4)
        (out/"training.json").write_text(json.dumps({"steps":steps,"curve":curve,"episodes":episodes},indent=2))
    report={"scope":"simulation-only learned bounded joint residual around attributed frozen rough reference; risk-aware lateral/yaw tracking","config":c,"steps":steps,"curve":curve,"episodes":episodes}
    for split in ("validation","test"):
        rows={}
        for arm in ("frozen","reference","residual"):
            rows[arm]=evaluate(cache,path,c[split],arm,actor if arm=="residual" else None);print(split,arm,metrics(rows[arm]),flush=True)
        report[split]=rows
        passed=gate(rows["residual"],[rows["frozen"],rows["reference"]])
        report[split+"_gate_passed"]=bool(passed)
        if split=="validation":report["selected"]="residual" if passed else "frozen"
        elif not passed:report["selected"]="frozen"
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();c=json.loads(CONFIG.read_text());run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,c,a.checkpoint)
