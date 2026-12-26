# SPDX-License-Identifier: Apache-2.0
"""Bounded residual PPO for native dynamic fall recovery, simulation only."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import mujoco
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import make_model,DEFAULT,STEP
from training_public import terrain_dynamic_fall_v07 as d7
from training_public.terrain_getup_frnet_transfer_v06 import CURLED
from training_public.terrain_getup_student_v06 import load as load_student
C=json.loads((ROOT/"configs/terrain_dynamic_residual_v08.json").read_text())
DIM=65
OLD_BANK=ROOT/"evidence/dynamic_fall_v07_data"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prior_action(prior,o):
    with torch.no_grad():return np.clip(prior(torch.from_numpy(o)[None])[0].numpy(),-10,10).astype(np.float32)
def feature(rig,prev,origin,t,prior):
    o=rig.observe(prev);d=rig.d;R=d.xmat[rig.base].reshape(3,3)
    disp=R.T@np.r_[d.qpos[:2]-origin,0.]
    vel=np.zeros(6);mujoco.mj_objectVelocity(rig.m,d,mujoco.mjtObj.mjOBJ_BODY,rig.base,vel,1)
    height=d.qpos[2]-rig.floor_height()
    pa=prior_action(prior,o)
    return np.r_[o,disp,vel[3:],height,t/220.,pa].astype(np.float32),pa
def residual_command(prior,residual,rig,prev,origin,t):
    x,pa=feature(rig,prev,origin,t,prior)
    return np.clip(pa+C["residual_raw_scale"]*np.clip(residual(x),-1,1),-10,10).astype(np.float32)

def bank(path,group):
    p=path/group;man=json.loads((p/"manifest.json").read_text());rows=[]
    with np.load(p/"states.npz",allow_pickle=False) as z:
        for i,r in enumerate(man["rows"]):
            if r["status"]=="DYNAMIC_FALL":
                state=z[f"state_{i}"];assert d7.digest(state)==r["state_sha256"];rows.append((r,state.copy()))
    return rows
def metadata(p):
    m=json.loads((p/"manifest.json").read_text())
    return {"group":m["split"],"archive_sha256":sha(p/"states.npz"),"manifest_sha256":sha(p/"manifest.json"),"attempted":len(m["rows"]),"eligible":sum(r["status"]=="DYNAMIC_FALL" for r in m["rows"])}

class Env(gym.Env):
    def __init__(self,cache,newdata,rank):
        super().__init__();self.models={t:make_model(t,cache) for t in ("open","rubble")}
        self.prior=load_student(ROOT/"models/terrain_getup_student_v06.npz");self.rank=rank;self.rng=np.random.default_rng(C["seed"]+rank)
        allrows=bank(OLD_BANK,"train")+bank(OLD_BANK,"dagger")+bank(newdata,"v08_train")
        self.rows=[q for q in allrows if q[0]["direction"]==(-1 if rank==0 else 1)]
        self.action_space=spaces.Box(-1,1,(12,),dtype=np.float32);self.observation_space=spaces.Box(-np.inf,np.inf,(DIM,),dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.row,state=self.rows[int(self.rng.integers(len(self.rows)))]
        self.rig=d7.Rig(self.models[self.row["terrain"]]);self.rig.restore(state)
        self.origin=self.rig.d.qpos[:2].copy();self.prev=np.zeros(12,np.float32);self.t=self.stable=self.best=0
        self.last_shift=0.;self.prev_res=np.zeros(12,np.float32);self.last_reward=0.
        x,self.pa=feature(self.rig,self.prev,self.origin,self.t,self.prior)
        return x,{}
    def step(self,a):
        a=np.clip(np.asarray(a,np.float32),-1,1);self.prev=np.clip(self.pa+C["residual_raw_scale"]*a,-10,10).astype(np.float32)
        self.rig.advance(np.clip(CURLED+.25*self.prev,self.rig.lo,self.rig.hi),30.,.8)
        q=self.rig.stance(self.origin);self.t+=1;self.stable=self.stable+1 if q["stable"] else 0;self.best=max(self.best,self.stable)
        shift=q["displacement_m"];up=q["upright"];h=q["height_m"]
        reward=2.2*up+1.2*np.exp(-((h-.31)/.10)**2)*max(0,up)+.30*q["feet"]+2.*float(q["stable"])
        reward-=4.5*shift**2+12.*max(0.,shift-.52)**2+.13*q["speed_mps"]+.075*q["angular_rad_s"]+.035*float(np.mean(a*a))+.025*float(np.mean((a-self.prev_res)**2))
        reward+=3.*(self.last_shift-shift)
        self.last_shift=shift;self.prev_res=a.copy()
        done=bool(self.t>=220 or shift>1.5 or not np.isfinite(self.rig.d.qpos).all())
        success=bool(done and self.t==220 and self.stable*STEP>=1. and shift<.65)
        if done:reward+=35. if success else -18.-10.*max(0.,shift-.65)
        self.last_reward+=reward
        info={**q,"seed":self.row["seed"],"direction":self.row["direction"],"terrain":self.row["terrain"],"steps":self.t,"final_stable_s":self.stable*STEP,"max_stable_s":self.best*STEP,"success":success}
        x,self.pa=feature(self.rig,self.prev,self.origin,self.t,self.prior)
        return x,float(reward),done,False,info

class Actor(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(DIM,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,12))
    def forward(self,x):return self.net(x)
def export(model,p):
    a=Actor();layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,nn.Linear)]+[model.policy.action_net]
    for l,s in zip([l for l in a.net if isinstance(l,nn.Linear)],layers):l.load_state_dict(s.state_dict())
    np.savez_compressed(p,**{k:v.detach().numpy() for k,v in a.state_dict().items()})
def load_residual(p):
    m=Actor();sd=m.state_dict()
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!=set(sd):raise ValueError("invalid keys")
        for k,v in sd.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all():raise ValueError(k)
            sd[k]=torch.from_numpy(a.copy())
        m.load_state_dict(sd)
    m.eval()
    def run(x):
        with torch.no_grad():return np.clip(m(torch.from_numpy(np.asarray(x,np.float32))[None])[0].numpy(),-1,1)
    return run

def recover(m,state,prior,actor=None,residual=None):
    s=d7.Rig(m);s.restore(state);origin=s.d.qpos[:2].copy();prev=np.zeros(12,np.float32);stable=best=0;trace=[];maxshift=0.
    for t in range(220):
        if residual is not None:prev=residual_command(prior,residual,s,prev,origin,t)
        else:
            o=s.observe(prev)
            if actor is None:prev=np.clip((DEFAULT-CURLED)/.25,-10,10).astype(np.float32)
            else:prev=prior_action(actor,o)
        s.advance(np.clip(CURLED+.25*prev,s.lo,s.hi),30.,.8)
        q=s.stance(origin);stable=stable+1 if q["stable"] else 0;best=max(best,stable);maxshift=max(maxshift,q["displacement_m"])
        trace.append([q["upright"],q["height_m"],q["displacement_m"],q["feet"],q["stable"]])
        if q["displacement_m"]>1.5 or not np.isfinite(s.d.qpos).all():break
    return {**q,"steps":t+1,"final_stable_s":stable*STEP,"max_stable_s":best*STEP,"max_displacement_m":maxshift,"success":bool(t+1==220 and stable*STEP>=1. and q["displacement_m"]<.65),"trace_sha256":d7.digest(np.asarray(trace))}

def evaluate(cache,data,group,prior,actor=None,residual=None):
    p=data/group;manifest=json.loads((p/"manifest.json").read_text());models={t:make_model(t,cache) for t in ("open","rubble")};rows=[]
    with np.load(p/"states.npz",allow_pickle=False) as z:
        for i,row in enumerate(manifest["rows"]):
            if row["status"]!="DYNAMIC_FALL":rows.append({**row,"eligible":False,"success":False});continue
            state=z[f"state_{i}"];assert d7.digest(state)==row["state_sha256"]
            rows.append({**row,"eligible":True,**recover(models[row["terrain"]],state,prior,actor,residual)})
    filters={"all":lambda r:True,"left":lambda r:r["direction"]==-1,"right":lambda r:r["direction"]==1,"flat":lambda r:r["terrain"]=="open","strip":lambda r:r["terrain"]=="rubble"}
    summary={}
    for k,f in filters.items():
        a=[r for r in rows if f(r)];b=[r for r in a if r["eligible"]]
        summary[k]={"attempted":len(a),"eligible":len(b),"success":sum(r["success"] for r in b),"upright":sum(r["upright"]>.94 for r in b),"mean_displacement_m":float(np.mean([r["displacement_m"] for r in b]))}
    return {"summary":summary,"trials":rows}

def gate(candidate,prior):
    a,b=candidate["summary"],prior["summary"]
    return a["all"]["success"]>b["all"]["success"] and all(a[k]["success"]>=b[k]["success"] for k in ("left","right","flat","strip"))

class Log(BaseCallback):
    def __init__(self,out):
        super().__init__();self.out=out;self.rows=[];self.episodes=[]
    def _on_step(self):
        for done,info in zip(self.locals["dones"],self.locals["infos"]):
            if done:self.episodes.append({k:v for k,v in info.items() if k not in ("terminal_observation","TimeLimit.truncated")})
        return True
    def _on_rollout_end(self):
        r={"step":self.num_timesteps,"completed":len(self.episodes),"success":sum(x["success"] for x in self.episodes),"left_success":sum(x["success"] and x["direction"]==-1 for x in self.episodes),"right_success":sum(x["success"] and x["direction"]==1 for x in self.episodes),"mean_reward":float(np.mean(self.model.rollout_buffer.rewards))}
        self.rows.append(r);print(r,flush=True)
        if self.num_timesteps in C["checkpoints"]:export(self.model,self.out/f"residual_{self.num_timesteps}.npz")
def train(cache,data,out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    def factory(rank):return lambda:Env(cache,data,rank)
    vec=SubprocVecEnv([factory(r) for r in range(C["workers"])],start_method="spawn")
    model=PPO("MlpPolicy",vec,n_steps=C["n_steps"],batch_size=C["batch"],n_epochs=C["epochs"],learning_rate=C["lr"],gamma=.995,gae_lambda=.95,clip_range=.15,ent_coef=.002,device="cpu",seed=C["seed"],policy_kwargs=dict(net_arch=dict(pi=[128,64],vf=[128,64]),activation_fn=nn.Tanh,log_std_init=-1.1),verbose=0)
    with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
    cb=Log(out);model.learn(total_timesteps=C["steps"],callback=cb);vec.close()
    # Callback saves rollout-boundary actors before update; replace final
    # checkpoint with actual post-update actor at equivalent step count.
    export(model,out/f"residual_{model.num_timesteps}.npz")
    prior=load_student(ROOT/"models/terrain_getup_student_v06.npz");v=evaluate(cache,data,"v08_validation",prior,prior)
    vals={"v06":v};best=None
    for step in C["checkpoints"]:
        k=str(step);p=out/f"residual_{step}.npz";vals[k]=evaluate(cache,data,"v08_validation",prior,residual=load_residual(p))
        print("validation",step,vals[k]["summary"],"gate",gate(vals[k],v),flush=True)
    passkeys=[k for k in vals if k!="v06" and gate(vals[k],v)]
    pool=passkeys if passkeys else [k for k in vals if k!="v06"]
    best=max(pool,key=lambda k:(vals[k]["summary"]["all"]["success"],min(vals[k]["summary"][s]["success"] for s in ("left","right")),-vals[k]["summary"]["all"]["mean_displacement_m"]))
    (out/"candidate.npz").write_bytes((out/f"residual_{best}.npz").read_bytes())
    report={"scope":"native on-policy residual PPO, frozen v06 actor prior, only v07 train/DAgger and fresh train states","config":C,"steps":int(model.num_timesteps),
      "training_banks":[metadata(OLD_BANK/"train"),metadata(OLD_BANK/"dagger"),metadata(data/"v08_train")],"validation_bank":metadata(data/"v08_validation"),
      "curve":cb.rows,"episodes":cb.episodes,"validation":vals,"candidate_step":best,"validation_gate_passed":bool(passkeys),"candidate_sha256":sha(out/"candidate.npz")}
    (out/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    print("candidate",best,"gate",bool(passkeys),flush=True)
def test(cache,data,out):
    torch.set_num_threads(1);p=load_student(ROOT/"models/terrain_getup_student_v06.npz");r=load_residual(out/"candidate.npz");tr=json.loads((out/"training.json").read_text())
    actors={"direct":None,"v06":p,"v07_BC":load_student(ROOT/"models/terrain_dynamic_bc_v07.npz"),"v07_DAgger":load_student(ROOT/"models/terrain_dynamic_dagger_v07.npz")}
    res={"scope":"same fresh dynamic state, strict native recovery; no deployment assertion","config":C,"candidate_step":tr["candidate_step"],"validation_gate_passed":tr["validation_gate_passed"],"test_bank":metadata(data/"v08_test"),"test":{}}
    for k,a in actors.items():
        res["test"][k]=evaluate(cache,data,"v08_test",p,a);print("test",k,res["test"][k]["summary"],flush=True)
    res["test"]["candidate"]=evaluate(cache,data,"v08_test",p,residual=r);print("test candidate",res["test"]["candidate"]["summary"],flush=True)
    res["test_gate_passed"]=gate(res["test"]["candidate"],res["test"]["v06"])
    res["selected"]="residual" if res["validation_gate_passed"] and res["test_gate_passed"] else "v06"
    (out/"report.json").write_text(json.dumps(res,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["generate_fit","train","generate_test","test"]);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args();cache=ensure_assets(a.cache)
    for k in ("train","validation","test"):d7.C["v08_"+k]=C[k]
    if a.mode=="generate_fit":d7.generate(cache,a.data,("v08_train","v08_validation"))
    elif a.mode=="train":train(cache,a.data,a.output)
    elif a.mode=="generate_test":d7.generate(cache,a.data,("v08_test",))
    else:test(cache,a.data,a.output)
if __name__=="__main__":main()
