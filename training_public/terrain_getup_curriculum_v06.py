# SPDX-License-Identifier: Apache-2.0
"""Native MuJoCo staged recovery PPO inspired by documented Go2 recovery baseline; no external policy."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public import terrain_getup_ppo_v05 as v5
from training_public.terrain_getup_v05 import REST,summary

C=json.loads((ROOT/"configs/terrain_getup_curriculum_v06.json").read_text())
class StageEnv(v5.RecoveryEnv):
    def reset(self,**kw):
        # Parent native reset uses count/60 to stage fall angles; advance
        # that schedule twice as fast, while preserving disjoint reset seeds.
        v5.C["train_base_seed"]=C["train_base_seed"]
        if self.train:
            n=getattr(self,"episode_index",0);self.count=int(n*60/C["curriculum_episodes"])
            self.episode_index=n+1
        return super().reset(**kw)
    def step(self,a):
        ob,r,done,trunc,info=super().step(a)
        up=info["final_upright"];z=info["final_height_m"]
        progress=min(1.,getattr(self,"episode_index",C["curriculum_episodes"])/C["curriculum_episodes"])
        target=(1.-progress)*REST+progress*DEFAULT
        # Original staged reward: orientation-first Gaussian plus an
        # upright-gated curled-to-standing target curriculum, native stance.
        bonus=3*np.exp(-((1.-up)/.23)**2/2)+2*np.exp(-((z-.32)/.09)**2/2)*max(0.,up)
        if up>.80:bonus+=3*np.exp(-np.mean((self.d.qpos[self.qa]-target)**2)/.18)
        return ob,float(r+bonus),done,trunc,info

def compare(cache,seeds,actors):
    rows={k:[] for k in actors}
    for cond in C["conditions"]:
        e=v5.RecoveryEnv(cache,cond,train=False)
        for seed in seeds:
            for name,actor in actors.items():
                o,_=e.reset(seed=seed)
                for t in range(220):
                    if actor is None:a=np.zeros(12,np.float32)
                    else:
                        with torch.no_grad():a=actor(torch.from_numpy(o)[None])[0].numpy()
                    o,_,done,_,info=e.step(a)
                    if done:break
                rows[name].append(info)
    return {k:{"trials":r,"summary":{s:{"success":sum(q["success"] for q in r if match(q)),"total":sum(match(q) for q in r)} for s,match in [
       ("all",lambda q:True),("side_left",lambda q:q["condition"]=="side_left"),("side_right",lambda q:q["condition"]=="side_right"),("flat",lambda q:q["terrain"]=="open"),("strip",lambda q:q["terrain"]=="rubble")]}} for k,r in rows.items()}

def run(out,cache,checkpoint=None):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);torch.set_num_threads(1)
    if checkpoint:actor=v5.load(checkpoint);steps=None
    else:
        def factory(c,r):return lambda:StageEnv(cache,c,r,True)
        v=SubprocVecEnv([factory(c,i) for i,c in enumerate(C["conditions"])],start_method="spawn")
        model=PPO("MlpPolicy",v,n_steps=C["n_steps"],batch_size=C["batch_size"],n_epochs=C["n_epochs"],learning_rate=C["learning_rate"],gamma=.995,gae_lambda=.95,clip_range=.15,ent_coef=.005,device="cpu",seed=C["seed"],policy_kwargs=dict(net_arch=dict(pi=[128,64],vf=[128,64]),activation_fn=nn.Tanh,log_std_init=-1.0),verbose=0)
        with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
        cb=v5.Log();model.learn(total_timesteps=C["training_steps"],callback=cb);v.close();actor=v5.extract(model);steps=int(model.num_timesteps)
        v5.save(actor,out/"terrain_getup_curriculum_v06.npz")
        (out/"training.json").write_text(json.dumps({"steps":steps,"rollouts":cb.rows,"episodes":cb.episodes},indent=2)+"\n")
    actors={"direct_stand":None,"v05_ppo":v5.load(ROOT/"models/terrain_getup_ppo_v05.npz"),"v06_curriculum":actor}
    report={"scope":"own native 48D curriculum PPO, reference FR-Net plain PPO documentation only; no external checkpoint or paper reproduction","config":C,"training_steps":steps}
    for split in ("validation","test"):
        report[split]=compare(cache,C[split],actors)
        print(split,{k:v["summary"] for k,v in report[split].items()},flush=True)
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    from stable_baselines3.common.vec_env import SubprocVecEnv
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--checkpoint",type=Path);a=p.parse_args();run(a.output,a.cache,a.checkpoint)
