# SPDX-License-Identifier: Apache-2.0
"""Strict-course, corrected-frame terrain residual search; simulator-only."""
import argparse
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.terrain_residual import TerrainEnv

class CorrectedTerrainEnv(TerrainEnv):
    def __init__(self,cache,randomize=False):
        super().__init__(cache,randomize=randomize)
        self.action_space=spaces.Box(-1.,1.,(15,),np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(56,),np.float32)
    def proprio(self):
        d=self.data;R=d.xmat[self.base].reshape(3,3)
        yaw=math.atan2(R[1,0],R[0,0])
        # Free joint rotational qvel is local; translate world linear qvel into the body frame.
        vel=np.r_[d.qvel[3:6],R.T@d.qvel[:3]]
        cmd=np.array([self.speed,-np.clip(.6*d.qpos[1],-.2,.2),np.clip(-1.5*yaw,-.8,.8)])*min(1.,self.t/25)
        obs=np.r_[vel[:3]*.2,R.T@np.array([0.,0.,-1.]),cmd,d.qpos[self.qa]-DEFAULT,d.qvel[self.va]*.05,self.last].astype(np.float32)
        return obs,R,vel
    def obs(self):
        return np.r_[super().obs(),min(1.,self.stall/100.),min(1.,self.t/25)].astype(np.float32)
    def step(self,action):
        d,m=self.data,self.model
        x0=float(d.qpos[0]);action=np.clip(np.asarray(action),-1.,1.)
        o,R,vel=self.proprio()
        ramp=min(1.,self.t/25)
        o[6:9]=np.clip(o[6:9]+action[12:15]*np.array([.25,.15,.3])*ramp,[0.,-.35,-1.1],[.95,.35,1.1])
        self.last=self.policy.run(None,{self.input_name:o[None]})[0].reshape(-1)
        target=DEFAULT+.25*np.clip(self.last,-100,100)+action[:12]*.15*ramp
        for _ in range(DECIMATION):
            torque=25*(target-d.qpos[self.qa])-.5*d.qvel[self.va]
            d.ctrl[self.aids]=np.clip(torque,m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d)
        self.t+=1;upright=float(d.xmat[self.base].reshape(3,3)[2,2])
        x,y,z=map(float,d.qpos[:3])
        if x>self.max_x+.015:self.max_x=x;self.stall=0
        else:self.stall+=1
        fallen=self.t>15 and (z<.19 or upright<.55)
        out=abs(y)>.8 or x<-.5 or x>=5.
        reached=3.25<=x<5. and abs(y)<.35 and not fallen and not out
        stuck=self.stall>=200
        status="FALL" if fallen else "OUT_OF_CORRIDOR" if out else "SUCCESS" if reached else "STALL" if stuck else "TIMEOUT" if self.t>=self.horizon else "RUNNING"
        reward=2*(x-x0)/STEP+.06*upright-.08*abs(y)-.02*float(np.mean(action**2))-.05*abs(1-upright)
        reward+=-30 if fallen or out else -12 if stuck else 30 if reached else 0
        info={"progress_x_m":x,"max_progress_x_m":max(x,self.max_x),"lateral_m":y,"fallen":bool(fallen),"reached":bool(reached),"steps":self.t,"status":status}
        return self.obs(),float(reward),bool(fallen or out or reached or stuck),bool(self.t>=self.horizon),info

def actor_from_params(params):
    p=np.asarray(params,dtype=np.float32)
    if p.shape!=(12,) or not np.isfinite(p).all() or max(abs(p))>1.000001:
        raise ValueError("invalid residual parameters")
    def actor(o):
        h=o[45:51];ahead=max(h[2:]);near=max(h[1:3]);behind=h[0]
        rise=max(ahead-near,0.);drop=max(behind-ahead,0.)
        stall=o[54];velocity=o[51]/2.
        # Four bilateral thigh/calf adjustments: terrain-gated (zero on flat).
        fth=p[0]*max(ahead,rise);fca=p[1]*max(ahead,rise)
        rth=p[2]*max(near,drop);rca=p[3]*max(near,drop)
        # Bounded speed regulation, explicit stall feedback and cross-track correction.
        vx=p[4]+p[5]*ahead+p[6]*rise+p[7]*stall+p[8]*np.clip(.35-velocity,-.5,.5)
        vy=p[9]*np.clip(-o[52]*2.,-1.,1.)
        # Existing yaw command is negative heading error. Modulate and feed cross track.
        wz=p[10]*np.clip(o[8],-1.,1.)+p[11]*np.clip(-o[52]*2.,-1.,1.)
        return np.clip([0,fth,fca,0,fth,fca,0,rth,rca,0,rth,rca,vx,vy,wz],-1.,1.).astype(np.float32)
    return actor

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:
        return actor_from_params(z["params"])

def evaluate(env,actor,seeds):
    rows=[]
    for seed in seeds:
        o,_=env.reset(seed=seed);ret=0.
        while True:
            a=np.zeros(15,np.float32) if actor is None else actor(o)
            o,r,term,trunc,info=env.step(a);ret+=r
            if term or trunc:break
        rows.append({"seed":seed,"return":float(ret),**info})
    return rows

def score(rows):
    # Reward completion strongly; cap longitudinal progress at goal to avoid overshoot reward.
    return float(np.mean([4*r["reached"]+min(r["max_progress_x_m"],3.25)-1.3*(r["status"] in ("FALL","OUT_OF_CORRIDOR"))-.4*abs(r["lateral_m"]) for r in rows]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--generations",type=int,default=6)
    p.add_argument("--population",type=int,default=10)
    p.add_argument("--seed",type=int,default=81)
    p.add_argument("--eval-seeds",nargs="+",type=int,default=[1407,1508,1609,1710,1811,1912])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(a.cache)
    train_seeds=[61,62,63,64]
    if set(train_seeds)&set(a.eval_seeds):p.error("disjoint seeds required")
    train_fixed=CorrectedTerrainEnv(cache,False)
    train_pert=CorrectedTerrainEnv(cache,True)
    history=[]
    if a.checkpoint:
        actor=load_actor(a.checkpoint)
    else:
        rng=np.random.default_rng(a.seed);mu=np.zeros(12);sigma=np.ones(12)*.45
        best=np.zeros(12);best_score=-np.inf
        for g in range(a.generations):
            candidates=[np.zeros(12),best]+[np.clip(mu+rng.normal(size=12)*sigma,-1.,1.) for _ in range(a.population-2)]
            scored=[]
            for candidate in candidates:
                actor=actor_from_params(candidate)
                rows=evaluate(train_fixed,actor,train_seeds[:3])+evaluate(train_pert,actor,train_seeds[3:])
                scored.append((score(rows),candidate,rows))
            scored.sort(key=lambda x:x[0],reverse=True)
            elite=np.array([x[1] for x in scored[:max(2,a.population//3)]])
            mu=elite.mean(axis=0);sigma=np.maximum(elite.std(axis=0),.10)
            best=scored[0][1].copy()
            history.append({"generation":g,"best_score":scored[0][0],"train_trials":a.population*len(train_seeds),"best_train_trials":scored[0][2]})
            print(history[-1],flush=True)
        np.savez_compressed(a.output/"terrain_corrected.npz",params=best.astype(np.float32))
        actor=load_actor(a.output/"terrain_corrected.npz")
    results={}
    for label,randomize in [("fixed_rubble",False),("perturbed_rubble",True)]:
        env=CorrectedTerrainEnv(cache,randomize)
        results[label]={"baseline":evaluate(env,None,a.eval_seeds),"trained":evaluate(env,actor,a.eval_seeds)}
        print(label,results[label],flush=True)
    report={"scope":"native simulator, strict x<5, corrected frame, frozen third-party base, no sensor-only/hardware claim",
            "train_seed":a.seed,"train_seeds":train_seeds,"eval_seeds":a.eval_seeds,"history":history,
            "course":{"x_min_success":3.25,"x_max_bound":5.,"abs_y_max_success":.35,"abs_y_bound":.8},
            "results":results}
    (a.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":main()
