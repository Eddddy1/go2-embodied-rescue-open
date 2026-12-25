# SPDX-License-Identifier: Apache-2.0
"""Ray-based, conservative residual search on the corrected-frame Go2 simulator."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_corrected import CorrectedTerrainEnv
from gymnasium import spaces

CONFIG=Path(__file__).with_name("terrain_v02.json")
RAY_OFFSETS=np.array([-.25,0.,.15,.30,.45,.60])
RAY_DOWN=np.array([0.,0.,-1.])
RAY_GROUP=np.array([0,0,0,0,0,1],dtype=np.uint8)

class RayTerrainEnv(CorrectedTerrainEnv):
    """Range rays exclude robot geoms. Heights inferred from ray distances, not scene specs."""
    def __init__(self,cache,randomize=False):
        super().__init__(cache,randomize)
        self.floor_id=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,"floor")
        self.ground_ids=np.r_[self.floor_id,self.terrain_ids]
        self.model.geom_group[self.model.geom_group==5]=4
        self.model.geom_group[self.ground_ids]=5
        self.ray_hit=np.array([-1],dtype=np.int32)
    def reset(self,*,seed=None,options=None):
        obs,info=super().reset(seed=seed,options=options)
        self.friction=float(self.np_random.uniform(.75,1.15)) if self.randomize else .9
        self.model.geom_friction[self.ground_ids,0]=self.friction
        mujoco.mj_forward(self.model,self.data)
        return self.obs(),info
    def heights(self):
        d=self.data
        R=d.xmat[self.base].reshape(3,3)
        yaw=math.atan2(R[1,0],R[0,0])
        heading=np.array([math.cos(yaw),math.sin(yaw)])
        result=np.empty(6)
        # The simulated downward range scanner uses body position and yaw, and known floor datum.
        for i,dx in enumerate(RAY_OFFSETS):
            xy=d.qpos[:2]+dx*heading
            origin=np.r_[xy,d.qpos[2]+.5]
            dist=mujoco.mj_ray(self.model,d,origin,RAY_DOWN,RAY_GROUP,True,-1,self.ray_hit)
            result[i]=-1. if dist<0 else np.clip((origin[2]-dist)/.13,0.,2.)
        return result

def actor_from_params(params):
    p=np.asarray(params,dtype=np.float32)
    if p.shape!=(10,) or not np.isfinite(p).all() or max(abs(p))>1.000001:
        raise ValueError("invalid residual parameters")
    # Zero candidate exactly reproduces frozen baseline.
    def actor(o):
        h=o[45:51]
        # Strong fail-closed gate: unobserved terrain, malformed inputs, flat, excessive tilt, or initialization.
        if not np.isfinite(o).all() or np.min(h)<0. or max(h)<.1 or -o[5]<.70 or o[55]<.99:
            return np.zeros(15,np.float32)
        ahead=max(h[2:]);near=max(h[:3]);stall=o[54]*100.
        # Only intervene once the progress watchdog is delayed, except learned tilt damping.
        onset=20.+50.*(p[0]+1.)/2.
        gate=np.clip((stall-onset)/20.,0.,1.)
        # Pulsed withdrawal/advance, bounded and zero as soon as forward progress resumes.
        phase=1. if int(stall//15)%2 else -.55
        vx=float(gate*(p[1]+p[2]*phase+p[3]*ahead))
        # Mild tilt-triggered damping before a fall; no intervention at extreme tilt.
        tilt=np.clip((.92+o[5])/.15,0.,1.)
        vx-=max(0.,p[4])*tilt
        ht=max(ahead,near)
        fth=gate*p[5]*ht;fca=gate*p[6]*ht
        rth=gate*p[7]*near;rca=-gate*p[7]*near
        vy=gate*p[8]*np.clip(-o[52]*2.,-1.,1.)
        wz=gate*p[9]*np.clip(o[8]-o[52],-1.,1.)
        return np.clip([0,fth,fca,0,fth,fca,0,rth,rca,0,rth,rca,vx,vy,wz],-1.,1.).astype(np.float32)
    return actor

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:
        return actor_from_params(z["params"])

def evaluate(env,actor,seeds):
    rows=[]
    for seed in seeds:
        o,_=env.reset(seed=seed);ret=0.;interventions=0;activated_stall=0
        while True:
            a=np.zeros(15,np.float32) if actor is None else actor(o)
            active=bool(np.max(np.abs(a))>1e-8)
            interventions+=active;activated_stall+=active and o[54]>=.20
            o,r,term,trunc,info=env.step(a);ret+=r
            if term or trunc:break
        rows.append({"seed":seed,"return":float(ret),"friction":env.friction,"interventions":int(interventions),"stall_interventions":int(activated_stall),**info})
    return rows

def summarize(rows):
    return {"episodes":len(rows),"success":sum(r["reached"] for r in rows),"fall":sum(r["fallen"] for r in rows),
        "stall":sum(r["status"]=="STALL" for r in rows),"out":sum(r["status"]=="OUT_OF_CORRIDOR" for r in rows),
        "timeout":sum(r["status"]=="TIMEOUT" for r in rows),"mean_max_x_m":float(np.mean([r["max_progress_x_m"] for r in rows]))}

def score(rows):
    return float(np.mean([6*r["reached"]+min(r["max_progress_x_m"],3.25)-4*r["fallen"]-3*(r["status"]=="OUT_OF_CORRIDOR")-.4*abs(r["lateral_m"])-.1*r["interventions"]/max(1,r["steps"]) for r in rows]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--config",type=Path,default=CONFIG)
    a=p.parse_args()
    c=json.loads(a.config.read_text())
    assert not (set(c["train_fixed"]+c["train_perturbed"])&set(c["test_fixed"]+c["test_perturbed"]))
    assert c["population"]>=5 and c["generations"]>=1
    a.output.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(a.cache)
    fixed=RayTerrainEnv(cache,False);pert=RayTerrainEnv(cache,True)
    history=[]
    if a.checkpoint:actor=load_actor(a.checkpoint)
    else:
        mu=np.zeros(10);sigma=np.full(10,.45)
        best=np.zeros(10);rng=np.random.default_rng(c["seed"])
        for g in range(c["generations"]):
            candidates=[np.zeros(10),best]+[np.clip(mu+rng.normal(size=10)*sigma,-1.,1.) for _ in range(c["population"]-2)]
            scored=[]
            for candidate in candidates:
                actor=actor_from_params(candidate)
                rows=evaluate(fixed,actor,c["train_fixed"])+evaluate(pert,actor,c["train_perturbed"])
                scored.append((score(rows),candidate,rows))
            base_score=scored[0][0];base_summary=summarize(scored[0][2])
            scored.sort(key=lambda x:x[0],reverse=True)
            elite=np.array([x[1] for x in scored[:max(2,c["population"]//3)]])
            mu=elite.mean(axis=0);sigma=np.maximum(elite.std(axis=0),.13)
            best=scored[0][1].copy()
            rec={"generation":g,"train_trials":c["population"]*(len(c["train_fixed"])+len(c["train_perturbed"])),
                 "baseline_score":base_score,"best_score":scored[0][0],"baseline_summary":base_summary,
                 "best_summary":summarize(scored[0][2]),"best_train_trials":scored[0][2],
                 "candidate_scores":[x[0] for x in scored]}
            history.append(rec);print({k:v for k,v in rec.items() if k!="best_train_trials"},flush=True)
            # Save training-only receipt each generation; no test metrics until final.
            (a.output/"training_history.json").write_text(json.dumps(history,indent=2)+"\n")
            np.savez_compressed(a.output/"terrain_v02.npz",params=best.astype(np.float32))
        actor=load_actor(a.output/"terrain_v02.npz")
    results={}
    for label,env,seeds in [("fixed_rubble",fixed,c["test_fixed"]),("perturbed_rubble",pert,c["test_perturbed"])]:
        base=evaluate(env,None,seeds);trained=evaluate(env,actor,seeds)
        results[label]={"baseline":base,"trained":trained}
        print(label,"baseline",summarize(base),"trained",summarize(trained),flush=True)
    (a.output/"report.json").write_text(json.dumps({"scope":"simulation only; raycast ranges, simulator pose, corrected frame, strict bounds, frozen third-party actor","config":c,"history":history,"results":results},indent=2)+"\n")
    if history:
        with (a.output/"learning_curve.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["generation","episodes_total","baseline_score","best_score","baseline_success","best_success","baseline_fall","best_fall"])
            for i,r in enumerate(history):w.writerow([i,(i+1)*r["train_trials"],r["baseline_score"],r["best_score"],r["baseline_summary"]["success"],r["best_summary"]["success"],r["baseline_summary"]["fall"],r["best_summary"]["fall"]])

if __name__=="__main__":main()
