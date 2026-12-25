# SPDX-License-Identifier: Apache-2.0
"""Separate ray-based pause/restart recovery experiment; simulation only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v02 import RayTerrainEnv,evaluate,summarize,score

CONFIG=Path(__file__).with_name("terrain_recovery_v02.json")

class RecoveryRayEnv(RayTerrainEnv):
    def __init__(self,cache,randomize=False):
        super().__init__(cache,randomize)
        self.observation_space=spaces.Box(-np.inf,np.inf,(57,),np.float32)
    def obs(self):
        return np.r_[super().obs(),min(1.,self.stall/200.)].astype(np.float32)
    def step(self,action):
        # Separate recovery protocol: asymmetric speed correction; never drive backward.
        a=np.asarray(action,dtype=np.float32).copy()
        a=np.clip(a,-1.,1.)
        self.speed=float(np.clip(.7+a[12]*(.7 if a[12]<0 else .25),0.,.95))
        a[12]=0.
        try:
            return super().step(a)
        finally:
            self.speed=.7

def actor_from_params(params):
    p=np.asarray(params,dtype=np.float32)
    if p.shape!=(6,) or not np.isfinite(p).all():raise ValueError("invalid parameters")
    if not (0<=p[0]<=80 and 0<=p[1]<=40 and 0<=p[2]<=60 and 0<=p[3]<=1 and 0<=p[4]<=1 and abs(p[5])<=1):
        raise ValueError("out of bounds")
    def actor(o):
        a=np.zeros(15,np.float32)
        h=o[45:51]
        if not np.isfinite(o).all() or np.min(h)<0 or max(h)<.1 or -o[5]<.70 or o[55]<.99:return a
        # Optional damping (<.175 m/s) when significant body tilt is observed.
        tilt=np.clip((.92+o[5])/.15,0.,1.)
        a[12]=-.25*p[4]*tilt
        # Zero candidate disables recovery, preserving exactly the frozen baseline.
        stall=o[56]*200.
        if p[0]>0 and stall>=p[0] and p[1]+p[2]>0:
            elapsed=stall-p[0]
            phase=elapsed%(p[1]+p[2])
            if phase<p[1]:
                a[12]=-1. # full commanded pause, never negative velocity.
            else:
                a[12]=p[3]
                cycle=int(elapsed//(p[1]+p[2]))
                a[14]=p[5]*(1 if cycle%2==0 else -1)
        return a
    return actor

def load_actor(path):
    with np.load(path,allow_pickle=False) as z:return actor_from_params(z["params"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--config",type=Path,default=CONFIG)
    a=p.parse_args();c=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
    assert not(set(c["train_fixed"]+c["train_perturbed"])&set(c["test_fixed"]+c["test_perturbed"]))
    cache=ensure_assets(a.cache)
    fixed=RecoveryRayEnv(cache,False);pert=RecoveryRayEnv(cache,True)
    history=[]
    if a.checkpoint:actor=load_actor(a.checkpoint)
    else:
        best=None;best_score=-np.inf
        for i,param in enumerate(c["candidates"]):
            actor=actor_from_params(param)
            rows=evaluate(fixed,actor,c["train_fixed"])+evaluate(pert,actor,c["train_perturbed"])
            rec={"candidate":i,"params":param,"score":score(rows),"summary":summarize(rows),"trials":rows}
            history.append(rec)
            print(i,rec["score"],rec["summary"],flush=True)
            # Rank by joint success/failure objective only, using exclusively train runs.
            if rec["score"]>best_score:
                best_score=rec["score"];best=np.array(param,dtype=np.float32)
            (a.output/"training_history.json").write_text(json.dumps(history,indent=2)+"\n")
            np.savez_compressed(a.output/"terrain_recovery_v02.npz",params=best)
        actor=load_actor(a.output/"terrain_recovery_v02.npz")
        with (a.output/"learning_curve.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["candidate","episodes_total","score","running_best_score","success","fall","stall"])
            running=-np.inf
            for i,x in enumerate(history):
                running=max(running,x["score"]);s=x["summary"]
                w.writerow([i,(i+1)*s["episodes"],x["score"],running,s["success"],s["fall"],s["stall"]])
    results={}
    for label,env,seeds in [("fixed_rubble",fixed,c["test_fixed"]),("perturbed_rubble",pert,c["test_perturbed"])]:
        base=evaluate(env,None,seeds);trained=evaluate(env,actor,seeds)
        results[label]={"baseline":base,"trained":trained}
        print(label,"baseline",summarize(base),"trained",summarize(trained),flush=True)
    (a.output/"report.json").write_text(json.dumps({"scope":"simulator only, ray-based conservative pause/restart, strict bounds, corrected frame, frozen actor","config":c,"history":history,"results":results},indent=2)+"\n")
if __name__=="__main__":main()
