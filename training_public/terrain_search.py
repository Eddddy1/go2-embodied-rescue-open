# SPDX-License-Identifier: Apache-2.0
"""Bounded terrain-conditioned structured residual search (simulation only)."""
import argparse
import json
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_residual import TerrainEnv,evaluate

def make_actor(params):
    p=np.array(params,dtype=np.float32)
    if p.shape!=(13,) or not np.isfinite(p).all() or np.max(abs(p))>1.000001:
        raise ValueError("Invalid parameters")
    def actor(o):
        h=o[45:51]
        # Terrain approach and transition signals; same correction left/right.
        ahead=max(h[2:]);near=max(h[1:3]);behind=h[0]
        rise=max(ahead-near,0.);drop=max(behind-ahead,0.)
        f=np.array([1.,ahead,rise],np.float32)
        b=np.array([1.,near,drop],np.float32)
        front_thigh=p[:3]@f;front_calf=p[3:6]@f
        rear_thigh=p[6:8]@b[:2];rear_calf=p[8:10]@b[:2]
        speed=p[10]+p[11]*ahead+p[12]*rise
        return np.clip([0,front_thigh,front_calf,0,front_thigh,front_calf,0,rear_thigh,rear_calf,0,rear_thigh,rear_calf,speed],-1,1).astype(np.float32)
    return actor

def load_search_actor(path):
    with np.load(path,allow_pickle=False) as z:
        return make_actor(z["params"])

def score(rows):
    return float(np.mean([r["max_progress_x_m"]+3*r["reached"]-.4*r["fallen"]-.2*abs(r["lateral_m"]) for r in rows]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--generations",type=int,default=5)
    p.add_argument("--population",type=int,default=10)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--eval-seeds",type=int,nargs="+",default=[701,802,903,1004,1105,1206])
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(a.cache)
    env=TerrainEnv(cache,randomize=True)
    train_seeds=[51,52,53]
    if set(train_seeds)&set(a.eval_seeds):p.error("disjoint seeds required")
    history=[]
    if a.checkpoint:
        actor=load_search_actor(a.checkpoint)
    else:
        rng=np.random.default_rng(a.seed)
        mu=np.zeros(13);sigma=np.ones(13)*.5
        best=mu.copy();best_score=-np.inf
        for g in range(a.generations):
            env.scale=[.85,1.,1.,1.,1.][min(g,4)]
            candidates=[np.zeros(13),best]+[np.clip(mu+rng.normal(size=13)*sigma,-1.,1.) for _ in range(a.population-2)]
            scored=[]
            for candidate in candidates:
                rows=evaluate(env,make_actor(candidate),train_seeds)
                scored.append((score(rows),candidate,rows))
            scored.sort(key=lambda x:x[0],reverse=True)
            top=scored[:max(2,a.population//3)]
            elite=np.array([x[1] for x in top])
            mu=elite.mean(axis=0);sigma=np.maximum(elite.std(axis=0),.12)
            best=scored[0][1].copy()
            history.append({"generation":g,"terrain_scale":env.scale,"score":scored[0][0],"train_trials":a.population*len(train_seeds),"best_train_trials":scored[0][2]})
            print(history[-1],flush=True)
        np.savez_compressed(a.output/"terrain_search.npz",params=best.astype(np.float32))
        actor=load_search_actor(a.output/"terrain_search.npz")
    results={}
    for label,randomize in [("fixed_rubble",False),("perturbed_rubble",True)]:
        ev=TerrainEnv(cache,randomize=randomize)
        results[label]={"baseline":evaluate(ev,None,a.eval_seeds),"trained":evaluate(ev,actor,a.eval_seeds)}
        print(label,results[label],flush=True)
    (a.output/"report.json").write_text(json.dumps({"scope":"simulator-only structured 13-parameter residual, frozen base; ground-truth terrain profile",
        "search_seed":a.seed,"train_seeds":train_seeds,"eval_seeds":a.eval_seeds,"history":history,"results":results},indent=2)+"\n")

if __name__=="__main__":main()
