# SPDX-License-Identifier: Apache-2.0
"""Three faster bounded keyframes, separate simulated recovery protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.terrain_getup_v05 import REST,CONDITIONS,evaluate,eval_one,summary

C=json.loads((ROOT/"configs/terrain_getup_dynamic_v05.json").read_text())
# Identical limits front/rear, so reflection stays inside the smaller common box.
LO=np.tile([-.95,-.48,-2.70],4)
HI=np.tile([.95,3.40,-.85],4)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        p=f["keyframes"]
        if p.shape!=(3,12) or not np.isfinite(p).all() or (p<LO-1e-6).any() or (p>HI+1e-6).any():
            raise ValueError("invalid keyframe checkpoint")
        return p

def run(out,cache,checkpoint=None):
    sets=[set(C[k+"_seeds"]) for k in ("train","validation","test")]
    assert len(set.union(*sets))==sum(map(len,sets))
    out.mkdir(parents=True,exist_ok=False)
    cache=ensure_assets(cache)
    history=[]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        if checkpoint:
            best=load(checkpoint)
        else:
            rng=np.random.default_rng(C["optimizer_seed"])
            mean=np.stack([REST,REST,DEFAULT])
            # Positive roll: fold lower side first, then drive asymmetric legs.
            mean[0,[3,9]]=-.85
            mean[0,[0,6]]=.85
            mean[0,[1,7]]=2.6
            mean[1,[3,9]]=-.8
            mean[1,[4,10]]=.3
            mean[1,[5,11]]=-.9
            mean[2,[0,6]]=.5
            sd=np.tile([.65,.95,.65],(3,4))
            best=np.clip(mean,LO,HI);bestscore=-np.inf
            for gen in range(C["generations"]):
                candidates=[best.copy()]+[np.clip(mean+sd*rng.normal(size=(3,12)),LO,HI) for _ in range(C["population"]-1)]
                tasks=[(cond,s,cache,p) for p in candidates for cond in ("side_left","side_right") for s in C["train_seeds"]]
                rows=list(pool.map(eval_one,tasks))
                n=2*len(C["train_seeds"])
                groups=[rows[i*n:(i+1)*n] for i in range(len(candidates))]
                scores=[float(np.mean([r["score"] for r in g])) for g in groups]
                rank=np.argsort(scores)[::-1]
                if scores[rank[0]]>bestscore:
                    bestscore=scores[rank[0]];best=candidates[rank[0]].copy()
                elite=np.asarray([candidates[i] for i in rank[:C["elite"]]])
                mean=.15*mean+.85*elite.mean(axis=0)
                sd=np.maximum(.11,.25*sd+.75*elite.std(axis=0))
                history.append({"generation":gen,"candidates":len(candidates),"best_score":bestscore,
                                "best_success":sum(r["success"] for r in groups[int(rank[0])]),"scores":scores,
                                "trials":groups,"keyframes":[p.tolist() for p in candidates]})
                np.savez_compressed(out/"terrain_getup_dynamic_v05.npz",keyframes=best.astype(np.float32))
                (out/"training.json").write_text(json.dumps(history,indent=2)+"\n")
                print(gen,bestscore,history[-1]["best_success"],flush=True)
            best=load(out/"terrain_getup_dynamic_v05.npz")
        rep={"scope":"simulation-only dynamic three-keyframe recovery, separate seed cohorts","configuration":C,
             "training_rollouts":sum(x["candidates"]*2*len(C["train_seeds"]) for x in history)}
        for split in ("validation","test"):
            arms={}
            for arm,p in (("direct_stand",None),("cem_dynamic",best)):
                rows=evaluate(pool,cache,C[split+"_seeds"],p)
                arms[arm]={"summary":summary(rows),"trials":rows}
            rep[split]=arms
            print(split,{k:v["summary"] for k,v in arms.items()},flush=True)
            if split=="validation":
                a,b=arms["cem_dynamic"]["summary"],arms["direct_stand"]["summary"]
                rep["validation_gate_passed"]=a["all"]["success"]>b["all"]["success"] and all(a[c]["success"]>=b[c]["success"] for c in CONDITIONS)
                rep["selected"]="cem_dynamic" if rep["validation_gate_passed"] else "direct_stand"
            (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();run(a.output,a.cache,a.checkpoint)
