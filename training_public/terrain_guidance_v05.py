# SPDX-License-Identifier: Apache-2.0
"""Decoupled yaw/lateral command calibration on pinned terrain actor; no actor training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.terrain_v03 import MODES
from training_public.rough_reference_guided_v04 import GuidedBaseline,GuidedReference
from training_public.rough_reference_v04 import fetch_reference,verify_graph,evaluate_one
from training_public.terrain_distill_v04 import C as PRIOR
C=json.loads((ROOT/"configs/terrain_guidance_v05.json").read_text())

class Decoupled(GuidedReference):
    def __init__(self,cache,mode,path,params):
        super().__init__(cache,mode,path,PRIOR["joint_order"])
        self.set_gains(PRIOR["shared_guidance"])
        self.params=np.asarray(params,np.float32)
        if self.params.shape!=(7,) or not np.isfinite(self.params).all() or (self.params<0).any() or (self.params>np.array([3,2,1,3,.4,.6,.8])+1e-6).any():
            raise ValueError("guidance parameter range")
    def proprio(self):
        o,R,vel=super().proprio()
        if not hasattr(self,"params"):return o,R,vel
        d=self.data;y=float(d.qpos[1]);yaw=math.atan2(R[1,0],R[0,0]);c,s=math.cos(yaw),math.sin(yaw)
        k,damp,ki,ky,lim,slow,couple=self.params
        lateral=float(np.clip(-k*y-damp*d.qvel[1]-ki*self.cross_integral,-lim,lim))
        # Heading is separated from lateral correction at couple=0.
        speed=self.speed*(1-slow*np.clip(abs(y)/.65,0,1))
        heading=couple*math.atan2(lateral,max(.1,speed))
        err=math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
        cmd=np.array([c*speed+s*lateral,-s*speed+c*lateral,np.clip(ky*err,-.8,.8)])
        o[6:9]=np.clip(cmd,[0.,-.4,-.8],[.95,.4,.8])*min(1.,self.t/25.)
        return o,R,vel

def worker(task):
    cache,path,mode,seed,arm,p=task
    if arm=="frozen":
        e=GuidedBaseline(cache,mode)
        e.set_gains(PRIOR["shared_guidance"])
    elif arm=="reference":
        e=GuidedReference(cache,mode,path,PRIOR["joint_order"])
        e.set_gains(PRIOR["shared_guidance"])
    else:e=Decoupled(cache,mode,path,p)
    r=evaluate_one(e,seed,arm);r["terrain"]=mode
    return r

def evaluate(pool,cache,path,seeds,arm,p=None):
    return list(pool.map(worker,[(cache,path,m,s,arm,p) for m in MODES for s in seeds[m]]))

def metrics(rows):
    return {m:{k:sum(r["status"]==k for r in rows if m=="all" or r["terrain"]==m) for k in ("SUCCESS","FALL","OUT_OF_CORRIDOR","STALL","TIMEOUT")} for m in ("all",)+MODES}
def rank(rows):
    a=metrics(rows)["all"]
    return (a["SUCCESS"],-a["FALL"],-a["OUT_OF_CORRIDOR"],float(np.mean([r["progress_x_m"] for r in rows])))
def feasible(candidate, baselines):
    a=metrics(candidate)
    return all(a["all"]["SUCCESS"]>metrics(b)["all"]["SUCCESS"] and all(a[m][k]<=metrics(b)[m][k] for m in MODES for k in ("FALL","OUT_OF_CORRIDOR")) for b in baselines)
def record(r):return {"metrics":metrics(r),"trials":r}
def run(out,cache,ref,checkpoint=None):
    sets=[set(s for m in MODES for s in C[k][m]) for k in ("train","validation","test")]
    assert len(set.union(*sets))==sum(map(len,sets))
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref);verify_graph(path)
    rep={"scope":"simulation-only deterministic command calibration; unchanged 235D external reference actor; ideal odometry/height rays","config":C,"train":[],"validation":{}}
    def save(): (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=3) as pool:
        if checkpoint:
            with np.load(checkpoint,allow_pickle=False) as z:p=z["params"]
            shortlist=[p.tolist()]
        else:
            for i,p in enumerate(C["candidates"]):
                rows=evaluate(pool,cache,path,C["train"],f"candidate_{i}",p)
                rep["train"].append({"index":i,"params":p,**record(rows)})
                print("TRAIN",i,metrics(rows)["all"],flush=True);save()
            shortlist=[r["params"] for r in sorted(rep["train"],key=lambda r:rank(r["trials"]),reverse=True)[:C["shortlist"]]]
        b=[evaluate(pool,cache,path,C["validation"],arm) for arm in ("frozen","reference")]
        rep["validation"]={k:record(r) for k,r in zip(("frozen","reference"),b)}
        vs=[]
        for i,p in enumerate(shortlist):
            rows=evaluate(pool,cache,path,C["validation"],f"shortlist_{i}",p)
            vs.append({"params":p,"eligible":feasible(rows,b),**record(rows)})
            print("VAL",i,vs[-1]["eligible"],metrics(rows)["all"],flush=True)
        rep["validation"]["candidates"]=vs
        eligible=[r for r in vs if r["eligible"]]
        chosen=max(eligible or vs,key=lambda r:rank(r["trials"]))
        p=np.array(chosen["params"],np.float32)
        np.savez_compressed(out/"terrain_guidance_v05.npz",params=p)
        rep["validation_gate_passed"]=bool(eligible);rep["selected_default"]="reference_guidance" if eligible else "frozen"
        rep["research_candidate"]=p.tolist();save()
        rep["test"]={}
        for arm,params in (("frozen",None),("reference",None),("decoupled",p)):
            rows=evaluate(pool,cache,path,C["test"],arm,params)
            rep["test"][arm]=record(rows)
            print("TEST",arm,metrics(rows),flush=True);save()
        rep["test_nonregression"]=feasible(rep["test"]["decoupled"]["trials"],[rep["test"][k]["trials"] for k in ("frozen","reference")])
        # A validation pass alone is not enough to publish a new default.
        if not rep["test_nonregression"]:rep["selected_default"]="frozen"
        save()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--checkpoint",type=Path)
    a=p.parse_args();run(a.output,a.cache,a.reference_cache,a.checkpoint)
