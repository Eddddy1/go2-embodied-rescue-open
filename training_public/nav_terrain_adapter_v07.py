# SPDX-License-Identifier: Apache-2.0
"""Bounded low-level velocity feedback, same frozen learned navigation policy."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,onnxruntime as ort
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import policy_session
from training_public.nav_terrain_bridge_v07 import make_model,C as BRIDGE,summarize
from training_public.nav_v01 import rollout
from training_public.nav_v02 import load
from training_public.rough_reference_v04 import fetch_reference,verify_graph

C=json.loads((ROOT/"configs/nav_terrain_adapter_v07.json").read_text())
class BodyTracker:
    def __init__(self,params):
        p=np.asarray(params,np.float32)
        if p.shape!=(5,) or not np.isfinite(p).all() or (p<0).any() or (p>1.).any():raise ValueError("invalid adapter")
        self.p=p;self.int=np.zeros(3)
    def __call__(self,desired,vel):
        px,py,pw,ki,slow=self.p
        target=np.asarray(desired,float).copy()
        target[0]*=1-slow*np.clip(abs(target[2])/.8,0,1)
        measured=np.array([vel[3],vel[4],vel[2]])
        error=target-measured
        # anti-windup plus slow decay; stop command remains zero when
        # the high-level goal-stop logic fires.
        if np.max(abs(desired))<1e-7:
            self.int[:]=0.;return np.zeros(3)
        self.int=np.clip(.98*self.int+.02*error,-.5,.5)
        cmd=target+np.array([px,py,pw])*error+ki*self.int
        return np.clip(cmd,[0.,-.4,-.8],[.80,.4,.8])
def worker(job):
    cache,path,ls,rs,arm,params=job
    torch.set_num_threads(1);m,goal,digest,boxes,strips=make_model(cache,ls)
    ppo=policy_session(cache);net=load(ROOT/"models/nav_v03_dagger.npz");terrain=None
    if arm!="frozen":
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        terrain=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    r=rollout(m,ppo,None,f"nav_adapt_v07_{ls}",rs,"continuous_raw",continuous_model=net,
              range_noise_m=BRIDGE["range_noise_m"],range_dropout=BRIDGE["range_dropout"],goal_override=goal,
              start_offset_m=BRIDGE["initial_offset_m"],initial_yaw_range=BRIDGE["initial_yaw_range_rad"],timeout_s=BRIDGE["timeout_s"],
              terrain_policy=terrain,terrain_command_adapter=BodyTracker(params) if params is not None else None)
    return {**r,"arm":arm,"layout_seed":ls,"family":ls%4,"scene_sha256":digest}
def evaluate(pool,cache,path,split,arm,p=None):
    return list(pool.map(worker,[(cache,path,l,C["robot_seed"][split],arm,p) for l in C[split]]))
def rank(rows):
    m=summarize(rows)["all"]
    return (m["REACHED"],-m["OBSTACLE_CONTACT"],-m["OUT_OF_BOUNDS"],-m["FALL"],-float(np.mean([r["goal_error_m"] for r in rows])))
def gate(candidate,others):
    a=summarize(candidate)
    return all(a["all"]["REACHED"]>summarize(b)["all"]["REACHED"] and all(a[str(f)][k]<=summarize(b)[str(f)][k] for f in range(4) for k in ("OBSTACLE_CONTACT","OUT_OF_BOUNDS","FALL")) for b in others)
def rec(rows):return {"metrics":summarize(rows),"trials":rows}
def run(out,cache,ref):
    if out.exists():raise FileExistsError(out)
    cache=ensure_assets(cache);path=fetch_reference(ref);verify_graph(path)
    sets=[set(C[k]) for k in ("train","validation","test")];assert len(set.union(*sets))==sum(map(len,sets))
    rep={"scope":"deterministic velocity feedback to bridge unchanged native high-level GRU and frozen 235D gait; simulation only, fresh layout cohorts","config":C,"train":[]}
    def save():out.write_text(json.dumps(rep,indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,p in enumerate(C["candidates"]):
            r=evaluate(pool,cache,path,"train",f"candidate_{i}",p);rep["train"].append({"index":i,"params":p,**rec(r)})
            print("TRAIN",i,summarize(r)["all"],flush=True);save()
        shortlist=sorted(rep["train"],key=lambda r:rank(r["trials"]),reverse=True)[:C["shortlist"]]
        b=[evaluate(pool,cache,path,"validation",arm) for arm in ("frozen","terrain")]
        rep["validation"]={k:rec(r) for k,r in zip(("frozen","terrain"),b)};rows=[]
        for i,v in enumerate(shortlist):
            r=evaluate(pool,cache,path,"validation",f"shortlist_{i}",v["params"])
            rows.append({"params":v["params"],"eligible":gate(r,b),**rec(r)});print("VAL",i,rows[-1]["eligible"],summarize(r)["all"],flush=True)
        eligible=[r for r in rows if r["eligible"]];best=max(eligible or rows,key=lambda v:rank(v["trials"]));p=best["params"]
        rep["validation"]["candidates"]=rows;rep["validation_gate_passed"]=bool(eligible);rep["research_params"]=p;save()
        rep["test"]={}
        for arm,param in (("frozen",None),("terrain",None),("adapter",p)):
            r=evaluate(pool,cache,path,"test",arm,param);rep["test"][arm]=rec(r);print("TEST",arm,summarize(r),flush=True);save()
        rep["test_gate_passed"]=gate(rep["test"]["adapter"]["trials"],[rep["test"][k]["trials"] for k in ("frozen","terrain")])
        rep["default_preserved"]=True;save()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.cache,a.reference_cache)
