# SPDX-License-Identifier: Apache-2.0
"""v188/189 research-only known-fixture native baseline/selector qualification."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_time_alignment_trial_v160 import FIVE
from training_public.terrain_ssqp_common_v118 import DOMAINS
import training_public.terrain_ssqp_strip_v127 as strip

SPLITS={"design":18800,"test":18900,"parity":18950}
ARMS=("endpoint","oracle_selector")

def worker(t):
    up,cache,split,domain,seed,pose,variant,out,shape=t
    spec=NINE if shape=="nine" else FIVE
    opt=dict(exit_x=1.332 if shape=="nine" else 1.342,record_all_geometry=True,record_support=True,record_geom=False,
             capture_end_state=True,record_entry_tracking=True,tracking_end_stage=190,contact_resolve=True,
             record_prospective_certificate=True,event_transfer="sweep_certified_resolved",planner_limit_mode="native",
             record_torque_components=True,time_alignment_mode="endpoint")
    if shape=="nine":opt.update(entry_x=.708,entry_region=True)
    if variant=="oracle_selector":opt["local_selector_v188"]=True
    with fixture(spec):r=strip.run_one((up,cache,split,domain,seed,pose,"oracle_region",opt))
    r["variant"]=variant;r["shape"]=shape
    cap=r.pop("all_leg_trace");z=cap["raw_aabb"];raw=z[...,0];b=z[...,1];dist=np.where(b>0,b,raw)
    idx=cap["foot_idx"];mask=dist.copy()
    for j in range(4):mask[:,j,idx[j]]=np.inf
    mi=mask.argmin(axis=2);n=len(z)
    # Preserve exact witness distances and measured support for all actual
    # transfer windows (rather than store duplicate full trajectory tensors).
    boundaries=sorted({e["boundary"] for e in r.get("overlap_receipts",[]) if e["crossing"]})
    steps=np.asarray(cap["steps"])
    stage=(steps-1)//12
    selected=np.zeros(n,dtype=bool)
    for bound in boundaries:selected|=(stage>=bound-4)&(stage<=bound+5)
    ix=np.flatnonzero(selected);wit=np.empty((len(ix),4,2,2),np.float64)
    for j in range(4):
        wit[:,j,0]=z[ix,j,mi[ix,j]]
        wit[:,j,1]=z[ix,j,idx[j]]
    stem=f"{split}_{seed}_{pose}_{variant}"
    np.savez_compressed(out/(stem+".npz"),raw_aabb=wit,foot_idx=np.ones(4,np.int32),nonfoot_geom_idx=mi[ix].astype(np.int8),
        full_original_foot_idx=idx,query_count=np.asarray(dist.size,np.int64),native_zero_count=np.asarray(np.sum((raw==0)&(b>0)),np.int64),
        original_raw_sha=np.asarray(sha256(z.tobytes()).hexdigest()),loads=cap["loads"][ix],feet=cap["feet"][ix],steps=steps[ix])
    r["all_leg_trace_file"]=stem+".npz";r["all_leg_trace_meta"]={k:cap[k] for k in ("labels","plans")}
    r["all_leg_trace_meta"].update(stored_windows=boundaries,total_samples=n,stored_samples=len(ix),
        full_load_sha=sha256(cap["loads"].tobytes()).hexdigest(),full_feet_sha=sha256(cap["feet"].tobytes()).hexdigest())
    r["prospective_proof"]=cap["prospective_proof"];r["proof_rows"]=len(r["prospective_proof"])
    # Archive all geometry certificates and solver/trajectory summary, and
    # native torque receipts around the predeclared second exit event.
    # Receipt list cropped after run: physical guard sees entire trajectory.
    r["entry_tracking"]=[a for a in r["entry_tracking"] if 174<=a["stage"]<=185]
    r["entry_tracking_scope"]="stages174–185 only; same original control/guard"
    return r

def main():
    p=argparse.ArgumentParser()
    for n in ("upstream","cache","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--split",choices=SPLITS,required=True)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    first=SPLITS[a.split];shape="five" if a.split=="parity" else "nine"
    groups=[(d,first+i*10) for i,d in enumerate(DOMAINS)]
    poses=("mpc_nominal",) if a.split=="design" else ("mpc_nominal","reference_default")
    tasks=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,seed,pose,v,a.out.resolve(),shape)
        for d,seed in groups for pose in poses for v in ARMS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            last=r["overlap_receipts"][-1] if r.get("overlap_receipts") else {}
            sr=r.get("local_selector_v188",[])
            print(r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],r["peak_nonfoot_N"],
                r["side_steps"],"events",len({e["boundary"] for e in r["overlap_receipts"] if e["actual_release"] is not None}),
                "selector",len(sr),sum(a["chosen"]!=0 for a in sr),last.get("crossing"),last.get("support"),flush=True)
            (a.out/r["all_leg_trace_file"].replace(".npz",".json.xz")).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
