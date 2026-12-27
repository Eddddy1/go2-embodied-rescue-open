# SPDX-License-Identifier: Apache-2.0
"""Continuous swing for consecutive forecast-detected strip exits."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from training_public.terrain_ssqp_strip_v127 import run_one,DOMAINS

VARIANTS=("event_edge","continuous_fixed","continuous_edge","sweep_fixed","sweep_edge")
def worker(t):
    up,cache,split,domain,seed,pose,variant,out=t
    opt=dict(exit_x=1.342,record_all_geometry=True,record_support=True,record_geom=True,geometry_end=179,
             event_transfer=variant,contact_sync=True)
    r=run_one((up,cache,split,domain,seed,pose,"oracle_region",opt));r["variant"]=variant
    cap=r.pop("all_leg_trace");z=cap["raw_aabb"];raw=z[...,0];b=z[...,1];dist=np.where(b>0,b,raw)
    # Save exact minimum witness per native sample immediately. All twenty
    # geometries were queried before this loss-aware archival reduction.
    idx=cap["foot_idx"];masked=dist.copy()
    for j in range(4):masked[:,j,idx[j]]=np.inf
    mi=masked.argmin(axis=2)
    n=len(z);witness=np.empty((n,4,2,2),np.float64)
    for j in range(4):
        witness[:,j,0]=z[np.arange(n),j,mi[:,j]]
        witness[:,j,1]=z[:,j,idx[j]]
    from hashlib import sha256
    stem=f"{split}_{seed}_{pose}_{variant}"
    np.savez_compressed(out/(stem+".npz"),raw_aabb=witness,foot_idx=np.ones(4,dtype=np.int32),
        nonfoot_geom_idx=mi.astype(np.int8),full_original_foot_idx=idx,
        query_count=np.asarray(dist.size,dtype=np.int64),native_zero_count=np.asarray(np.sum((raw==0)&(b>0)),dtype=np.int64),
        original_raw_sha=np.asarray(sha256(z.tobytes()).hexdigest()),
        loads=cap["loads"],feet=cap["feet"],steps=cap["steps"])
    r["all_leg_trace_file"]=stem+".npz"
    r["all_leg_trace_meta"]={k:cap[k] for k in ("labels","plans")}
    r.pop("geometry_trace",None)
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--split",choices=("design","validation"),required=True)
    ap.add_argument("--workers",type=int,default=6);ap.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS[:3]));a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    first={"design":14300,"validation":14400}[a.split]
    groups=[(d,first+i*10) for i,d in enumerate(DOMAINS)]
    tasks=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,p,v,a.out.resolve()) for d,s in groups for p in ("mpc_nominal","reference_default") for v in a.variants]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            print(r["split"],r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],
                 [(x.get("boundary"),x.get("actual_release"),x.get("support"),x.get("clearance"),x.get("rejected")) for x in r["overlap_receipts"] if x.get("actual_release") is not None or x.get("rejected")],flush=True)
            (a.out/(r["all_leg_trace_file"].replace(".npz",".json.xz"))).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
