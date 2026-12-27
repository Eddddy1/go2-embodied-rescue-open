# SPDX-License-Identifier: Apache-2.0
"""Prospective sampled primitive clearance proof; same physical guard.
Run both known original strip shapes in isolation. No default-policy change."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_ssqp_common_v118 import DOMAINS
import training_public.terrain_ssqp_strip_v127 as strip
FIVE=(1.,0.,.23,1.2,.05)
VARIANTS=("old","proof","proof_xz","proof_drop","proof_drop2")
def worker(t):
    up,cache,split,domain,seed,pose,variant,out,shape=t
    spec=NINE if shape=="nine" else FIVE
    opt=dict(exit_x=1.332 if shape=="nine" else 1.342,record_all_geometry=True,record_support=True,record_geom=False,
             capture_end_state=True,record_entry_tracking=True,tracking_end_stage=250,contact_resolve=True,
             record_prospective_certificate=True,event_transfer="sweep_resolved" if variant=="old" else "sweep_certified_resolved")
    if shape=="nine":opt.update(entry_x=.708,entry_region=True)
    if variant in ("proof_drop","proof_drop2"):
        assert shape=="nine"
        opt.update(early_exit_drop={"FR_foot":1 if variant=="proof_drop" else 2})
    if variant=="proof_xz":
        assert shape=="nine"
        opt.update(exit_by_foot={"FL_foot":1.392},fl_far_frame_z=.009)
    with fixture(spec):r=strip.run_one((up,cache,split,domain,seed,pose,"oracle_region",opt))
    r["variant"]=variant;r["shape"]=shape
    cap=r.pop("all_leg_trace");z=cap["raw_aabb"];raw=z[...,0];b=z[...,1];dist=np.where(b>0,b,raw)
    idx=cap["foot_idx"];mask=dist.copy()
    for j in range(4):mask[:,j,idx[j]]=np.inf
    mi=mask.argmin(axis=2);n=len(z);wit=np.empty((n,4,2,2),np.float64)
    for j in range(4):
        wit[:,j,0]=z[np.arange(n),j,mi[:,j]]
        wit[:,j,1]=z[:,j,idx[j]]
    stem=f"{split}_{seed}_{pose}_{variant}"
    np.savez_compressed(out/(stem+".npz"),raw_aabb=wit,foot_idx=np.ones(4,np.int32),nonfoot_geom_idx=mi.astype(np.int8),
        full_original_foot_idx=idx,query_count=np.asarray(dist.size,np.int64),native_zero_count=np.asarray(np.sum((raw==0)&(b>0)),np.int64),
        original_raw_sha=np.asarray(sha256(z.tobytes()).hexdigest()),loads=cap["loads"],feet=cap["feet"],steps=cap["steps"])
    r["all_leg_trace_file"]=stem+".npz";r["all_leg_trace_meta"]={k:cap[k] for k in ("labels","plans")}
    # Full same-state primitive certificates incl actual transforms, inline
    # in compressed run receipt to avoid separate loosely linked objects.
    r["prospective_proof"]=cap["prospective_proof"]
    r["proof_rows"]=len(cap["prospective_proof"])
    return r
def main():
    p=argparse.ArgumentParser()
    for n in ("upstream","cache","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--split",choices=("design","validation","test","parity"),required=True)
    p.add_argument("--workers",type=int,default=6);p.add_argument("--shape",choices=("nine","five"),default="nine")
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=VARIANTS)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    first={"design":15400,"validation":15500,"test":15600,"parity":15550}[a.split]
    tasks=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,first+i*10+j,pose,v,a.out.resolve(),a.shape) for i,d in enumerate(DOMAINS) for j in range(1) for pose in ("mpc_nominal","reference_default") for v in a.variants]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            last=r["overlap_receipts"][-1] if r.get("overlap_receipts") else {}
            print(r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],r["rear_final"],r["peak_nonfoot_N"],last.get("crossing"),last.get("cert_nf"),last.get("edge_exact_min"),last.get("cert_count"),last.get("cert_expected"),flush=True)
            (a.out/r["all_leg_trace_file"].replace(".npz",".json.xz")).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
