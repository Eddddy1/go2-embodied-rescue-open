# SPDX-License-Identifier: Apache-2.0
"""Paired 9cm near-entry stance-inset feasibility pilot."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
from training_public.terrain_higher_fixture_v147 import fixture,NINE
from training_public.terrain_ssqp_common_v118 import DOMAINS
import training_public.terrain_ssqp_strip_v127 as strip

# Derived from observed max forward deviation 25.167 mm, near edge .78,
# foot radius .022, and unchanged 5mm extra diagnostic reserve. The nearest
# already statically tested point <=0.727833 is 0.708.
ENTRY_X=.708
VARIANTS=("base","target","region")
def worker(t):
    up,cache,split,domain,seed,pose,variant,out=t
    opt=dict(exit_x=1.332,record_all_geometry=True,record_support=True,record_geom=False,
             capture_end_state=True,record_entry_tracking=True,event_transfer="sweep_resolved",contact_resolve=True)
    if variant!="base":opt.update(entry_x=ENTRY_X,entry_region=(variant!="target"))
    if variant in ("fl_frame","fl_frame_z"):opt.update(exit_by_foot={"FL_foot":1.392},tracking_end_stage=245)
    if variant=="fl_frame_z":opt.update(fl_far_frame_z=.009)
    if split.startswith("certificate"):opt.update(record_certificate=True)
    with fixture(NINE):r=strip.run_one((up,cache,split,domain,seed,pose,"oracle_region",opt))
    r["variant"]=variant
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
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--upstream",type=Path,required=True);ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--split",choices=("diagnostic","design","test"),required=True)
    ap.add_argument("--workers",type=int,default=6);ap.add_argument("--variants",nargs="+",choices=VARIANTS,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);first={"diagnostic":14800,"design":14900,"test":15000}[a.split]
    # Two poses, four domains; fresh independent local test uses a new seed
    # cohort. No identical reruns or changed physical budget.
    groups=[(d,first+i*10) for i,d in enumerate(DOMAINS)]
    tasks=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,p,v,a.out.resolve()) for d,s in groups for p in ("mpc_nominal","reference_default") for v in a.variants]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(worker,tasks):
            print(r["split"],r["seed"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],r["rear_final"],r["peak_nonfoot_N"],
                  None if not r["stop_receipt"] else [(x["robot_body"],x["normal_force_N"],x["pos"]) for x in r["stop_receipt"]["contacts"]],flush=True)
            (a.out/(r["all_leg_trace_file"].replace(".npz",".json.xz"))).write_bytes(lzma.compress(json.dumps(r,separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
