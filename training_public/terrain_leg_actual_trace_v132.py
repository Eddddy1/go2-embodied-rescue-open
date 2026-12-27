# SPDX-License-Identifier: Apache-2.0
"""Additional native replay of true lower-leg geometric clearance, instrumentation only."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from training_public.terrain_leg_candidate_v131 import choose,captures
from training_public.terrain_ssqp_strip_v127 import run_one,DOMAINS

def worker(t):
    *base,variant,exit_x=t
    options={"record_geom":True}
    if variant=="clearance":options["exit_x"]=exit_x
    r=run_one(tuple(base)+(options,));r["variant"]=variant;return r

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    x=choose(captures(a.out))["desired_m"]
    tasks=[(a.upstream.resolve(),a.cache.resolve(),"actual_trace",d,13280+i,"reference_default","oracle_region",v,x) for i,d in enumerate(DOMAINS) for v in ("old","clearance")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=[]
        for r in pool.map(worker,tasks):
            print(r["domain"],r["variant"],r["status"],r["qualified"],len(r["geometry_trace"]),flush=True);rr.append(r)
            if len(rr)%2==0:
                (a.out/f"actual_trace_{(len(rr)-1)//2:03d}.json.xz").write_bytes(lzma.compress(json.dumps(rr[-2:],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
