# SPDX-License-Identifier: Apache-2.0
"""Static-evidence-derived exit target and fail-closed descent admission."""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from training_public.terrain_ssqp_strip_v127 import run_one,DOMAINS
from training_public.terrain_leg_clearance_v130 import LANDINGS

VARIANTS=("old","clearance","clearance_guard")
def choose(captures):
    # Select actual landing clearance >=5mm in both static root assumptions
    # on all development snapshots. Account for the maximum observed
    # actual-vs-next-stage lag as a conservative diagnostic reserve (not
    # a same-timestamp causal error), then round up to the tested grid.
    possible=[x for x in LANDINGS if all(any(z["landing_x"]==x and all(v["feasible"] for v in z["scan"].values()) for z in r["static_scan"]["samples"]) for r in captures)]
    if not possible:raise ValueError("no common actual-clearance landing")
    actual=min(possible)
    lag=max(float(r["stop_receipt"]["predicted_next_foot_xyz"][0][0]-r["stop_receipt"]["feet"][0][0]) for r in captures)
    desired=[x for x in LANDINGS if x>=actual+lag and all(any(z["landing_x"]==x and z["scan"]["observed_root"]["feasible"] for z in r["static_scan"]["samples"]) for r in captures)]
    if not desired:raise ValueError("no tested moving-root reachable desired landing")
    return dict(actual_min_m=actual,observed_max_nextstage_lag_m=lag,desired_m=min(desired),fixed_root_feasible_at_desired=all(any(z["landing_x"]==min(desired) and z["scan"]["fixed_root"]["feasible"] for z in r["static_scan"]["samples"]) for r in captures),criterion="all 8 common static path reserve >=5mm in fixed/observed-root; desired compensates observed lag, all moving-root scans feasible")

def captures(p):
    return [r for f in sorted(p.glob("capture_*.json.xz")) for r in json.loads(lzma.decompress(f.read_bytes()))]

def worker(t):
    *base,variant,exit_x=t
    opt={"exit_x":exit_x,"guard_descend":variant=="clearance_guard"} if variant!="old" else {}
    r=run_one(tuple(base)+ (opt,))
    r["variant"]=variant
    return r

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--split",choices=["design","test"],required=True);p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    selection=choose(captures(a.out));(a.out/"selection.json").write_text(json.dumps(selection,indent=2)+"\n");print("Frozen geometry selection",selection,flush=True)
    groups=[(d,13100+i) for i,d in enumerate(DOMAINS)] if a.split=="design" else [(d,13200+10*i+j) for i,d in enumerate(DOMAINS) for j in range(2)]
    items=[(a.upstream.resolve(),a.cache.resolve(),a.split,d,s,pose,"oracle_region",v,selection["desired_m"]) for d,s in groups for pose in ("mpc_nominal","reference_default") for v in VARIANTS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=[]
        for r in pool.map(worker,items):
            print(r["split"],r["domain"],r["pose"],r["variant"],r["status"],r["steps"],r["qualified"],r["rear_final"],r["peak_nonfoot_N"],len(r.get("admissions",[])),flush=True);rows.append(r)
            if len(rows)%4==0 or len(rows)==len(items):
                (a.out/f"{a.split}_{(len(rows)-1)//4:03d}.json.xz").write_bytes(lzma.compress(json.dumps(rows[-(len(rows)%4 or 4):],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
