# SPDX-License-Identifier: Apache-2.0
"""Replay archive summaries for the independent shallow flat qualification."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_flat_v115 import GUARD,TARGETS,STAGE

def read_rows(path):
    rows=[]
    for p in sorted(path.glob("v11*_runs.json.xz")):
        rows.extend(json.loads(lzma.decompress(p.read_bytes())))
    return rows

def pass_rule(r):
    a=[x for x in r["rows"] if 1.3<=x["time"]<=r["seconds"]-.7]
    b=[x for x in r["rows"] if x["time"]>=r["seconds"]-.24]
    return bool(r["status"]=="COMPLETE" and a and min(x["upright"] for x in a)>=GUARD["min_steady_upright"] and b and max(x["speed"] for x in b)<GUARD["max_settle_speed"] and max(x["angular_speed"] for x in b)<GUARD["max_settle_angular"] and (r["name"]=="settle" or r["tracking_ratio"]>=GUARD["min_tracking_ratio"]) and r["known_convergence"]==len(r["solves"]) and r["nonconverged"]/max(1,r["known_convergence"])<=GUARD["max_nonconverged_fraction"])

def summarize(rows):
    def metrics(a):
        t=[x["seconds"] for r in a for x in r["solves"]]
        return dict(runs=len(a),steps=sum(r["steps"] for r in a),numeric_valid=sum(r["numeric_valid"] for r in a),complete=sum(r["status"]=="COMPLETE" for r in a),qualified=sum(pass_rule(r) for r in a),settled=sum(r["settled"] for r in a),nonfoot_stops=sum(r["status"]=="NONFOOT_CONTACT" for r in a),falls=sum(r["status"]=="FALL" for r in a),solver_failures=sum(r["status"]=="SOLVER_FAILURE" for r in a),solves=len(t),nonconverged=sum(r["nonconverged"] for r in a),overruns=sum(x>STAGE for x in t),solver_median_s=float(np.median(t)),solver_p95_s=float(np.percentile(t,95)),solver_p99_s=float(np.percentile(t,99)),max_applied_Nm=max(r["max_applied_Nm"] for r in a),peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),clip_count=sum(r["clip_count"] for r in a))
    test=[r for r in rows if r["seed"]>0]
    return dict(all=metrics(rows),test=metrics(test),
        by_command={n:metrics([r for r in test if r["name"]==n])|{"measured_axis":[r["mean_tracking"] for r in test if r["name"]==n],"final_peak_speed":[max(x["speed"] for x in r["rows"] if x["time"]>=r["seconds"]-.24) for r in test if r["name"]==n]} for n in TARGETS},
        by_seed={str(s):metrics([r for r in test if r["seed"]==s]) for s in sorted({r["seed"] for r in test})},original_course_qualified=all(pass_rule(r) for r in test),shared_actuator_contract=False,train_gradients=0)

def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);a=p.parse_args()
    print(json.dumps(summarize(read_rows(a.path)),indent=2,allow_nan=False))
if __name__=="__main__":main()
