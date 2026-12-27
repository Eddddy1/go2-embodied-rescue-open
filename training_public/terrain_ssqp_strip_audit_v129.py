# SPDX-License-Identifier: Apache-2.0
"""Recompute local strip diagnostic without treating progress as success."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_ssqp_strip_v127 import ARMS,GUARD,X1,STEPS,schedule,packhash

def read(path,split):
    return [r for p in sorted(path.glob(f"{split}_*.json.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]

def qualify(r):
    end=[x for x in r["rows"] if x["time"]>=6.48];steady=[x for x in r["rows"] if 1.3<=x["time"]<=5.9]
    return bool(r["status"]=="COMPLETE" and end and max(x["speed"] for x in end)<GUARD["max_settle_speed"] and max(x["angular_speed"] for x in end)<GUARD["max_settle_angular"] and min(x["body_lo"][0] for x in end)>X1+.02 and steady and min(x["upright"] for x in steady)>=GUARD["min_steady_upright"] and r["tracking_ratio"]>=GUARD["min_tracking_ratio"] and r["known_convergence"]==len(r["solves"]) and r["nonconverged"]/max(1,r["known_convergence"])<=GUARD["max_nonconverged_fraction"])

def groups(rows):
    g={}
    for r in rows:
        k=(r["domain"],r["seed"],r["pose"])
        if r["arm"] in g.setdefault(k,{}):raise ValueError("duplicate")
        g[k][r["arm"]]=r
    for a in g.values():
        assert set(a)==set(ARMS)
        for r in a.values():
            assert r["contract"]==a["blind"]["contract"]
            assert r["contract"]["command_sha"]==packhash(schedule())
            assert r["steps"]<=STEPS
            assert r["peak_applied_Nm"]<=23.5+1e-10
            assert qualify(r)==r["qualified"]
    return g

def summary(rows):
    def med(x):return float(np.median(x)) if x else None
    solves=[s for r in rows for s in r["solves"]]
    events=[(r,r.get("stop_receipt")) for r in rows if r.get("stop_receipt")]
    ct=Counter()
    for r,z in events:
        if z["contacts"]:
            t=max(z["contacts"],key=lambda c:c["normal_force_N"])
            ct[t["robot_body"]+"→"+t["world_geom"]]+=1
    err=[]
    # Prediction from start of stage versus measured end-of-stage feet.
    # Compare planar coordinates only: planner foot frame and sphere center
    # differ vertically. Early partial stages and design missing prediction
    # are not included.
    for r in rows:
        for x in r["rows"]:
            if x.get("predicted_next_foot_xyz") and x["time"]>.01:
                pred=np.asarray(x["predicted_next_foot_xyz"])[:,:2];actual=np.asarray(x["foot_centers"])[:,:2]
                err.extend(np.linalg.norm(pred-actual,axis=1).tolist())
    return dict(n=len(rows),steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rows),pass_count=sum(qualify(r) for r in rows),rear_final=sum(r["rear_final"] for r in rows),settled=sum(r["settled"] for r in rows),statuses=dict(Counter(r["status"] for r in rows)),
        root_last_sample_median=med([r["rows"][-1]["x"] for r in rows if r["rows"]]),root_exact_contact_median=med([z["root"][0] for r,z in events]),rear_last_sample_median=med([r["rows"][-1]["body_lo"][0] for r in rows if r["rows"]]),
        peak_nonfoot_median_N=med([r["peak_nonfoot_N"] for r in rows]),peak_nonfoot_max_N=max(r["peak_nonfoot_N"] for r in rows),
        peak_slip_median_mps=med([r["peak_foot_slip_mps"] for r in rows]),
        top_contact_foot_steps=np.sum([r["top_steps"] for r in rows],axis=0).tolist(),side_contact_foot_steps=np.sum([r["side_steps"] for r in rows],axis=0).tolist(),edge_loaded_foot_steps=np.sum([r["edge_loaded_steps"] for r in rows],axis=0).tolist(),stance_plane_mismatch_foot_steps=np.sum([r["mismatch_steps"] for r in rows],axis=0).tolist(),
        observed_any_top=sum(sum(r["top_steps"])>0 for r in rows),all_four_top=sum(all(v>0 for v in r["top_steps"]) for r in rows),
        solves=len(solves),nonconverged=sum(r["nonconverged"] for r in rows),stage_gap_p95=float(np.percentile([s["stage_gap"] for s in solves if s["stage_gap"] is not None],95)),constraint_violation_max=max(s["constraint_violation"] for s in solves if s["constraint_violation"] is not None),
        exact_stop_receipts=len(events),stop_contact_bodies=dict(ct),pred_planar_error_n=len(err),pred_planar_error_p95_m=float(np.percentile(err,95)) if err else None)

def audit(path):
    out={}
    for split in ("design","validation","test"):
        rows=read(path,split)
        if not rows:continue
        g=groups(rows);out[split]=dict(n=len(rows),steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rows),matched_groups=len(g),arms={a:summary([r[a] for r in g.values()]) for a in ARMS})
        for a in ARMS[1:]:
            p=[v[a]["rows"][-1]["x"]-v["blind"]["rows"][-1]["x"] for v in g.values()]
            out[split][a+"_vs_blind"]=dict(further_last_sample=sum(x>0 for x in p),median_delta_m=float(np.median(p)),gained=sum(qualify(v[a]) and not qualify(v["blind"]) for v in g.values()),lost=sum(qualify(v["blind"]) and not qualify(v[a]) for v in g.values()),new_physical_risk=sum(v["blind"]["status"]=="COMPLETE" and v[a]["status"]!="COMPLETE" for v in g.values()))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--out",type=Path);a=p.parse_args()
    r=audit(a.path)
    if a.out:a.out.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n")
    else:print(json.dumps(r,indent=2,allow_nan=False))
if __name__=="__main__":main()
