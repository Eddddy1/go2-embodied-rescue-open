# SPDX-License-Identifier: Apache-2.0
"""Recompute paired common-plant terminal qualification and retain negatives."""
import argparse, json,lzma
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_common_v118 import ARMS,DOMAINS,GUARD,TARGETS,STAGE,schedule,packhash

def read(path,split):
    return [r for p in sorted(path.glob(f"{split}_*.json.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]

def qualify(r):
    steady=[x for x in r["rows"] if 1.3<=x["time"]<=2.9]
    end=[x for x in r["rows"] if x["time"]>=3.36]
    return bool(r["status"]=="COMPLETE" and steady and min(x["upright"] for x in steady)>=GUARD["min_steady_upright"] and end and max(x["speed"] for x in end)<GUARD["max_settle_speed"] and max(x["angular_speed"] for x in end)<GUARD["max_settle_angular"] and (r["name"]=="settle" or r["tracking_ratio"]>=GUARD["min_tracking_ratio"]) and (r["arm"]=="reference" or r["known_convergence"]==len(r["solves"]) and r["nonconverged"]/max(1,r["known_convergence"])<=GUARD["max_nonconverged_fraction"]))

def groups(rows):
    out={}
    for r in rows:
        key=(r["domain"],r["seed"],r["name"],r["contract"]["initial_pose"])
        if r["arm"] in out.setdefault(key,{}):raise ValueError("duplicate arm")
        out[key][r["arm"]]=r
    for a in out.values():
        assert set(a)==set(ARMS)
        ref=a["reference"]
        for r in a.values():
            assert {k:v for k,v in r["contract"].items() if k!="reference_encoder_parity_at_initial"}=={k:v for k,v in ref["contract"].items() if k!="reference_encoder_parity_at_initial"}
            assert r["contract"]["command_sha"]==packhash(schedule(r["name"]))
            assert qualify(r)==r["qualified"]
            assert r["max_applied_Nm"]<=23.5+1e-10
    return out

def metric(rows):
    def med(a):
        return float(np.median(a)) if a else None
    t=[s["seconds"] for r in rows for s in r["solves"]]
    return dict(n=len(rows),steps=sum(r["steps"] for r in rows),valid=sum(r["numeric_valid"] for r in rows),qualified=sum(qualify(r) for r in rows),settled=sum(r["settled"] for r in rows),complete=sum(r["status"]=="COMPLETE" for r in rows),risks={s:sum(r["status"]==s for r in rows) for s in ("FALL","NONFOOT_CONTACT","NUMERIC_INVALID","SOLVER_FAILURE")},terminal_peak_speed_median=med([r["terminal_peak_speed"] for r in rows if r["terminal_peak_speed"] is not None]),terminal_four_support_median=med([r["terminal_four_support_fraction"] for r in rows if r["terminal_four_support_fraction"] is not None]),tracking_median=med([r["tracking_ratio"] for r in rows if r["tracking_ratio"] is not None]),solves=len(t),nonconverged=sum(r["nonconverged"] for r in rows),overruns=sum(s>STAGE for s in t),p95_solver_s=float(np.percentile(t,95)) if t else None,clip_count=sum(r["clip_count"] for r in rows),max_applied_Nm=max(r["max_applied_Nm"] for r in rows) if rows else None)

def pair_metrics(g,old,new):
    return dict(groups=len(g),old_pass=sum(qualify(r[old]) for r in g),new_pass=sum(qualify(r[new]) for r in g),kept=sum(qualify(r[old]) and qualify(r[new]) for r in g),gained=sum(not qualify(r[old]) and qualify(r[new]) for r in g),lost=sum(qualify(r[old]) and not qualify(r[new]) for r in g),new_physical_risk=sum(r[old]["status"]=="COMPLETE" and r[new]["status"]!="COMPLETE" for r in g),retained_no_risk=sum(r[old]["status"]=="COMPLETE" and r[new]["status"]=="COMPLETE" for r in g))

def summarize(rows):
    g=groups(rows);allg=list(g.values())
    def subset(a):
        return dict(arms={arm:metric([r[arm] for r in a]) for arm in ARMS},terminal_vs_continuous=pair_metrics(a,"continuous_mpc","terminal_mpc"),terminal_vs_reference=pair_metrics(a,"reference","terminal_mpc"))
    result=subset(allg)
    result["by_command"]={n:subset([v for k,v in g.items() if k[2]==n]) for n in TARGETS if any(k[2]==n for k in g)}
    result["by_domain"]={d:subset([v for k,v in g.items() if k[0]==d]) for d in DOMAINS if any(k[0]==d for k in g)}
    result["by_pose"]={p:subset([v for k,v in g.items() if k[3]==p]) for p in ("mpc_nominal","reference_default")}
    result["total_steps"]=sum(r["steps"] for r in rows);result["total_attempts"]=len(rows)
    result["all_numeric_valid"]=sum(r["numeric_valid"] for r in rows)
    result["all_groups"]=len(g)
    # Strict entire flat battery and zero new physical bad outcomes, no promotion from partial comparison.
    result["all_terminal_qualified"]=all(qualify(v["terminal_mpc"]) for v in allg) and not result["terminal_vs_continuous"]["new_physical_risk"] and not result["terminal_vs_reference"]["new_physical_risk"]
    return result

def audit(path):
    debug=read(path,"contract_debug")
    result={"contract_debug":{"attempts":len(debug),"steps":sum(r["steps"] for r in debug),"numeric_valid":sum(r["numeric_valid"] for r in debug),"scope":"discarded pilot with reversed reference linear/angular features, not a valid method comparison"}}
    for split in ("smoke","validation","test"):
        rows=read(path,split)
        if rows:result[split]=summarize(rows)
    result["qualified_for_course"]=bool("validation" in result and "test" in result and result["validation"]["all_terminal_qualified"] and result["test"]["all_terminal_qualified"])
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--out",type=Path);a=p.parse_args()
    result=audit(a.path)
    if a.out:a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    else:print(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
