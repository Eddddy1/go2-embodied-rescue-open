# SPDX-License-Identifier: Apache-2.0
"""Offline receipts for native navigation diagnosis and matched recovery comparison."""
import argparse,gzip,json,math
from pathlib import Path
from collections import Counter
import numpy as np
def read(path):return json.loads(gzip.open(path,"rt").read())
def summarize(rows):
    out={}
    for mode in sorted(set(r["mode"] for r in rows)):
        data=[r for r in rows if r["mode"]==mode];n=len(data);failed=[r for r in data if r["status"]=="TIMEOUT"]
        eligible=[r for r in data if r["diagnosis"]["oracle_start_path_m"] is not None]
        unsafe=[r for r in data if r["status"] in ("FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS")]
        out[mode]=dict(n=n,success=sum(r["status"]=="REACHED" for r in data),unsafe=len(unsafe),status=dict(Counter(r["status"] for r in data)),
            numeric_valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in data),
            native_steps=sum(r["physics"]["native_steps"] for r in data),oracle_start_feasible=len(eligible),
            oracle_feasible_timeout=sum(r["status"]=="TIMEOUT" for r in eligible),
            families={f:dict(n=sum(r["scene_family"]==f for r in data),success=sum(r["scene_family"]==f and r["status"]=="REACHED" for r in data),
                unsafe=sum(r["scene_family"]==f and r["status"] in ("FALL","OBSTACLE_CONTACT","OUT_OF_BOUNDS") for r in data)) for f in sorted(set(r["scene_family"] for r in data))},
            last50_timeout_reasons=dict(sum((Counter(r["diagnosis"]["last50_reasons"]) for r in failed),Counter())),
            timeout_seeds=[r["layout_seed"] for r in failed],
            forward_guard_violations=sum(r["diagnosis"]["forward_guard_violations"] for r in data),
            recovery_triggered=sum(any(e.get("event")=="start" for e in r["recovery_events"]) for r in data),
            recovery_starts=sum(sum(e.get("event")=="start" for e in r["recovery_events"]) for r in data),
            recovery_completed=sum(sum(e.get("event")=="finish" and e.get("why")=="reached_subgoal" for e in r["recovery_events"]) for r in data))
        plans=[p for r in data for p in r.get("heading_plans",[])];valid=[p for p in plans if p["baseline_cost"] is not None and p["candidate_cost"] is not None]
        out[mode]["heading_plans"]=dict(n=len(plans),matched_cost_comparisons=len(valid),candidate_no_path=sum(p["candidate_path_cells"]==0 for p in plans),
            objective_lower=sum(p["candidate_cost"]["estimated_objective_m"]<p["baseline_cost"]["estimated_objective_m"]-1e-9 for p in valid),
            objective_worse=sum(p["candidate_cost"]["estimated_objective_m"]>p["baseline_cost"]["estimated_objective_m"]+1e-9 for p in valid),
            turn_lower=sum(p["candidate_cost"]["turn_rad"]<p["baseline_cost"]["turn_rad"]-1e-9 for p in valid),
            turn_higher=sum(p["candidate_cost"]["turn_rad"]>p["baseline_cost"]["turn_rad"]+1e-9 for p in valid),
            expanded_median=float(np.median([p["expanded"] for p in plans])) if plans else None,
            expanded_max=max((p["expanded"] for p in plans),default=0))
    return out
def paired(a,b):
    by={r["layout_seed"]:r for r in a}
    rec=[]
    for y in b:
        x=by[y["layout_seed"]];success=x["status"]=="REACHED";new=y["status"]=="REACHED"
        rec.append(dict(seed=y["layout_seed"],family=y["scene_family"],baseline=x["status"],candidate=y["status"],
            gained=new and not success,lost=success and not new,trace_equal=x["trace"]==y["trace"],
            candidate_started=bool(y.get("heading_plans")) or any(e.get("event")=="start" for e in y["recovery_events"]),recovery_events=y["recovery_events"],heading_plan_count=len(y.get("heading_plans",[])),
            baseline_goal_error_m=x["goal_error_m"],candidate_goal_error_m=y["goal_error_m"],
            baseline_native_steps=x["physics"]["native_steps"],candidate_native_steps=y["physics"]["native_steps"],
            baseline_turn_ticks=x["diagnosis"]["all_reasons"].get("turn",0)+x["diagnosis"]["all_reasons"].get("align_turn",0),candidate_turn_ticks=y["diagnosis"]["all_reasons"].get("turn",0)+y["diagnosis"]["all_reasons"].get("align_turn",0)))
    return dict(n=len(rec),gain=sum(x["gained"] for x in rec),loss=sum(x["lost"] for x in rec),retained=sum(x["baseline"]==x["candidate"]=="REACHED" for x in rec),
        no_trigger_trace_equal=sum(not x["candidate_started"] and x["trace_equal"] for x in rec),no_trigger_count=sum(not x["candidate_started"] for x in rec),
        candidate_start_count=sum(x["candidate_started"] for x in rec),per_scene=rec)
def analyze(path):
    diagnostic=read(path/"diagnostic_rows.json.gz");development=read(path/"development_rows.json.gz");test=read(path/"test_rows.json.gz")
    td=[r for r in test if r["mode"]=="baseline"];tc=[r for r in test if r["mode"]=="candidate"]
    rows=diagnostic+development+test
    return dict(diagnostic=summarize(diagnostic),development=summarize(development),test=summarize(test),development_pairs=paired(diagnostic,development),test_pairs=paired(td,tc),
       actual_attempts=len(rows),native_steps=sum(r["physics"]["native_steps"] for r in rows),numeric_valid=sum(r["physics"]["numeric_valid"] and not any(r["physics"]["warnings"]) for r in rows),
       original_goal_unchanged=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);a=p.parse_args()
    q=analyze(a.path);(a.path/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
    print(json.dumps({k:v for k,v in q.items() if k not in ("development_pairs","test_pairs")},indent=2))
    print("pairs",{k:v for k,v in q["test_pairs"].items() if k!="per_scene"})
