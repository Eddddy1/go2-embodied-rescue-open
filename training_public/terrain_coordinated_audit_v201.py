# SPDX-License-Identifier: Apache-2.0
"""Independent actual measurements and global wait-budget audit."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_coordinated_physics_audit_v201 import audit_physics
from training_public.terrain_support_scheduler_v199 import LEGS,MAX_REALIZED_DWELLS,RESERVE_LEAD,archive_row,stable_on_plan,reserve_grade,wait_grade,risk_grade
from training_public.terrain_ssqp_flat_v115 import STAGE

def unpack(p):return json.loads(lzma.decompress(p.read_bytes()))
def audit_one(p,r):
    q=audit_physics(p,r)
    q["realized_waits"]=len(q["wait"]);q["remaining_budget"]=None;q["budget_depleted_nonreserved_events"]=[]
    if r["variant"] not in ("coordinated","late_risk"):return q
    a=np.load(p/r["all_leg_trace_file"]);plans={x["stage"]:x for x in r["all_leg_trace_meta"]["plans"]};cx,cy,hx,hy,h=r["contract"]["strip"]
    args=(cx-hx,cx+hx,h,r["contract"]["erosion_m"])
    events=r["coordinated_events"];native=r["coordinated_native"]
    reserve=[x for x in events if x["kind"]=="reserve"];wait=[x for x in events if x["kind"]=="wait"];released=[x for x in events if x["kind"]=="release"]
    def tail(rows):return [archive_row(a,plans,x["step"]) for x in rows]
    for g in reserve:
        b=g["boundary"];actual=tail(g["tail"]);assert actual==g["tail"]
        previous=[x for x in q["decisions"] if x["boundary"]<b]
        prev=max(previous,key=lambda x:x["boundary"]) if previous else None
        prev_release=None if prev is None else prev["actual_release"]
        assert prev_release==g["previous_actual_release"]
        if prev is not None:assert prev_release is not None and prev_release<=g["stage"]
        realized=sum(x["stage"]<=g["stage"] for x in wait);remaining=MAX_REALIZED_DWELLS-realized
        assert g["remaining"]==remaining
        if g["policy"]=="early_reserve":
            assert b-RESERVE_LEAD<=g["stage"]<b
            grade=reserve_grade(actual,g["incoming"],h,True,remaining)
        else:
            assert g["policy"]=="late_risk" and g["stage"]==b+4
            old=next(x for x in r["overlap_receipts"] if x["boundary"]==b and x["stage"]==b+4)
            targets={n:plans[b-1]["swing_targets"][n][1] for n in g["incoming"]}
            assert targets==g["targets"] and not old["support"]
            grade=risk_grade(actual,g["incoming"],old["streak"],targets,old["certified_clearance"],*args,remaining)
        assert grade==g["grade"] and grade["admitted"]
    for i,g in enumerate(wait):
        b=g["boundary"];assert g["stage"]==b+5 and g["realized_waits"]==i+1
        assert g["remaining"]==MAX_REALIZED_DWELLS-i-1 and any(x["boundary"]==b for x in reserve)
        old=next(x for x in r["overlap_receipts"] if x["boundary"]==b and x["stage"]==b+5)
        actual=tail(g["tail"]);assert actual==g["tail"] and not old["support"]
        targets={n:plans[b-1]["swing_targets"][n][1] for n in g["incoming"]};assert targets==g["targets"]
        grade=wait_grade(actual,g["incoming"],old["streak"],targets,old["certified_clearance"],*args,MAX_REALIZED_DWELLS-i)
        assert grade==g["grade"] and grade["admitted"]
    assert len(wait)==r["realized_waits"]<=MAX_REALIZED_DWELLS
    for n in native:
        row=archive_row(a,plans,n["step"]);assert all(n[k]==v for k,v in row.items())
        assert n["stable_other"]==stable_on_plan(row,[x for x in LEGS if x!=n["missing"]],h)
    for g in released:
        d=next(x for x in q["decisions"] if x["boundary"]==g["boundary"])
        assert d["actual_release"]==g["stage"] and d["used_dwell"]==g["used_dwell"]
        if g["used_dwell"]:
            rows=[x for x in native if x["boundary"]==g["boundary"]]
            assert len(rows)==12 and all(x["stable_other"] for x in rows)
            assert [x["step"] for x in rows]==list(range((g["boundary"]+5)*12+1,(g["boundary"]+6)*12+1))
            assert d["streak"][g["missing"]]>=3
    q.update(reserve=reserve,wait=wait,released=released,dwell_samples=len(native),stable_dwell_samples=sum(x["stable_other"] for x in native),
       realized_waits=len(wait),remaining_budget=MAX_REALIZED_DWELLS-len(wait),
       budget_depleted_nonreserved_events=sorted({x["boundary"] for x in r["overlap_receipts"] if x.get("remaining")==0 and not x.get("coordinated_reserved")}))
    return q
def p95(x):return float(np.percentile(x,95)) if x else None
def summarize(rows):
    a={}
    for mode in sorted({r["variant"] for r in rows}):
        group=[r for r in rows if r["variant"]==mode];decisions=[x for r in group for x in r["decisions"]];m=[x for r in group for x in r["mpc_seconds"]]
        a[mode]=dict(n=len(group),strict=sum(r["qualified"] for r in group),numeric_valid=sum(r["numeric_valid"] for r in group),
            status=dict(Counter(r["status"] for r in group)),steps=sum(r["steps"] for r in group),settled=sum(r["settled"] for r in group),rear_final=sum(r["rear_final"] for r in group),
            peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in group),peak_applied_Nm=max(r["peak_applied_Nm"] for r in group),
            side_steps=np.sum([r["side_steps"] for r in group],axis=0).tolist(),flags=sum(r["flags"] for r in group),solves=sum(r["solves"] for r in group),
            reached_by_leg={n:sum(n in x["crossing"] for x in decisions) for n in LEGS},
            actual_release_by_leg={n:sum(x["actual_release"] is not None for x in decisions if n in x["crossing"]) for n in LEGS},
            support_by_leg={n:sum(x["actual_support"] for x in decisions if n in x["crossing"]) for n in LEGS},
            clearance_by_leg={n:sum(x["clearance"] for x in decisions if n in x["crossing"]) for n in LEGS},
            streaks_by_leg={n:[x["streak"].get(n) for x in decisions if n in x["crossing"]] for n in LEGS},
            actual_all_four=sum(len(r["decisions"])==4 and all(x["actual_release"] is not None and x["actual_support"] and x["clearance"] for x in r["decisions"]) for r in group),
            reserve=sum(len(r["reserve"]) for r in group),wait=sum(len(r["wait"]) for r in group),
            used_dwell_releases=sum(sum(x["used_dwell"] for x in r["released"]) for r in group),
            native_dwell_samples=sum(r["dwell_samples"] for r in group),stable_dwell_samples=sum(r["stable_dwell_samples"] for r in group),
            waits_per_run=[r["realized_waits"] for r in group],remaining_budget_per_run=[r["remaining_budget"] for r in group],
            later_nonreserved_events_after_depletion=sum(len(r["budget_depleted_nonreserved_events"]) for r in group),
            root_x_median=float(np.median([r["root_x_last"] for r in group])),rear_x_median=float(np.median([r["rear_x_last"] for r in group])),
            mpc_p95_seconds=p95(m),mpc_overrun=sum(x>STAGE for x in m),
            actual_proof_queries=sum(r["actual_proof_queries"] for r in group),actual_proof_queries_full=sum(r["actual_proof_queries_full"] for r in group),
            ordinary_queries=sum(r["query_count"] for r in group))
    pairs=[]
    for seed,pose in sorted(set((r["seed"],r["pose"]) for r in rows)):
        old=next((r for r in rows if r["seed"]==seed and r["pose"]==pose and r["variant"]=="prior_dwell"),None)
        if old is None:continue
        for new in [r for r in rows if r["seed"]==seed and r["pose"]==pose and r["variant"] in ("coordinated","late_risk")]:
            assert old["contract"]==new["contract"]
            pairs.append(dict(seed=seed,pose=pose,domain=old["domain"],candidate=new["variant"],prior_strict=old["qualified"],new_strict=new["qualified"],
                prior_released=[x["crossing"] for x in old["decisions"] if x["actual_release"] is not None],
                new_released=[x["crossing"] for x in new["decisions"] if x["actual_release"] is not None],
                prior_side=old["side_steps"],new_side=new["side_steps"],prior_nonfoot_N=old["peak_nonfoot_N"],new_nonfoot_N=new["peak_nonfoot_N"],
                root_x_delta=new["root_x_last"]-old["root_x_last"],rawsha_equal=old["rawsha"]==new["rawsha"]))
    return dict(attempts=len(rows),native_steps=sum(r["steps"] for r in rows),numeric_valid=sum(r["numeric_valid"] for r in rows),
        total_proof_queries=sum(r["actual_proof_queries"] for r in rows),total_full_proof_queries=sum(r["actual_proof_queries_full"] for r in rows),
        contact_clone_forwards=sum(r["contact_clone_forwards"] for r in rows),contact_clone_distance_queries=sum(r["contact_clone_distance_queries"] for r in rows),
        max_proof_recompute_error_m=max(r["max_recompute_err_m"] for r in rows),variants=a,paired=pairs,rows=rows)
def main():
    p=argparse.ArgumentParser();p.add_argument("dirs",type=Path,nargs="+");a=p.parse_args()
    for d in a.dirs:
        rows=[audit_one(d,unpack(f)) for f in sorted(d.glob("*.json.xz"))]
        summary=summarize(rows);(d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        print(d,json.dumps({k:v for k,v in summary.items() if k!="rows"},indent=2),flush=True)
if __name__=="__main__":main()
