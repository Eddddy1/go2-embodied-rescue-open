# SPDX-License-Identifier: Apache-2.0
"""Recompute static path feasibility, live qualification and actual clearance receipts."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_leg_candidate_v131 import choose,captures
from training_public.terrain_ssqp_strip_audit_v129 import qualify
from training_public.terrain_ssqp_common_v118 import packhash
from training_public.terrain_leg_clearance_v130 import LANDINGS,RESERVE,PHASES

def read(p,s):
    return [r for f in sorted(p.glob(s+"_*.json.xz")) for r in json.loads(lzma.decompress(f.read_bytes()))]

def group(rows):
    gg={}
    for r in rows:
        key=(r["domain"],r["seed"],r["pose"]);v=r["variant"]
        assert v not in gg.setdefault(key,{})
        gg[key][v]=r
    for g in gg.values():
        assert "old" in g and "clearance" in g
        for r in g.values():
            assert r["contract"]==g["old"]["contract"]
            assert qualify(r)==r["qualified"]
            assert r["peak_applied_Nm"]<=23.5+1e-10
    return gg

def metrics(rr):
    def med(a):return float(np.median(a)) if a else None
    a=[r for r in rr if r.get("admissions")]
    return dict(n=len(rr),steps=sum(r["steps"] for r in rr),valid=sum(r["numeric_valid"] for r in rr),strict=sum(qualify(r) for r in rr),rear_final=sum(r["rear_final"] for r in rr),settled=sum(r["settled"] for r in rr),statuses=dict(Counter(r["status"] for r in rr)),
                peak_nonfoot_median_N=med([r["peak_nonfoot_N"] for r in rr]),peak_nonfoot_max_N=max(r["peak_nonfoot_N"] for r in rr),
                root_last_median_m=med([r["rows"][-1]["x"] for r in rr]),rear_last_median_m=med([r["rows"][-1]["body_lo"][0] for r in rr]),
                terminal_peak_speed_median=med([r["terminal_peak_speed"] for r in rr if r["terminal_peak_speed"] is not None]),peak_slip_proxy_median_mps=med([r["peak_foot_slip_mps"] for r in rr]),
                flags=sum(r["nonconverged"] for r in rr),solves=sum(len(r["solves"]) for r in rr),top_foot_steps=int(sum(sum(r["top_steps"]) for r in rr)),side_foot_steps=int(sum(sum(r["side_steps"]) for r in rr)),edge_loaded_foot_steps=int(sum(sum(r["edge_loaded_steps"]) for r in rr)),
                guard_receipts=len(a),guard_min_clearance_median=med([r["admissions"][0]["scan"]["min_clearance_m"] for r in a]),guard_first_stage=dict(Counter(str(r["admissions"][0]["stage"]) for r in a)))

def audit(p):
    cap=captures(p)
    for r in cap:
        assert all(packhash(x["integration"])==x["sha"] for x in r["snapshots"])
        assert r["static_scan"]["restored_sha"]==next(x["sha"] for x in r["snapshots"] if x["stage"]==166)
    stat={}
    for x in LANDINGS:
        zz=[next(a for a in r["static_scan"]["samples"] if a["landing_x"]==x) for r in cap]
        stat[str(x)]={v:dict(feasible=sum(z["scan"][v]["feasible"] for z in zz),min_clearance=min(z["scan"][v]["min_strip_m"] for z in zz),max_ik_error=max(z["scan"][v]["max_ik_error_m"] for z in zz),max_segment_joint_rate=max(z["scan"][v]["max_segment_joint_rate_rad_s"] for z in zz)) for v in ("fixed_root","observed_root")}
    raw=[v for r in cap for a in r["static_scan"]["raw_first_scan_summary"] for v in a["scan"].values()]
    corrected=[u for r in cap for a in r["static_scan"]["samples"] for v in a["scan"].values() for u in v["items"]]
    query_count=sum(u["distance_queries"] for u in raw)+sum(u["distance_queries"] for u in corrected)
    forward_count=sum(u["forward_calls"] for u in raw)+sum(u["forward_calls"] for u in corrected)
    raw_zero_positive=sum(g["strip_native_raw"]==0. and g["strip_aabb_lower_bound"]>0. for u in corrected for g in u["geoms"].values())
    out=dict(capture=dict(attempts=len(cap),steps=sum(r["steps"] for r in cap),valid=sum(r["numeric_valid"] for r in cap),snapshots=sum(len(r["snapshots"]) for r in cap),restored_exact=len(cap),static_scan=stat,raw_first_path_samples=len(raw)*PHASES,corrected_path_samples=len(corrected),native_zero_positive_aabb=raw_zero_positive,static_forward_calls=forward_count,static_distance_queries=query_count),selection=choose(cap))
    for s in ("design","test","actual_trace"):
        rows=read(p,s);g=group(rows)
        out[s]=dict(n=len(rows),steps=sum(r["steps"] for r in rows),valid=sum(r["numeric_valid"] for r in rows),groups=len(g),variants={v:metrics([r[v] for r in g.values()]) for v in next(iter(g.values()))},
        gained=sum(qualify(r["clearance"]) and not qualify(r["old"]) for r in g.values()),lost=sum(qualify(r["old"]) and not qualify(r["clearance"]) for r in g.values()))
        admits=[u for r in rows for u in r.get("admissions",[])]
        out[s]["static_admission_samples"]=7*len(admits);out[s]["static_admission_forward_calls"]=sum(u["scan"]["forward_calls"] for u in admits);out[s]["static_admission_distance_queries"]=sum(u["scan"]["distance_queries"] for u in admits)
        if s=="actual_trace":
            out[s]["true_geometry"]={v:dict(samples=sum(len(r["geometry_trace"]) for r in rows if r["variant"]==v),distance_queries=sum(len(z["distances"]) for r in rows if r["variant"]==v for z in r["geometry_trace"]),min_nonfoot_each=[min(z["min_nonfoot_m"] for z in r["geometry_trace"]) for r in rows if r["variant"]==v],min_foot_each=[min(z["min_foot_m"] for z in r["geometry_trace"]) for r in rows if r["variant"]==v]) for v in ("old","clearance")}
    out["ungated_local_qualified"]=out["design"]["variants"]["clearance"]["strict"]==out["design"]["groups"] and out["test"]["variants"]["clearance"]["strict"]==out["test"]["groups"]
    out["closed_loop_guard_qualified"]=out["test"]["variants"]["clearance_guard"]["strict"]==out["test"]["groups"]
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--out",type=Path);a=p.parse_args();q=audit(a.path)
    if a.out:a.out.write_text(json.dumps(q,indent=2,sort_keys=True,allow_nan=False)+"\n")
    else:print(json.dumps(q,indent=2,allow_nan=False))
if __name__=="__main__":main()
