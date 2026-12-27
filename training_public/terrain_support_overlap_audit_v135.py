# SPDX-License-Identifier: Apache-2.0
"""Read-only achieved versus planned support and local collision margins."""
import argparse,json,lzma
from collections import Counter
from pathlib import Path
from statistics import median
from training_public.terrain_support_overlap_v133 import BOUNDARY,DELAY
from training_public.terrain_leg_clearance_v130 import RESERVE

def read(p,split):
    return [r for f in sorted(p.glob(split+"_*.json.xz")) for r in json.loads(lzma.decompress(f.read_bytes()))]

def metrics(r):
    trace=r["geometry_trace"];q=r.get("overlap_receipts",[])
    end=next((x for x in q if x["actual_release"] is not None),None)
    # Last incoming pair = FL (floor), RR (strip top). At least 3
    # successive actual load samples >1 N, not a planned contact label.
    consecutive=0;first=None
    for x in trace:
        if x["stage"]<BOUNDARY:continue
        consecutive=consecutive+1 if x["ground_loads"][0]>1. and x["top_loads"][3]>1. else 0
        if consecutive>=3 and first is None:first=x["step"]
    wait=[x for x in trace if BOUNDARY<=x["stage"]<BOUNDARY+DELAY]
    both=sum(all(x["ground_loads"][j]+x["top_loads"][j]>1. for j in (1,2)) for x in wait)
    any_support=sum(any(x["ground_loads"][j]+x["top_loads"][j]>1. for j in (1,2)) for x in wait)
    a=min(x["min_nonfoot_m"] for x in trace);b=min(x["min_foot_m"] for x in trace)
    return dict(nonfoot_min=a,foot_min=b,whole_margin=min(a,b),first_confirmed_step=first,
                actual_release_step=end["actual_release"]*12 if end else None,
                release_support=bool(end and end["support"]),release_clearance=bool(end and end["clearance"]),
                strict_margin=bool(r["qualified"] and min(a,b)>=RESERVE),
                strict_confirm_margin=bool(r["qualified"] and min(a,b)>=RESERVE and end and end["support"] and end["clearance"]),
                outgoing_both_loaded=both,outgoing_any_loaded=any_support,overlap_samples=len(wait),sample_positions=len(trace),distance_queries=sum(len(x["distances"]) for x in trace),
                peak_nonfoot_N=r["peak_nonfoot_N"])

def audit(p):
    out={}
    for split in ("design","validation","test"):
        rr=read(p,split)
        if not rr:continue
        groups={}
        for r in rr:
            key=(r["domain"],r["seed"],r["pose"])
            groups.setdefault(key,[]).append(r)
        for group in groups.values():
            assert len({json.dumps(r["contract"],sort_keys=True) for r in group})==1
            assert len(set(r["variant"] for r in group))==len(group)
        result=dict(n=len(rr),steps=sum(r["steps"] for r in rr),numeric_valid=sum(r["numeric_valid"] for r in rr),matched=len(groups),variants={})
        for v in sorted(set(r["variant"] for r in rr)):
            a=[r for r in rr if r["variant"]==v];m=[metrics(r) for r in a]
            result["variants"][v]=dict(n=len(a),steps=sum(r["steps"] for r in a),strict=sum(r["qualified"] for r in a),
                statuses=dict(Counter(r["status"] for r in a)),strict_margin=sum(x["strict_margin"] for x in m),
                strict_confirm_margin=sum(x["strict_confirm_margin"] for x in m),confirmed_at_release=sum(x["release_support"] for x in m),
                clearance_at_release=sum(x["release_clearance"] for x in m),
                nonfoot_min_each=[x["nonfoot_min"] for x in m],foot_min_each=[x["foot_min"] for x in m],
                whole_margin_median=median(x["whole_margin"] for x in m),
                first_confirmed_step=[x["first_confirmed_step"] for x in m],release_step=[x["actual_release_step"] for x in m],
                outgoing_both_loaded=sum(x["outgoing_both_loaded"] for x in m),outgoing_any_loaded=sum(x["outgoing_any_loaded"] for x in m),overlap_samples=sum(x["overlap_samples"] for x in m),sample_positions=sum(x["sample_positions"] for x in m),distance_queries=sum(x["distance_queries"] for x in m),
                peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),flags=sum(r["nonconverged"] for r in a),solves=sum(r["known_convergence"] for r in a),
                rear_final_min=min((min(q["body_lo"][0] for q in r["rows"] if q["time"]>=6.48) for r in a if r["status"]=="COMPLETE"),default=None),
                terminal_speed_median=median([r["terminal_peak_speed"] for r in a if r["terminal_peak_speed"] is not None]) if any(r["terminal_peak_speed"] is not None for r in a) else None)
        out[split]=result
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("evidence",type=Path);a=p.parse_args()
    report=audit(a.evidence);(a.evidence/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    for k,v in report.items():
        print(k,v["n"],v["steps"],v["numeric_valid"],v["matched"])
        for name,r in v["variants"].items():
            print(name,{k:r[k] for k in ("strict","strict_margin","strict_confirm_margin","confirmed_at_release","whole_margin_median","flags","solves","rear_final_min","peak_nonfoot_N","sample_positions","distance_queries")})
if __name__=="__main__":main()
