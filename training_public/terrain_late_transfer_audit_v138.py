# SPDX-License-Identifier: Apache-2.0
"""Matched actual native support release and clearance ledger."""
import argparse,json,lzma
from collections import Counter
from pathlib import Path
from statistics import median
from training_public.terrain_late_transfer_v136 import BOUNDARY,TOUCHDOWN,DEADLINE,TRACE_END
from training_public.terrain_leg_clearance_v130 import RESERVE

def read(p,split):
    return [r for f in sorted(p.glob(split+"_*.json.xz")) for r in json.loads(lzma.decompress(f.read_bytes()))]

def metrics(r):
    trace=r["geometry_trace"];q=r.get("overlap_receipts",[])
    if not trace:
        assert not r["qualified"],"qualified result lacks required geometry trace"
        return dict(whole_margin=None,original_margin=None,pre_margin=None,post_margin=None,
                    strict_margin=False,strict_confirm_margin=False,actual_confirmed=False,
                    release_step=None,first_confirmed_step=None,release_clearance=False,
                    common_loaded=0,common_samples=0,own_loaded=0,own_samples=0,positions=0,queries=0,
                    min_nonfoot=None,min_foot=None)
    end=next((x for x in q if x["actual_release"] is not None),None)
    first=None;streak=0
    for x in trace:
        if x["stage"]<BOUNDARY:continue
        streak=streak+1 if x["ground_loads"][0]>1 and x["top_loads"][3]>1 else 0
        if streak>=3 and first is None:first=x["step"]
    release_step=end["actual_release"]*12 if end else None
    at_release=[x for x in trace if release_step is not None and release_step-2<=x["step"]<=release_step]
    actual_confirmed=len(at_release)==3 and all(x["ground_loads"][0]>1 and x["top_loads"][3]>1 for x in at_release)
    if end:assert actual_confirmed==end["support"],(r["variant"],r["seed"],at_release,end)
    whole=lambda x:min(x["min_nonfoot_m"],x["min_foot_m"])
    margin=min(whole(x) for x in trace)
    original_margin=min((whole(x) for x in trace if x["stage"]<=176),default=None)
    pre_margin=min((whole(x) for x in trace if release_step is not None and x["step"]<=release_step),default=None)
    post_margin=min((whole(x) for x in trace if release_step is not None and x["step"]>release_step),default=None)
    # Count actual outgoing support in common initial overlap and during the
    # controller's own planned extended bridge separately.
    common=[x for x in trace if BOUNDARY<=x["stage"]<TOUCHDOWN]
    own=[x for x in trace if BOUNDARY<=x["stage"]<(end["actual_release"] if end else DEADLINE)]
    count=lambda a:sum(all(x["ground_loads"][j]+x["top_loads"][j]>1 for j in (1,2)) for x in a)
    return dict(whole_margin=margin,original_margin=original_margin,pre_margin=pre_margin,post_margin=post_margin,
                strict_margin=bool(r["qualified"] and margin>=RESERVE),strict_confirm_margin=bool(r["qualified"] and margin>=RESERVE and actual_confirmed and end and end["clearance"]),
                actual_confirmed=actual_confirmed,release_step=release_step,first_confirmed_step=first,
                release_clearance=bool(end and end["clearance"]),common_loaded=count(common),common_samples=len(common),
                own_loaded=count(own),own_samples=len(own),positions=len(trace),queries=sum(len(x["distances"]) for x in trace),
                min_nonfoot=min(x["min_nonfoot_m"] for x in trace),min_foot=min(x["min_foot_m"] for x in trace))

def audit(p):
    out={}
    for split in ("design","validation","test","stress"):
        rr=read(p,split)
        if not rr:continue
        groups={}
        for r in rr:groups.setdefault((r["domain"],r["seed"],r["pose"]),[]).append(r)
        for group in groups.values():
            assert len({json.dumps(r["contract"],sort_keys=True) for r in group})==1
            assert len({r["variant"] for r in group})==len(group)
        result=dict(n=len(rr),steps=sum(r["steps"] for r in rr),numeric_valid=sum(r["numeric_valid"] for r in rr),matched=len(groups),variants={})
        for v in sorted({r["variant"] for r in rr}):
            a=[r for r in rr if r["variant"]==v];m=[metrics(r) for r in a]
            result["variants"][v]=dict(n=len(a),steps=sum(r["steps"] for r in a),strict=sum(r["qualified"] for r in a),statuses=dict(Counter(r["status"] for r in a)),
                **{k:sum(x[k] for x in m) for k in ("strict_margin","strict_confirm_margin","actual_confirmed","release_clearance","common_loaded","common_samples","own_loaded","own_samples","positions","queries")},
                **{k:[x[k] for x in m] for k in ("whole_margin","original_margin","pre_margin","post_margin","release_step","first_confirmed_step","min_nonfoot","min_foot")},
                whole_margin_median=median(x["whole_margin"] for x in m if x["whole_margin"] is not None) if any(x["whole_margin"] is not None for x in m) else None,peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in a),
                flags=sum(r["nonconverged"] for r in a),solves=sum(r["known_convergence"] for r in a),
                rear_final_min=min((min(q["body_lo"][0] for q in r["rows"] if q["time"]>=6.48) for r in a if r["status"]=="COMPLETE"),default=None),
                terminal_speed_median=median([r["terminal_peak_speed"] for r in a if r["terminal_peak_speed"] is not None]) if any(r["terminal_peak_speed"] is not None for r in a) else None)
        out[split]=result
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);a=ap.parse_args()
    q=audit(a.evidence);(a.evidence/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for s,v in q.items():
        print(s,v["n"],v["steps"],v["numeric_valid"],v["matched"])
        for n,r in v["variants"].items():
            print(n,{k:r[k] for k in ("strict","strict_margin","strict_confirm_margin","actual_confirmed","whole_margin_median","flags","solves","rear_final_min","peak_nonfoot_N","positions","queries")})
if __name__=="__main__":main()
