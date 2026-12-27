# SPDX-License-Identifier: Apache-2.0
"""Independent continuity pilot: unchanged original and phase-specific gates."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
from training_public.terrain_all_leg_receipts_v139 import analyze
from training_public.terrain_contact_sync_audit_v142 import top_contacts
from training_public.terrain_leg_clearance_v130 import RESERVE

def read(p,split):
    return [json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob(split+"_*.json.xz"))]

def phase_ok(r):
    return bool(r["qualified"] and len(r["events"])==4 and all(e["actual_confirmed_at_release"] and all(
        l["nonfoot_min"]>=RESERVE and l["exact_foot_edge_min"] is not None and l["exact_foot_edge_min"]>=RESERVE and
        (l["exact_foot_early_no_top_min"] is None or l["exact_foot_early_no_top_min"]>=0) and not l["side_loaded"]
        for l in e["legs"]) for e in r["events"]))

def full_ok(r):
    return bool(r["qualified"] and len(r["events"])==4 and all(e["actual_confirmed_at_release"] and all(
        l["nonfoot_min"]>=RESERVE and l["foot_min_non_top"] is not None and l["foot_min_non_top"]>=RESERVE and
        not l["side_loaded"] for l in e["legs"]) for e in r["events"]))

def audit(p):
    out={}
    for split in ("design","validation"):
        rr=read(p,split)
        if not rr:continue
        groups={}
        for r in rr:groups.setdefault((r["domain"],r["seed"],r["pose"]),[]).append(r)
        for g in groups.values():assert len({json.dumps(r["contract"],sort_keys=True) for r in g})==1
        aa=[]
        for r in rr:
            z=analyze(p,r)
            low=[x for x in r["contact_sync"] if x["post"]["exact"]<0 and sum(max(0.,c["force"][0]) for c in top_contacts(x["actual_evaluation_contacts"]))<=0]
            z.update(phase_joint=phase_ok(z),full_conservative_joint=full_ok(z),sync_samples=len(r["contact_sync"]),
                     negzero_count=len(low),negzero_all_top_manifold=all(top_contacts(x["actual_evaluation_contacts"]) and top_contacts(x["post"]["contacts"]) for x in low),
                     negzero_post_exact_min=min((x["post"]["exact"] for x in low),default=None),
                     negzero_opening_all=all(x["post"]["exact"]>x["pre"]["exact"] for x in low),
                     peak_nonfoot_N=r["peak_nonfoot_N"],flags=r["nonconverged"],solves=r["known_convergence"])
            aa.append(z)
        result=dict(n=len(rr),steps=sum(r["steps"] for r in rr),numeric_valid=sum(r["numeric_valid"] for r in rr),
                    queries=sum(z["queries"] for z in aa),matched=len(groups),rows=aa,variants={})
        for v in sorted({r["variant"] for r in aa}):
            a=[r for r in aa if r["variant"]==v];events=[e for r in a for e in r["events"]]
            result["variants"][v]=dict(n=len(a),strict=sum(r["qualified"] for r in a),phase_joint=sum(r["phase_joint"] for r in a),
              old_conservative_joint=sum(r["full_conservative_joint"] for r in a),status=dict(Counter(r["status"] for r in a)),
              actual_confirmed=sum(e["actual_confirmed_at_release"] for e in events),events=len(events),
              negzero_count=sum(r["negzero_count"] for r in a),sync_samples=sum(r["sync_samples"] for r in a),
              flags=sum(r["flags"] for r in a),solves=sum(r["solves"] for r in a))
        out[split]=result
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);a=ap.parse_args()
    q=audit(a.evidence);(a.evidence/"continuity_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for s,v in q.items():
        print(s,v["n"],v["steps"],v["queries"],v["matched"])
        for n,r in v["variants"].items():print(n,r)
        for z in v["rows"]:
            print(z["seed"],z["pose"],z["variant"],z["qualified"],z["phase_joint"],
                [(e["boundary"],e["release"],e["actual_confirmed_at_release"],[(l["leg"],l["exact_foot_edge_min"],l["exact_foot_early_no_top_min"]) for l in e["legs"]]) for e in z["events"]])
if __name__=="__main__":main()
