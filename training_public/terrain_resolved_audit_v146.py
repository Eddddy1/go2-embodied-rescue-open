# SPDX-License-Identifier: Apache-2.0
"""Recompute contact-resolved and legacy metrics independently from receipts."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_all_leg_receipts_v139 import analyze,LEGS
from training_public.terrain_leg_archive_v141 import load
from training_public.terrain_event_transfer_v140 import sphere_box_signed
from training_public.terrain_continuity_audit_v144 import phase_ok,full_ok
from training_public.terrain_ssqp_common_v118 import packhash

def read(p,split):
    return [json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob(split+"_*.json.xz"))]

def receipts(p,r):
    q=analyze(p,r);a,raw=load(p,r["all_leg_trace_file"])
    feet=a["feet"];steps=a["steps"];st=(steps-1)//12;loads=a["loads"]
    exact=sphere_box_signed(feet,[1.,0.,.025],[.23,1.2,.025],.022)
    rr=r["contact_resolved"]["rows"];decisions={}
    for x in rr:
        assert packhash(x["pre_integration"])==x["pre_sha"]
        assert packhash(x["post_integration"])==x["post_sha"]
        assert x["accepted"]==all(x["checks"].values())
        key=(x["boundary"],x["leg"],x["step"]);assert key not in decisions
        decisions[key]=x
    all_pass=True;seen=set();pairs=[]
    for e in q["events"]:
        for l in e["legs"]:
            j=LEGS.index(l["leg"].split("_")[0]);b=e["boundary"]
            w=(st>=b-4)&(st<=b+9)&(feet[:,j,0]<1.23-.022)&(loads[:,j,1]<=0.)&(exact[:,j]<0.)
            keys=[(b,l["leg"],int(i)) for i in steps[w]]
            seen.update(keys)
            missing=[k for k in keys if k not in decisions]
            rejected=[k for k in keys if k in decisions and not decisions[k]["accepted"]]
            safe=bool(l["nonfoot_min"]>=.005 and l["exact_foot_edge_min"] is not None and l["exact_foot_edge_min"]>=.005 and not l["side_loaded"] and not missing and not rejected and
                      (not l["leg"].startswith("FL") or (l["foot_min_non_top"] is not None and l["foot_min_non_top"]>=.005)))
            all_pass &= safe and e["actual_confirmed_at_release"]
            pairs.append(dict(boundary=b,leg=l["leg"],unsafe=not safe,negzero=len(keys),accepted=len(keys)-len(missing)-len(rejected),
                              missing=len(missing),rejected=len(rejected)))
    q.update(resolved_joint=bool(r["qualified"] and len(q["events"])==4 and all_pass),literal_joint=phase_ok(q),old_full_joint=full_ok(q),
        pairs=pairs,decisions=len(rr),accepted=sum(x["accepted"] for x in rr),rejected=sum(not x["accepted"] for x in rr),
        extra_decisions=len(set(decisions)-seen),clone_forwards=r["contact_resolved"]["forward_calls"],clone_distances=r["contact_resolved"]["distance_calls"],
        rejected_reasons=dict(Counter(k for x in rr if not x["accepted"] for k,v in x["checks"].items() if not v)),
        peak_nonfoot_N=r["peak_nonfoot_N"],flags=r["nonconverged"],solves=r["known_convergence"])
    return q

def audit(p):
    out={}
    for split in ("design","test"):
        rr=read(p,split)
        if not rr:continue
        groups={}
        for r in rr:groups.setdefault((r["domain"],r["seed"],r["pose"]),[]).append(r)
        for g in groups.values():assert len({json.dumps(r["contract"],sort_keys=True) for r in g})==1
        aa=[receipts(p,r) for r in rr]
        result=dict(n=len(rr),steps=sum(r["steps"] for r in rr),numeric_valid=sum(r["numeric_valid"] for r in rr),queries=sum(z["queries"] for z in aa),matched=len(groups),rows=aa,variants={})
        for v in sorted({r["variant"] for r in aa}):
            z=[r for r in aa if r["variant"]==v];es=[e for r in z for e in r["events"]]
            result["variants"][v]=dict(n=len(z),strict=sum(r["qualified"] for r in z),resolved_joint=sum(r["resolved_joint"] for r in z),literal_joint=sum(r["literal_joint"] for r in z),
               old_full_joint=sum(r["old_full_joint"] for r in z),events=len(es),actual_confirmed=sum(e["actual_confirmed_at_release"] for e in es),
               status=dict(Counter(r["status"] for r in z)),**{k:sum(r[k] for r in z) for k in ("decisions","accepted","rejected","extra_decisions","clone_forwards","clone_distances","flags","solves")})
        out[split]=result
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);a=ap.parse_args()
    q=audit(a.evidence);(a.evidence/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for s,v in q.items():
        print(s,v["n"],v["steps"],v["queries"],v["matched"])
        for n,r in v["variants"].items():print(n,r)
        for r in v["rows"]:print(r["domain"],r["pose"],r["variant"],r["qualified"],r["resolved_joint"],r["literal_joint"],r["decisions"],r["accepted"],r["rejected_reasons"],r["pairs"])
if __name__=="__main__":main()
