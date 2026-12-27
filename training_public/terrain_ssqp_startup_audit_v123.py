# SPDX-License-Identifier: Apache-2.0
"""Matched startup factorial and frozen independent qualification reports."""
import argparse,json,lzma
from pathlib import Path
import numpy as np
from training_public.terrain_ssqp_common_audit_v120 import qualify,metric
from training_public.terrain_ssqp_common_v118 import schedule,packhash
from training_public.terrain_ssqp_startup_v121 import ARMS

PHASES=((0.,.6),(.6,1.3),(1.3,2.9),(2.9,3.12),(3.12,3.601))

def read(path,split):
    return [r for p in sorted(path.glob(f"{split}_*.json.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]

def groups(rows):
    out={}
    kinds=set(r["variant"] for r in rows)
    for r in rows:
        key=(r["domain"],r["seed"],r["name"],r["contract"]["initial_pose"])
        if r["variant"] in out.setdefault(key,{}):raise ValueError("duplicate")
        out[key][r["variant"]]=r
    for a in out.values():
        assert set(a)==kinds
        old=a["old"]
        for v,r in a.items():
            assert r["contract"]==old["contract"]
            assert r["contract"]["command_sha"]==packhash(schedule(r["name"]))
            assert ARMS[v]==r["options"]
            assert qualify(r)==r["qualified"]
            assert r["max_applied_Nm"]<=23.5+1e-10
    return out

def audit_variant(rr):
    m=metric(rr)
    missing=[s for r in rr for s in r["solves"] if s["max_iter_reached"] and not s["loose_success"]]
    m["flags_by_phase"]=[sum(lo<=s["step"]*.002<hi for s in missing) for lo,hi in PHASES]
    m["max_flags_per_run"]=max(r["nonconverged"] for r in rr)
    m["early_support_four_median"]=float(np.median([np.mean([x["support"]==4 for x in r["rows"] if x["time"]<.6]) for r in rr]))
    m["terminal_flags_failures"]=sum(r["nonconverged"]>15 for r in rr)
    return m

def pairs(g,v):
    a=list(g.values())
    return dict(n=len(a),old_pass=sum(qualify(x["old"]) for x in a),new_pass=sum(qualify(x[v]) for x in a),kept=sum(qualify(x["old"]) and qualify(x[v]) for x in a),gained=sum(not qualify(x["old"]) and qualify(x[v]) for x in a),lost=sum(qualify(x["old"]) and not qualify(x[v]) for x in a),new_physical_risk=sum(x["old"]["status"]=="COMPLETE" and x[v]["status"]!="COMPLETE" for x in a),old_flags=sum(x["old"]["nonconverged"] for x in a),new_flags=sum(x[v]["nonconverged"] for x in a))

def summarize(rows):
    g=groups(rows);variants=list(next(iter(g.values())))
    out=dict(n=len(rows),steps=sum(r["steps"] for r in rows),valid=sum(r["numeric_valid"] for r in rows),groups=len(g),metrics={v:audit_variant([x[v] for x in g.values()]) for v in variants},comparisons={v:pairs(g,v) for v in variants if v!="old"})
    out["by_pose"]={p:{v:audit_variant([x[v] for k,x in g.items() if k[3]==p]) for v in variants} for p in {k[3] for k in g}}
    return out

def choose(summary):
    # Design-only selection: strictly more qualification and no lost
    # qualification or new physical risk; ties favor fewer solver flags
    # then fewer structural changes. Otherwise independently test the
    # official fixed three-iteration alternative, not a guard relaxation.
    eligible=[v for v,p in summary["comparisons"].items() if p["gained"]>0 and p["lost"]==0 and p["new_physical_risk"]==0]
    return max(eligible,key=lambda v:(summary["comparisons"][v]["gained"],-summary["comparisons"][v]["new_flags"],-int(v=="both"),v)) if eligible else "three"

def main():
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--out",type=Path);a=p.parse_args()
    result={s:summarize(rows) for s in ("design","validation","test","timing") if (rows:=read(a.path,s))}
    if "design" in result:result["selected"]=choose(result["design"])
    if "validation" in result and "test" in result:
        v=result["selected"]
        result["flat_qualified"]=all(result[s]["metrics"][v]["qualified"]==result[s]["groups"] and result[s]["comparisons"][v]["lost"]==0 and result[s]["comparisons"][v]["new_physical_risk"]==0 for s in ("validation","test"))
    if a.out:a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    else:print(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
