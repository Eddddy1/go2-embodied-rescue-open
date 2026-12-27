# SPDX-License-Identifier: Apache-2.0
"""Fixed two vs three SQP iterations with the same v123 contact plan.

Only optimization iteration budget differs; unchanged native plant and
simulation guard. This is not a hardware-real-time demonstration.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from training_public.terrain_ssqp_common_v118 import DOMAINS,TARGETS,run_one,schedule,packhash
from training_public.terrain_ssqp_common_audit_v120 import qualify,metric
from training_public.terrain_ssqp_startup_audit_v123 import audit_variant,pairs

ARMS={"two":dict(warm=True,startup=True,iters=2,residual_audit=True),"three":dict(warm=True,startup=True,iters=3,residual_audit=True)}

def worker(task):
    *base,variant=task
    r=run_one(tuple(base)+(ARMS[variant],))
    r["variant"]=variant
    return r

def tasks(a):
    if a.split=="design":
        groups=[(d,12400+i) for i,d in enumerate(DOMAINS)];commands=("forward","left")
    elif a.split=="validation":
        groups=[(d,12500+i) for i,d in enumerate(DOMAINS)];commands=tuple(TARGETS)
    elif a.split=="timing":
        groups=[("nominal",12580),("combined",12581)];commands=("forward","left")
    else:
        groups=[(d,12600+10*i+j) for i,d in enumerate(DOMAINS) for j in range(2)];commands=tuple(TARGETS)
    poses=("mpc_nominal","reference_default") if a.split!="timing" else ("reference_default",)
    return [(a.upstream.resolve(),a.cache.resolve(),a.reference.resolve(),a.split,d,s,n,"terminal_mpc",p,v) for d,s in groups for p in poses for n in commands for v in ARMS]

def read(path,split):
    return [r for p in sorted(path.glob(f"{split}_*.json.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]

def groups(rows):
    g={}
    for r in rows:
        key=(r["domain"],r["seed"],r["name"],r["contract"]["initial_pose"])
        if r["variant"] in g.setdefault(key,{}):raise ValueError("duplicate")
        g[key][r["variant"]]=r
    for a in g.values():
        assert set(a)==set(ARMS)
        assert a["two"]["contract"]==a["three"]["contract"]
        for v,r in a.items():
            assert r["options"]==ARMS[v]
            assert qualify(r)==r["qualified"]
            assert r["max_applied_Nm"]<=23.5+1e-10
            assert r["contract"]["command_sha"]==packhash(schedule(r["name"]))
            assert all(s["iterations"]<=ARMS[v]["iters"] and 0<=s["iterations"] and "norm_dx" in s and "norm_du" in s for s in r["solves"])
    return g

def detail(rr):
    out=audit_variant(rr)
    solves=[s for r in rr for s in r["solves"]]
    def quant(a):return [float(x) for x in np.percentile(a,[50,95,99,100])]
    out["iterations_hist"]={str(i):sum(s["iterations"]==i for s in solves) for i in range(4)}
    out["time_limits"]=sum(s["time_limit_reached"] for s in solves)
    out["timing_quantiles_s"]=quant([s["seconds"] for s in solves])
    for k in ("stage_gap","constraint_violation","norm_dx","norm_du"):
        out[k+"_quantiles"]=quant([s[k] for s in solves])
    return out

def summarize(rows):
    g=groups(rows);gg=[dict(old=a["two"],three=a["three"]) for a in g.values()]
    cmp=pairs({i:x for i,x in enumerate(gg)},"three")
    out=dict(groups=len(g),n=len(rows),steps=sum(r["steps"] for r in rows),valid=sum(r["numeric_valid"] for r in rows),comparison=cmp,
             metrics={v:detail([a[v] for a in g.values()]) for v in ARMS})
    out["pose"]={p:{v:detail([a[v] for key,a in g.items() if key[3]==p]) for v in ARMS} for p in {k[3] for k in g}}
    return out

def audit(path):
    out={s:summarize(rr) for s in ("design","validation","test","timing") if (rr:=read(path,s))}
    if "design" in out:
        c=out["design"]["comparison"]
        # If no strict-pass loss or new risk, a demonstrable solver flag
        # reduction justifies locked independent testing even if all
        # design groups already pass.
        out["design_admitted"]=c["lost"]==0 and c["new_physical_risk"]==0 and c["new_flags"]<c["old_flags"]
    if "validation" in out and "test" in out:
        out["offline_flat_qualified"]=out["design_admitted"] and all(out[s]["metrics"]["three"]["qualified"]==out[s]["groups"] and out[s]["comparison"]["lost"]==0 and out[s]["comparison"]["new_physical_risk"]==0 for s in ("validation","test"))
    if "timing" in out:
        out["hard_realtime_demonstrated"]=False
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--upstream",type=Path);p.add_argument("--cache",type=Path);p.add_argument("--reference",type=Path);p.add_argument("--split",choices=["design","validation","test","timing"]);p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6);p.add_argument("--audit",action="store_true");a=p.parse_args()
    if a.audit:
        out=audit(a.out);(a.out/"summary.json").write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n");print(json.dumps(out,indent=2,allow_nan=False));return
    if a.split=="timing" and a.workers!=1:p.error("serial timing")
    if not all((a.upstream,a.cache,a.reference,a.split)):p.error("simulation inputs required")
    a.out.mkdir(parents=True,exist_ok=True);items=tasks(a)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=[]
        for r in pool.map(worker,items):
            print(r["split"],r["seed"],r["domain"],r["contract"]["initial_pose"],r["name"],r["variant"],r["status"],r["qualified"],r["nonconverged"],r["terminal_peak_speed"],flush=True);results.append(r)
            if len(results)%8==0 or len(results)==len(items):
                i=(len(results)-1)//8;path=a.out/f"{a.split}_{i:03d}.json.xz";path.write_bytes(lzma.compress(json.dumps(results[-(len(results)%8 or 8):],separators=(",",":"),allow_nan=False).encode(),preset=3))
if __name__=="__main__":main()
