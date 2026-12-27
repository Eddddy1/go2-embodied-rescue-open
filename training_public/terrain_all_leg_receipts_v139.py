# SPDX-License-Identifier: Apache-2.0
"""Read-only all-native-step collision and transfer receipts."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_all_leg_audit_v139 import LEGS
from training_public.terrain_ssqp_strip_v127 import X1,H,EROSION
from training_public.terrain_leg_clearance_v130 import RESERVE
from training_public.terrain_leg_archive_v141 import load
from training_public.terrain_event_transfer_v140 import sphere_box_signed

def read(p,split):
    return [json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob(split+"_*.json.xz"))]

def analyze(p,r):
    a,raw_tensor=load(p,r["all_leg_trace_file"])
    raw=raw_tensor[...,0];bound=raw_tensor[...,1];dist=np.where(bound>0,bound,raw)
    loads=a["loads"];steps=a["steps"];idx=a["foot_idx"];stages=(steps-1)//12
    assert len(steps)==r["steps"] and np.array_equal(steps,np.arange(1,len(steps)+1))
    assert dist.shape[:2]==(r["steps"],4) and dist.shape[2] in (2,5) and loads.shape==(r["steps"],4,3)
    nf=np.stack([np.min(np.delete(dist[:,j],idx[j],axis=1),axis=1) for j in range(4)],axis=1)
    foot=np.stack([dist[:,j,idx[j]] for j in range(4)],axis=1)
    cx,cy,hx,hy,H=r["contract"]["strip"];X1=cx+hx
    exact=sphere_box_signed(a["feet"],[cx,cy,H/2],[hx,hy,H/2],.022)
    native_foot=np.stack([raw[:,j,idx[j]] for j in range(4)],axis=1)
    analytic_error=float(np.max(abs(exact-native_foot)))
    assert analytic_error<1e-10
    meta=r["all_leg_trace_meta"];plans={q["stage"]:q for q in meta["plans"]}
    events=[]
    for stage,q in plans.items():
        if stage%10:continue
        crossing=[n for n,(src,dst) in q["swing_targets"].items() if src[2]>H/2 and dst[2]<H/2 and dst[0]>=X1+EROSION]
        if not crossing:continue
        boundary=stage+10;incoming=list(q["swing_targets"])
        outgoing=[k for k in q["current"] if k not in incoming]
        # Actual outgoing swing activation, not assumed from clock.
        release=next((k for k in range(boundary,boundary+10) if k in plans and any(plans[k]["current"][n]["swing"] for n in outgoing)),None)
        surfaces={n:1 if d[2]>H/2 else 0 for n,(src,d) in q["swing_targets"].items()}
        js={n:LEGS.index(n.split("_")[0]) for n in incoming}
        pred=np.ones(len(steps),bool)
        for n in incoming:pred &= loads[:,js[n],surfaces[n]]>1.
        start=boundary*12-12;stop=(boundary+10)*12
        confirmed=next((int(steps[i]) for i in range(2,len(steps)) if start<=steps[i]<=stop and pred[i-2:i+1].all()),None)
        confirmed_release=bool(release is not None and release*12<=len(steps) and release*12>=3 and pred[release*12-3:release*12].all())
        leg_receipts=[]
        w=(stages>=stage+6)&(stages<=boundary+9)
        for n in crossing:
            j=js[n];z=np.where(w)[0]
            if not len(z):continue
            pos=int(z[np.argmin(nf[z,j])]);zfoot=int(z[np.argmin(foot[z,j])])
            # At swing phase >=.6 trailing foot should have unloaded;
            # exclude genuinely intended top load samples from extra
            # foot-vs-strip reserve but keep actual side-contact counts.
            free=z[loads[z,j,1]<=1.]
            edge=z[a["feet"][z,j,0]>=X1-.022]
            early=z[a["feet"][z,j,0]<X1-.022]
            no_top=early[loads[early,j,1]<=0.]
            leg_receipts.append(dict(leg=n,first_stage=stage+6,last_stage=boundary+9,
                exact_foot_edge_min=float(np.min(exact[edge,j])) if len(edge) else None,
                exact_foot_early_no_top_min=float(np.min(exact[no_top,j])) if len(no_top) else None,
                exact_foot_no_top_min=float(np.min(exact[z[loads[z,j,1]<=0.],j])) if np.any(loads[z,j,1]<=0.) else None,
                edge_samples=len(edge),early_no_top_samples=len(no_top),
                nonfoot_min=float(nf[pos,j]),nonfoot_min_step=int(steps[pos]),
                foot_min_all=float(foot[zfoot,j]),foot_min_non_top=float(np.min(foot[free,j])) if len(free) else None,
                side_loaded=int(np.sum(loads[z,j,2]>1)),top_loaded=int(np.sum(loads[z,j,1]>1)),
                expected_ground_load=int(np.sum(loads[z,j,0]>1)),samples=len(z),planned_source=q["swing_targets"][n][0],planned_target=q["swing_targets"][n][1]))
        events.append(dict(boundary=boundary,incoming=incoming,crossing=crossing,outgoing=outgoing,release=release,
                           confirmed_step=confirmed,actual_confirmed_at_release=confirmed_release,legs=leg_receipts))
    # Whole-motion nonfoot geometry and foot side-contact, not intended top
    # foot contact. Archive conservative minimum with precise sample index.
    whole=[]
    for j,n in enumerate(LEGS):
        i=int(np.argmin(nf[:,j]));whole.append(dict(leg=n,min_nonfoot=float(nf[i,j]),min_step=int(steps[i]),
            samples_lt_5mm=int(np.sum(nf[:,j]<RESERVE)),side_loaded=int(np.sum(loads[:,j,2]>1.)),
            top_loaded=int(np.sum(loads[:,j,1]>1.))))
    return dict(steps=len(steps),queries=int(a["query_count"]) if "query_count" in a.files else int(raw.size),native_zero_positive_aabb=int(a["native_zero_count"]) if "native_zero_count" in a.files else int(np.sum((raw==0)&(bound>0))),analytic_error_m=analytic_error,
        whole=whole,events=events,qualified=r["qualified"],status=r["status"],domain=r["domain"],seed=r["seed"],pose=r["pose"],variant=r["variant"])

def audit(p):
    out={}
    for split in ("audit","event","validation"):
        rr=read(p,split)
        if not rr:continue
        aa=[analyze(p,r) for r in rr]
        out[split]=dict(n=len(rr),steps=sum(r["steps"] for r in rr),numeric_valid=sum(r["numeric_valid"] for r in rr),queries=sum(r["queries"] for r in aa),rows=aa)
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);a=ap.parse_args()
    q=audit(a.evidence);(a.evidence/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for split,v in q.items():
        print(split,v["n"],v["steps"],v["queries"])
        for r in v["rows"]:
            print(r["domain"],r["pose"],r["variant"],r["qualified"],"whole",[(x["leg"],round(x["min_nonfoot"]*1000,2),x["side_loaded"]) for x in r["whole"]],"events",[(e["boundary"],e["release"],e["confirmed_step"],e["actual_confirmed_at_release"],[(x["leg"],round(x["nonfoot_min"]*1000,2),None if x["foot_min_non_top"] is None else round(x["foot_min_non_top"]*1000,2)) for x in e["legs"]]) for e in r["events"]])
if __name__=="__main__":main()
