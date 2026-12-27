# SPDX-License-Identifier: Apache-2.0
"""Read-only physical stance tracking receipts and paired outcomes."""
import argparse,json,lzma
from pathlib import Path
from collections import Counter
import numpy as np
from training_public.terrain_all_leg_receipts_v139 import analyze,LEGS
from training_public.terrain_leg_archive_v141 import load
from training_public.terrain_event_transfer_v140 import sphere_box_signed

def read(p,split):
    return [json.loads(lzma.decompress(f.read_bytes())) for f in sorted(p.glob(split+"_*.json.xz"))]

def entry_receipt(p,r):
    q=analyze(p,r);a,raw=load(p,r["all_leg_trace_file"])
    feet=a["feet"];steps=a["steps"];st=(steps-1)//12;loads=a["loads"]
    cx,cy,hx,hy,h=r["contract"]["strip"];near=cx-hx
    dist=np.where(raw[...,1]>0,raw[...,1],raw[...,0]);fidx=a["foot_idx"]
    plans={x["stage"]:x for x in r["all_leg_trace_meta"]["plans"]}
    foot=[]
    for j,name in enumerate(LEGS):
        # Near-side planned ground stance, up to 10cm back from the rail,
        # not intended top support.
        targets=np.array([plans[k]["current"][name+"_foot"]["target"][0] for k in st])
        use=np.array([not plans[k]["current"][name+"_foot"]["swing"] and plans[k]["current"][name+"_foot"]["plane"]==0. for k in st])
        use &= (targets<near)&(targets>=near-.10)
        ix=np.where(use)[0];ground=ix[loads[ix,j,0]>1.]
        side=ix[loads[ix,j,2]>1.]
        nf=np.min(np.delete(dist[:,j],fidx[j],axis=1),axis=1)
        e=feet[:,j,0]-targets
        xv=np.r_[0.,np.diff(feet[:,j,0])]/.002
        exact=sphere_box_signed(feet[:,j],[cx,cy,h/2],[hx,hy,h/2],.022)
        if len(ix):
            first_side_step=int(steps[side[0]]) if len(side) else None
            foot.append(dict(leg=name,near_stance_samples=len(ix),ground_loaded=len(ground),side_loaded=len(side),
                min_actual_sphere_m=float(np.min(exact[ix])),min_nonfoot_m=float(np.min(nf[ix])),
                max_forward_deviation_m=float(np.max(e[ix])),max_x_m=float(np.max(feet[ix,j,0])),
                max_forward_loaded_velocity_mps=float(np.max(xv[ground])) if len(ground) else None,
                first_stance_step=int(steps[ix[0]]),last_stance_step=int(steps[ix[-1]]),first_side_step=first_side_step,
                target_values=sorted(set(float(t) for t in targets[ix])),
                first_x=float(feet[ix[0],j,0]),last_x=float(feet[ix[-1],j,0])))
    track=r.get("entry_tracking",[])
    rl=[x for x in track if x["rl_near_stance"]]
    aligned=[x for x in rl if x.get("actual_frame") is not None]
    q.update(entry=foot,actual_rl_tracking_samples=len(rl),rl_torque_clips=sum(int(x["rl_clip_count"]) for x in rl),
             rl_max_req=max((max(abs(v) for v in x["requested"][6:9]) for x in rl),default=None),
             rl_max_applied=max((max(abs(v) for v in x["applied"][6:9]) for x in rl),default=None),
             aligned_frame_x_error_max=max((abs(x["actual_frame"][2][0]-x["predicted_next"][2][0]) for x in aligned),default=None),
             aligned_frame_x_forward=max((x["actual_frame"][2][0]-x["predicted_next"][2][0] for x in aligned),default=None),
             aligned_frame_samples=len(aligned),peak_nonfoot_N=r["peak_nonfoot_N"],rear_final=r["rear_final"],
             flags=r["nonconverged"],solves=r["known_convergence"],stop_receipt=r["stop_receipt"])
    return q

def audit(p,splits=("diagnostic","design","test")):
    out={}
    for split in splits:
        rr=read(p,split)
        if not rr:continue
        aa=[entry_receipt(p,r) for r in rr]
        out[split]=dict(n=len(rr),steps=sum(r["steps"] for r in rr),numeric_valid=sum(r["numeric_valid"] for r in rr),queries=sum(q["queries"] for q in aa),rows=aa,
                         variants={})
        for v in sorted({r["variant"] for r in aa}):
            z=[r for r in aa if r["variant"]==v];rl=[e for r in z for e in r["entry"] if e["leg"]=="RL"]
            out[split]["variants"][v]=dict(n=len(z),strict=sum(r["qualified"] for r in z),status=dict(Counter(r["status"] for r in z)),
                 rear_final=sum(r["rear_final"] for r in z),peak_nonfoot_N=max(r["peak_nonfoot_N"] for r in z),
                 actual_rl_near_stance_side=sum(x["side_loaded"] for x in rl),rl_min_nonfoot=min((x["min_nonfoot_m"] for x in rl),default=None),
                 rl_max_forward_deviation=max((x["max_forward_deviation_m"] for x in rl),default=None),
                 rl_max_x=max((x["max_x_m"] for x in rl),default=None),
                 rl_torque_clips=sum(r["rl_torque_clips"] for r in z),aligned_frame_x_forward=max((r["aligned_frame_x_forward"] for r in z if r["aligned_frame_x_forward"] is not None),default=None),
                 events=sum(len(r["events"]) for r in z),actual_confirmed=sum(e["actual_confirmed_at_release"] for r in z for e in r["events"]))
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument("evidence",type=Path);ap.add_argument("--prior",action="store_true");a=ap.parse_args()
    q=audit(a.evidence,("height",) if a.prior else ("diagnostic","design","test"))
    if not a.prior:(a.evidence/"summary.json").write_text(json.dumps(q,indent=2)+"\n")
    else:Path("/tmp/v148_prior_summary.json").write_text(json.dumps(q,indent=2)+"\n")
    for split,d in q.items():
        print(split,d["n"],d["steps"],d["numeric_valid"],d["queries"])
        for v,r in d["variants"].items():print(v,r)
        for r in d["rows"]:
            leg=[x for x in r["entry"] if x["leg"]=="RL"]
            print(r["domain"],r["pose"],r["variant"],r["status"],r["qualified"],r["steps"],leg,"frame",r["aligned_frame_x_forward"],
                 None if not r["stop_receipt"] else [c["robot_body"] for c in r["stop_receipt"]["contacts"]])
if __name__=="__main__":main()
