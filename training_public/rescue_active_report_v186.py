# SPDX-License-Identifier: Apache-2.0
"""Archive-only accounting/illustration for active-view native simulation.

The first held-out improved occluded pair in seed order is shown, not the
best numerical outcome. If no improvement, show the first held-out occluded
attempt and the strongest actual observed frame, clearly marked as failed.
"""
import argparse,json
from pathlib import Path

import numpy as np
from training_public.nav_frontier_diagnose_v175 import read


def accounting(root):
    a=root/"rescue_active_v186"; d=root/"rescue_active_qualified_v186"
    dev=read(a/"development_rows.json.gz"); revised=read(d/"development_rows.json.gz");test=read(d/"test_rows.json.gz")
    diag=json.loads((root/"rescue_visibility_v184"/"summary.json").read_text())
    rows=dev+revised+test
    return dict(v184_old_archived_frames=diag["true_archived_frames"],
        v184_new_static_rgb=diag["new_render_rgb"],v184_new_static_segmentation=diag["new_render_segmentation"],v184_native_steps=diag["native_steps"],
        v185_a_development_runs=len(dev),v185_a_native_steps=sum(r["native_steps"] for r in dev),
        v185_b_revised_development_runs=len(revised),v185_b_native_steps=sum(r["native_steps"] for r in revised),
        v186_independent_runs=len(test),v186_native_steps=sum(r["native_steps"] for r in test),
        primary_native_runs=len(rows),primary_native_steps=sum(r["native_steps"] for r in rows),
        actual_dynamic_rgb=sum(r["rgb_renders"] for r in rows),actual_dynamic_segmentation=sum(r["segmentation_renders"] for r in rows),
        numeric_valid=sum(r["numeric_valid"] and not any(r["warnings"]) for r in rows),
        new_training_gradient_steps=0,
        scope="Native MuJoCo simulated instrumented marker, no hardware/person identification.")


def gate_failure_audit(root):
    # Native archived selected RGB only; no re-render or geometry to detector.
    from training_public.rescue_marker_detector_v164 import Detector
    from training_public.rescue_marker_qualify_v173 import gate_accept
    from training_public.rescue_task_v182 import GATE
    from collections import Counter
    det=Detector();rows=[]
    for name,split,label in (("rescue_active_v186","development","A development"),
            ("rescue_active_qualified_v186","development","B development"),
            ("rescue_active_qualified_v186","test","B independent")):
        d=root/name
        for r in read(d/f"{split}_rows.json.gz"):
            if r["mode"]!="active":continue
            ticks={t["event"]["tick"] for t in r["transitions"] if t["event"]["kind"]=="active_capture"}
            if not ticks:continue
            with np.load(d/r["archive"],allow_pickle=False) as z:
                for f,image in zip(r["frames"],z["rgb"]):
                    if f["tick"] not in ticks:continue
                    v=det.detect(image,"full");p=v["pose"];accepted=bool(gate_accept(v,GATE))
                    assert accepted==(f["report"] is not None)
                    reasons=[]
                    if not accepted:
                        if p is None:reasons=["no_unique_target_pose"]
                        else:
                            if p["min_side_px"]<GATE["min_side_px"]:reasons.append("side")
                            if p["reprojection_rms_px"]>GATE["max_rms_px"]:reasons.append("rms")
                            if p["border_margin_px"]<GATE["min_border_px"]:reasons.append("border")
                            if not reasons:reasons=["other_frozen_gate"]
                    rows.append(dict(split=label,seed=r["seed"],kind=r["kind"],tick=f["tick"],
                        view=f["view"],source_rgb_sha=f["rgb_sha"],board_pixels=f["board_pixels"],
                        accepted=accepted,detected_ids=v["detected_ids"],pose=p,rejection_reasons=reasons))
    return dict(scope="archive-only redetection; no new rendering/dynamics",
        gate=GATE,rows=rows,counts={label:dict(frames=sum(r["split"]==label for r in rows),
            accepted=sum(r["split"]==label and r["accepted"] for r in rows),
            reasons=dict(Counter(reason for r in rows if r["split"]==label for reason in r["rejection_reasons"]))) for label in ("A development","B development","B independent")})

def plot(root,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    d=root/"rescue_active_qualified_v186";rows=read(d/"test_rows.json.gz")
    pairs=[(a,next(b for b in rows if b["seed"]==a["seed"] and b["mode"]=="baseline"))
        for a in rows if a["mode"]=="active" and a["kind"]=="occluded"]
    pairs.sort(key=lambda p:p[0]["seed"])
    a,b=next((p for p in pairs if p[0]["strict_positive"] and not p[1]["strict_positive"]),pairs[0])
    fig=plt.figure(figsize=(13.5,8),layout="constrained");g=fig.add_gridspec(2,3,width_ratios=[1.1,1.1,1.])
    ax=fig.add_subplot(g[:,0:2]);colors={"baseline":"#5976a4","active":"#dc7740"}
    for x,y,hx,hy,_ in b["obstacles"]:ax.add_patch(Rectangle((x-hx,y-hy),2*hx,2*hy,facecolor="#9399a3",edgecolor="#3e4654"))
    for j,p in enumerate(b["waypoints"]):
        ax.scatter(*p,marker="x",color="#1c2938",s=105);ax.annotate(f"P{j+1}",p,xytext=(5,5),textcoords="offset points")
    for e in a["active_decisions"]:
        if e["selected"] is not None:
            p=e["selected"];ax.scatter(*p,marker="x",color=colors["active"],s=110)
            ax.annotate("P4 estimated goal",p,xytext=(5,5),textcoords="offset points")
    ax.scatter(0,0,marker="D",color="#2a7b59",s=65,label="return goal")
    t=a["meta"]["board_center"];side=a["meta"]["side"]
    # Scene fixture geometry displayed for evaluator diagnosis only.
    px,py=t[0]-.37,t[1]-.04*side
    ax.add_patch(Rectangle((px-.035,py-.19),.07,.38,facecolor="#4c4954",edgecolor="#28242c",alpha=.9,label="visual panel (evaluator)"))
    truth=a["meta"]["true_face_world"];ax.scatter(*truth[:2],marker="*",color="#2a7b59",s=125,label="marker (evaluator)")
    for r in (b,a):
        with np.load(d/r["archive"],allow_pickle=False) as z:xy=z["roots"][:,1:3]
        ax.plot(*xy.T,lw=2,color=colors[r["mode"]],label=f"{r['mode']}: {r['duration_s']:.1f}s")
    for e in a["actual_arrivals"]:
        if e["qualified"]:ax.scatter(*e["actual_xy"],s=65,facecolors="none",edgecolors=colors["active"],linewidths=2)
    ax.set_xlim(-.7,3.9);ax.set_ylim(-2.05,2.05);ax.set_aspect("equal");ax.set_xlabel("World x (m)");ax.set_ylabel("World y (m)");ax.grid(alpha=.17)
    result=("strict report and return" if a["strict_positive"] else "no strict success")
    ax.set_title(f"Held-out layout {a['seed']}: actual native root trajectories\nActive: {result}",fontsize=12);ax.legend(loc="lower right",fontsize=8)
    with np.load(d/a["archive"],allow_pickle=False) as z:
        if a["report"]:
            reps=a["report"]["evidence"]
            indices=[next(i for i,f in enumerate(a["frames"]) if f["tick"]==rep["tick"]) for rep in reps]
            titles=[f"Actual accepted evidence at P{rep['station']+1}\n{rep['tick']*.1:.1f}s, camera {rep['view']}" for rep in reps]
        else:
            indices=sorted(range(len(a["frames"])),key=lambda i:a["frames"][i]["board_pixels"],reverse=True)[:2]
            titles=[f"Actual observation, not verified\n{a['frames'][i]['tick']*.1:.1f}s, {a['frames'][i]['board_pixels']} visible pixels" for i in indices]
        for j,(i,title) in enumerate(zip(indices,titles)):
            x=fig.add_subplot(g[j,2]);x.imshow(z["rgb"][i]);x.axis("off");x.set_title(title,fontsize=11)
    fig.suptitle("v186 • Visibility-preserving active verification",fontsize=16)
    fig.savefig(path,dpi=130);plt.close(fig)
    return a["seed"]


def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--plot",type=Path,required=True)
    a=p.parse_args();q=accounting(a.evidence);q["illustrated_independent_seed"]=plot(a.evidence,a.plot)
    (a.evidence/"rescue_active_qualified_v186"/"accounting.json").write_text(json.dumps(q,indent=2)+"\n")
    audit=gate_failure_audit(a.evidence);(a.evidence/"rescue_active_qualified_v186"/"gate_failure_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(q,indent=2))

if __name__=="__main__":main()
