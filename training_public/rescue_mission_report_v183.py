# SPDX-License-Identifier: Apache-2.0
"""Archive-only plot and accounting. No dynamics, rendering or new success.
"""
import argparse,json
from pathlib import Path
import numpy as np
from training_public.nav_frontier_diagnose_v175 import read
def analyze(root):
    d=root/"rescue_mission_v183";dev=read(d/"development_rows.json.gz");test=read(d/"test_rows.json.gz")
    variants=[read(root/n/"development_rows.json.gz") for n in ("rescue_mission_active_v183","rescue_mission_align_v183")]
    parity=json.loads((d/"parity.json").read_text());parity_steps=sum(x["legacy_physics"]["native_steps"]+x["persistent"]["native_steps"] for x in parity)
    rows=dev+test+sum(variants,[])
    blocked=[(a,b) for a in test if a["kind"]=="blocked" and a["mode"]=="fixed" for b in test if b["seed"]==a["seed"] and b["mode"]=="adaptive"]
    confirmed=[r for r in test if r["mode"]=="adaptive" and r["report_correct"]]
    return dict(parity_attempts=2*len(parity),parity_steps=parity_steps,mission_attempts=len(rows),mission_steps=sum(r["native_steps"] for r in rows),
                total_attempts=len(rows)+2*len(parity),total_native_steps=sum(r["native_steps"] for r in rows)+parity_steps,
                numeric_valid=sum(r["numeric_valid"] and not any(r["warnings"]) for r in rows)+2*sum(r["legacy_physics"]["numeric_valid"] and r["persistent"]["numeric_valid"] for r in parity),
                rgb_renders=sum(r["rgb_renders"] for r in rows),segmentation_renders=sum(r["segmentation_renders"] for r in rows),
                blocked_elapsed_reduction_s=[a["duration_s"]-b["duration_s"] for a,b in blocked],
                blocked_median_reduction_s=float(np.median([a["duration_s"]-b["duration_s"] for a,b in blocked])),
                heldout_adaptive_verified_count=len(confirmed),
                development_active_alignment=list([{"seed":r["seed"],"active_decisions":len(r["active_decisions"]),"selected":sum(x["selected"] is not None for x in r["active_decisions"]),
                    "guarded_turn_ticks":sum(e["event"]["kind"]=="verify_turn" for e in r["transitions"]),"verified":r["report_correct"]} for r in variants[1]]))
def plot(root,path,seed=18309):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    d=root/"rescue_mission_v183";rows=read(d/"test_rows.json.gz");pair=[r for r in rows if r["seed"]==seed];a=next(r for r in pair if r["mode"]=="adaptive");b=next(r for r in pair if r["mode"]=="fixed")
    assert a["report_correct"] and a["returned"] and not b["strict_positive"]
    fig=plt.figure(figsize=(13.5,8),layout="constrained");g=fig.add_gridspec(2,3,width_ratios=[1.1,1.1,1])
    ax=fig.add_subplot(g[:,0:2]);colors={"fixed":"#5976a4","adaptive":"#dc7740"}
    for x,y,hx,hy,_ in b["obstacles"]:ax.add_patch(Rectangle((x-hx,y-hy),2*hx,2*hy,facecolor="#9399a3",edgecolor="#3e4654"))
    for j,p in enumerate(b["waypoints"]):
        ax.scatter(*p,marker="x",color="#1c2938",s=115);ax.annotate(f"P{j+1}",p,xytext=(4,6),textcoords="offset points",fontsize=11)
    ax.scatter(0,0,marker="D",color="#2a7b59",s=65,label="safe return")
    truth=a["meta"]["true_face_world"];ax.scatter(*truth[:2],marker="*",color="#2a7b59",s=140,label="marker (evaluator)")
    for r in pair:
        with np.load(d/r["archive"],allow_pickle=False) as z:xy=z["roots"][:,1:3]
        ax.plot(*xy.T,lw=2,color=colors[r["mode"]],label=f"{r['mode']}: {r['duration_s']:.1f}s")
    for e in a["actual_arrivals"]:
        if e["qualified"]:
            ax.scatter(*e["actual_xy"],s=65,facecolors="none",edgecolors=colors["adaptive"],linewidths=2)
    ax.set_xlim(-.7,3.9);ax.set_ylim(-2.05,2.05);ax.set_aspect("equal");ax.set_xlabel("World x (m)");ax.set_ylabel("World y (m)");ax.grid(alpha=.17)
    ax.set_title(f"Held-out layout {seed}: actual native root trajectories\nBlocked P1; adaptive reports and returns, fixed returns without a verified report",fontsize=12);ax.legend(loc="lower right",fontsize=9)
    with np.load(d/a["archive"],allow_pickle=False) as z:
        for j,rep in enumerate(a["report"]["evidence"]):
            n=next(i for i,f in enumerate(a["frames"]) if f["tick"]==rep["tick"])
            x=fig.add_subplot(g[j,2]);x.imshow(z["rgb"][n]);x.axis("off")
            x.set_title(f"Actual RGB evidence {j+1} • P{rep['station']+1}\n{rep['tick']*.1:.1f}s, view {rep['view']}, unique ID 7",fontsize=11)
    fig.suptitle("v183 • Native closed-loop simulated marker rescue",fontsize=16)
    fig.savefig(path,dpi=130);plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--plot",type=Path,required=True);a=p.parse_args()
    q=analyze(a.evidence);(a.evidence/"rescue_mission_v183"/"accounting.json").write_text(json.dumps(q,indent=2)+"\n");plot(a.evidence,a.plot);print(json.dumps(q,indent=2))
if __name__=="__main__":main()
