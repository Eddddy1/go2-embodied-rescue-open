# SPDX-License-Identifier: Apache-2.0
"""Archive-only v198 evidence accounting and failure attribution."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from training_public.nav_frontier_diagnose_v175 import read
from training_public.rescue_ood_audit_v190 import audit_rows

def compare_first(rows):
    out=[]
    for a in [x for x in rows if x["mode"]=="discovery"]:
        b=next(x for x in rows if x["mode"]=="baseline" and x["seed"]==a["seed"] and x["group"]==a["group"])
        first=lambda r:any(f["report"] for f in r["frames"])
        out.append(dict(seed=a["seed"],group=a["group"],kind=a["kind"],present=a["meta"]["target_present"],
           base_first=first(b),candidate_first=first(a),base_strict=b["strict_positive"] or b["strict_negative"],
           candidate_strict=a["strict_positive"] or a["strict_negative"],base_report=b["report_correct"],candidate_report=a["report_correct"],
           base_return=b["returned"],candidate_return=a["returned"],base_time=b["duration_s"],candidate_time=a["duration_s"],
           base_images=b["rgb_renders"],candidate_images=a["rgb_renders"],
           candidate_weak=sum(bool(f["weak"]) for f in a["optical_feedback"]),
           phase_decisions=[dict(phase=d.get("phase","original_B"),selected=d["selected"],weak=bool(d["hypothesis"] and d["hypothesis"].get("nav_only",False))) for d in a["active_decisions"]]))
    return out

def account(root):
    d=root/"rescue_discovery_v198";a=root/"rescue_discovery_audit_v196"
    dev=read(d/"development_rows.json.gz");test=read(d/"test_rows.json.gz");rows=dev+test
    diag=json.loads((a/"summary.json").read_text())
    q=dict(v196_old_archived_rgb=diag["archived_actual_rgb"],v196_new_static_rgb=diag["new_static_rgb"],
       v196_new_static_segmentation=diag["new_static_segmentation"],v196_physics=0,
       v197_development_runs=len(dev),v197_steps=sum(r["native_steps"] for r in dev),
       v198_independent_runs=len(test),v198_steps=sum(r["native_steps"] for r in test),
       all_native_runs=len(rows),all_native_steps=sum(r["native_steps"] for r in rows),
       valid=sum(r["numeric_valid"] and not any(r["warnings"]) for r in rows),
       dynamic_rgb=sum(r["rgb_renders"] for r in rows),dynamic_segmentation=sum(r["segmentation_renders"] for r in rows),
       new_gradients=0)
    c=compare_first(test)
    audit={}
    for split,u in (("development",dev),("independent",test)):
        for mode in sorted(set(r["mode"] for r in u)):
            subset=[r for r in u if r["mode"]==mode]
            v=audit_rows(d,[r|{"mode":"frozen"} for r in subset])
            audit[f"{split}_{mode}"]=dict(rows=[{k:x[k] for k in ("seed","kind","group","strict_positive","target_present","actual_planned_arrivals",
                    "returned","safe","first_accepted_index","first_accepted_station","accepted_frames","active_decisions","extra_station","failure","categories")} for x in v],
                  categories=dict(Counter(x["failure"] for x in v if x["failure"] is not None)),
                  pose_reasons=dict(Counter(f["reason"] for x in v for f in x["frames"])),
                  sweep_captures=sum(t["event"]["kind"]=="discovery_sweep_capture" for r in subset for t in r["transitions"]),
                  sweep_accepted=sum(t["event"]["kind"]=="discovery_sweep_capture" and t["event"]["accepted"] for r in subset for t in r["transitions"]),
                  weak_proposals=sum(bool(f["weak"]) for r in subset for f in r["optical_feedback"]))
    counts={}
    for g in ("ood_holdout","nominal_holdout"):
        z=[p for p in c if p["group"]==g and p["present"]]
        counts[g]=dict(base_first=sum(p["base_first"] for p in z),candidate_first=sum(p["candidate_first"] for p in z),
            first_gain=sum(p["candidate_first"] and not p["base_first"] for p in z),
            first_loss=sum(p["base_first"] and not p["candidate_first"] for p in z))
    return q,dict(scope="actual archived selected RGB and physical receipts, no new simulation or rendering",
        first_sighting=counts,paired=c,phase_audit=audit)

def plot(root,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    d=root/"rescue_discovery_v198";rows=read(d/"test_rows.json.gz")
    pairs=[(a,next(b for b in rows if b["group"]==a["group"] and b["seed"]==a["seed"] and b["mode"]=="baseline")) for a in rows if a["mode"]=="discovery" and a["group"]=="ood_holdout" and a["meta"]["target_present"]]
    pairs.sort(key=lambda x:x[0]["seed"])
    a,b=next((p for p in pairs if p[0]["strict_positive"] and not p[1]["strict_positive"]),next((p for p in pairs if p[0]["report_correct"] and not p[1]["report_correct"]),next((p for p in pairs if p[0]["strict_positive"]),pairs[0])))
    fig=plt.figure(figsize=(13.5,7.9),layout="constrained");g=fig.add_gridspec(2,3,width_ratios=[1,1,1])
    ax=fig.add_subplot(g[:,0:2]);colors={"baseline":"#5976a4","discovery":"#db7634"}
    for j,p in enumerate(a["waypoints"]):ax.scatter(*p,marker="x",color="#20394f",s=100);ax.annotate(f"P{j+1}",p,xytext=(4,7),textcoords="offset points")
    for j,dv in enumerate(a["active_decisions"]):
        if dv["selected"]:ax.scatter(*dv["selected"],marker="x",color=colors["discovery"],s=100);ax.annotate(dv.get("phase","active"),dv["selected"],xytext=(4,7),textcoords="offset points")
    for p in a["meta"].get("panels",[]):
        c,s=np.cos(p["yaw"]),np.sin(p["yaw"]);coords=[[p["x"]+c*dx-s*dy,p["y"]+s*dx+c*dy] for dx,dy in ((-p["hx"],-p["hy"]),(p["hx"],-p["hy"]),(p["hx"],p["hy"]),(-p["hx"],p["hy"]))]
        ax.add_patch(Polygon(coords,facecolor="#a2a2ae",edgecolor="#555463"))
    marker=a["meta"]["true_face_world"];ax.scatter(*marker[:2],marker="*",s=145,color="#278260",label="marker (evaluator)")
    ax.scatter(0,0,marker="D",color="#278260",s=60)
    for r in (b,a):
        with np.load(d/r["archive"],allow_pickle=False) as z:xy=z["roots"][:,1:3]
        ax.plot(*xy.T,color=colors[r["mode"]],lw=2,label=f"{r['mode']}: {r['rgb_renders']} images, {r['duration_s']:.1f}s")
    ax.set_aspect("equal");ax.set_xlim(-.6,3.6);ax.set_ylim(-2.2,2.2);ax.grid(alpha=.18);ax.set_xlabel("World x (m)");ax.set_ylabel("World y (m)")
    ax.set_title(f"Actual trajectories, seed {a['seed']} | strict {b['strict_positive']} → {a['strict_positive']}\nPanel overlays are evaluator-only");ax.legend(loc="lower right")
    with np.load(d/a["archive"],allow_pickle=False) as z:
        if a["report"]:
            reps=a["report"]["evidence"];indices=[next(i for i,f in enumerate(a["frames"]) if f["tick"]==r["tick"]) for r in reps]
            titles=[f"Actual accepted P{r['station']+1}, {r['tick']*.1:.1f}s" for r in reps]
        else:
            indices=sorted(range(len(a["frames"])),key=lambda i:a["frames"][i]["board_pixels"],reverse=True)[:2]
            titles=[f"Actual frame, not verified ({a['frames'][i]['tick']*.1:.1f}s)" for i in indices]
        for j,(i,title) in enumerate(zip(indices,titles)):
            x=fig.add_subplot(g[j,2]);x.imshow(z["rgb"][i]);x.axis("off");x.set_title(title)
    fig.suptitle("v198 • guarded optical discovery / recovery",fontsize=16)
    fig.savefig(path,dpi=125);plt.close(fig);return a["seed"]

def plot_failures(root,path):
    from PIL import Image,ImageDraw,ImageFont
    from training_public.rescue_marker_detector_v164 import Detector
    d=root/"rescue_discovery_v198";rows=read(d/"test_rows.json.gz")
    bad=[r for r in rows if r["mode"]=="discovery" and r["group"]=="ood_holdout" and r["meta"]["target_present"] and not r["strict_positive"]]
    first=next((r for r in bad if not any(f["report"] for f in r["frames"])),None)
    second=next((r for r in bad if any(f["report"] for f in r["frames"]) and r["report"] is None),None)
    use=[r for r in (first,second) if r is not None]
    if not use:return
    image=Image.new("RGB",(1320,640),"#f6f8fc");draw=ImageDraw.Draw(image)
    def font(n,b=False):
        try:return ImageFont.truetype("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf",n)
        except OSError:return ImageFont.load_default()
    draw.text((24,18),"v198 independent failures | actual selected RGB only",font=font(28,True),fill="#18334e")
    det=Detector()
    for j,r in enumerate(use):
        x=25+j*650
        title="No accepted first pose" if not any(f["report"] for f in r["frames"]) else "Accepted initial pose, no verified pair"
        draw.text((x,65),f"{r['seed']} | {r['kind']}",font=font(20,True),fill="#18334e")
        draw.text((x,94),title,font=font(18),fill="#374e64")
        with np.load(d/r["archive"],allow_pickle=False) as z:
            i=max(range(len(r["frames"])),key=lambda k:r["frames"][k]["board_pixels"] if not r["frames"][k]["report"] else -1)
            f=r["frames"][i];im=z["rgb"][i];raw=det.detect(im,"full");p=raw["pose"]
            image.paste(Image.fromarray(im).resize((600,450),Image.Resampling.NEAREST),(x,130))
            desc=f"{f['tick']*.1:.1f}s | board pixels {f['board_pixels']} | IDs {raw['detected_ids']}"
            draw.text((x,590),desc,font=font(15),fill="#18334e")
            if p:draw.text((x,612),f"RMS {p['reprojection_rms_px']:.2f}px, min side {p['min_side_px']:.1f}px; gate rejected",font=font(15),fill="#9b4631")
            else:draw.text((x,612),"No unique valid target pose",font=font(15),fill="#9b4631")
    image.save(path)

def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--plot",type=Path,required=True);a=p.parse_args()
    q,aud=account(a.evidence);q["illustrated_seed"]=plot(a.evidence,a.plot);plot_failures(a.evidence,a.plot.with_name("rescue_discovery_v198_failures.png"));d=a.evidence/"rescue_discovery_v198"
    (d/"accounting.json").write_text(json.dumps(q,indent=2)+"\n")
    (d/"failure_audit.json").write_text(json.dumps(aud,indent=2)+"\n")
    print(json.dumps(q,indent=2));print(json.dumps(aud["first_sighting"],indent=2))

if __name__=="__main__":main()
