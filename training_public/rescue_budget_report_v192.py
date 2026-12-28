# SPDX-License-Identifier: Apache-2.0
"""Archive-only budget omission audit and independent outcome accounting."""
import argparse,hashlib,json
from pathlib import Path

import numpy as np

from training_public.nav_frontier_diagnose_v175 import read


def omission_audit(rows,reference,source_dir,candidate_dir,label):
    out=[]
    for c in rows:
        if c["mode"]!="candidate":continue
        b=next(r for r in reference if r["mode"]=="frozen" and r["seed"]==c["seed"] and r["group"]==c["group"])
        events=[e["event"] for e in c["transitions"] if e["event"]["kind"]=="budget_render_deferred"]
        ctr={}
        if not events:continue
        with np.load(source_dir/b["archive"],allow_pickle=False) as bz,np.load(candidate_dir/c["archive"],allow_pickle=False) as cz:
            for e in events:
                tick=e["tick"];s=e["station"];expected_view=ctr.get(s,0)%3;ctr[s]=ctr.get(s,0)+1
                bf=next((f for f in b["frames"] if f["tick"]==tick),None)
                br=bz["roots"];cr=cz["roots"];a=br[br[:,0]==tick*5];z=cr[cr[:,0]==tick*5]
                exact_root=bool(a.shape==z.shape==(1,14) and np.array_equal(a,z))
                exact_camera=bool(bf is not None and bf["view"]==expected_view)
                exact=exact_root and exact_camera
                out.append(dict(label=label,seed=c["seed"],group=c["group"],kind=c["kind"],tick=tick,station=s,
                    expected_view=expected_view,baseline_frame_found=bf is not None,exact_root=exact_root,exact_camera=exact_camera,
                    comparable=exact,baseline_view=bf["view"] if bf else None,baseline_rgb_sha=bf["rgb_sha"] if bf else None,
                    baseline_visible_pixels=bf["board_pixels"] if exact else None,
                    baseline_accepted=bool(bf["report"]) if exact else None,
                    candidate_rendered=any(f["tick"]==tick for f in c["frames"])))
    return out


def account(root):
    a=root/"rescue_ood_v190";b=root/"rescue_budget_v192";diag=read(a/"diagnosis_rows.json.gz")
    dev=read(b/"development_rows.json.gz");test=read(b/"test_rows.json.gz")
    all_rows=diag+dev+test;summary=json.loads((root/"rescue_ood_audit_v190"/"summary.json").read_text())
    q=dict(v190_diagnosis_runs=len(diag),v190_native_steps=sum(r["native_steps"] for r in diag),
       v190_static_rgb=summary["static_rgb"],v190_static_segmentation=summary["static_segmentation"],v190_static_physics_steps=0,
       v191_development_new_runs=len(dev),v191_native_steps=sum(r["native_steps"] for r in dev),
       v192_independent_runs=len(test),v192_native_steps=sum(r["native_steps"] for r in test),
       primary_native_runs=len(all_rows),primary_native_steps=sum(r["native_steps"] for r in all_rows),
       numeric_valid=sum(r["numeric_valid"] and not any(r["warnings"]) for r in all_rows),
       dynamic_rgb=sum(r["rgb_renders"] for r in all_rows),dynamic_segmentation=sum(r["segmentation_renders"] for r in all_rows),
       new_training_gradient_steps=0,scope="native flat simulated instrumented marker; not real/human rescue")
    omissions=omission_audit(dev,diag,a,b,"development")+omission_audit(test,test,b,b,"independent")
    counts={}
    for label in ("development","independent"):
        v=[r for r in omissions if r["label"]==label];exact=[r for r in v if r["comparable"]]
        counts[label]=dict(deferred=len(v),exact_matched_baseline_images=len(exact),unmatched=len(v)-len(exact),
            exact_baseline_visible=sum(r["baseline_visible_pixels"]>0 for r in exact),
            exact_baseline_accepted=sum(r["baseline_accepted"] for r in exact))
    return q,dict(scope="evaluator-only exact archived baseline camera at same recorded full root position, orientation and velocity; not a full-state replay",
                  counts=counts,rows=omissions)


def plot(root,path):
    from PIL import Image,ImageDraw,ImageFont
    a=root/"rescue_budget_v192";test=read(a/"test_rows.json.gz")
    # Deterministic first independent strict gain, else first final expiry
    # handoff, else first retained success with fewer images, else first differing budget.
    pairs=[(c,next(b for b in test if b["seed"]==c["seed"] and b["group"]==c["group"] and b["mode"]=="frozen"))
           for c in test if c["mode"]=="candidate" and c["group"]=="ood_test"]
    pairs.sort(key=lambda p:p[0]["seed"])
    c,b=next((p for p in pairs if p[0]["strict_positive"] and not p[1]["strict_positive"]),
        next((p for p in pairs if any(t["event"]["kind"]=="budget_final_expiry_handoff" for t in p[0]["transitions"])),
             next((p for p in pairs if p[0]["strict_positive"] and p[1]["strict_positive"] and p[0]["rgb_renders"]<p[1]["rgb_renders"]),
                  next((p for p in pairs if p[0]["rgb_renders"]!=p[1]["rgb_renders"]),pairs[0]))))
    canvas=Image.new("RGB",(1320,790),"#f8f9fc");d=ImageDraw.Draw(canvas)
    def font(n,bold=False):
        try:return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",n)
        except OSError:return ImageFont.load_default()
    title=font(27,True);f=font(19);small=font(16)
    d.text((24,20),f"v192 independent OOD layout {c['seed']} | observed budget and evidence",font=title,fill="#142a40")
    d.text((24,60),f"{c['kind']} | strict outcome: frozen {b['strict_positive']} → candidate {c['strict_positive']}",font=f,fill="#20374d")
    colors={"frozen":"#536f9e","candidate":"#d5763c"}
    x0,y0=80,115;scale=145.;centerx,centery=x0+80,y0+280
    def mp(p):return (centerx+scale*float(p[0]),centery-scale*float(p[1]))
    for i in range(-1,5):
        x=mp([i,0])[0];d.line([(x,y0),(x,y0+520)],fill="#dce2ea",width=1)
        d.text((x-8,y0+524),str(i),font=small,fill="#4d657b")
    for j in range(-2,3):
        y=mp([0,j])[1];d.line([(x0,y),(x0+650,y)],fill="#dce2ea",width=1)
        d.text((x0-25,y-8),str(j),font=small,fill="#4d657b")
    # Evaluator-only geometry as labelled: board and visual panels.
    t=c["meta"]["board_center"];x,y=mp(t);d.ellipse((x-7,y-7,x+7,y+7),fill="#2d8462")
    d.text((x+10,y-10),"marker (eval.)",font=small,fill="#2d8462")
    for p in c["meta"].get("panels",[]):
        angle=p["yaw"];ct,st=np.cos(angle),np.sin(angle)
        points=[mp([p["x"]+ct*dx-st*dy,p["y"]+st*dx+ct*dy])
                for dx,dy in ((-p["hx"],-p["hy"]),(p["hx"],-p["hy"]),(p["hx"],p["hy"]),(-p["hx"],p["hy"]))]
        d.polygon(points,fill="#aaa9b3")
    for i,p in enumerate(c["waypoints"]):
        x,y=mp(p);d.line((x-6,y-6,x+6,y+6),fill="#172b40",width=2);d.line((x-6,y+6,x+6,y-6),fill="#172b40",width=2)
        d.text((x+10,y-18),f"P{i+1}",font=small,fill="#172b40")
    for rec in c["active_decisions"]:
        if rec["selected"] is not None:
            x,y=mp(rec["selected"])
            d.line((x-6,y-6,x+6,y+6),fill=colors["candidate"],width=3)
            d.line((x-6,y+6,x+6,y-6),fill=colors["candidate"],width=3)
            d.text((x+10,y-18),"P4 estimated goal",font=small,fill=colors["candidate"])
    for r in (b,c):
        with np.load(a/r["archive"],allow_pickle=False) as z:
            xy=z["roots"][::3,1:3]
            d.line([mp(v) for v in xy],fill=colors[r["mode"]],width=4)
    d.text((x0,685),f"Frozen {b['rgb_renders']} RGB / {b['duration_s']:.1f}s",font=f,fill=colors["frozen"])
    d.text((x0,714),f"Candidate {c['rgb_renders']} RGB / {c['duration_s']:.1f}s",font=f,fill=colors["candidate"])
    if c["trace"]==b["trace"]:d.text((380,714),"Exact trajectory overlap",font=small,fill="#4d657b")
    # Most useful actual RGBs: first accepted and independent second accepted;
    # if no verified report, explicitly show strongest actual nonverified evidence.
    with np.load(a/c["archive"],allow_pickle=False) as z:
        if c["report"]:
            rr=c["report"]["evidence"];idx=[next(i for i,v in enumerate(c["frames"]) if v["tick"]==r["tick"]) for r in rr]
            labels=[f"Actual accepted view at P{r['station']+1} | {r['tick']*.1:.1f}s" for r in rr]
        else:
            idx=sorted(range(len(c["frames"])),key=lambda i:c["frames"][i]["board_pixels"],reverse=True)[:2]
            labels=[f"Actual observation, not verified | {c['frames'][i]['tick']*.1:.1f}s" for i in idx]
        for j,(i,label) in enumerate(zip(idx,labels)):
            y=115+j*305;d.text((778,y),label,font=small,fill="#142a40")
            im=Image.fromarray(z["rgb"][i]).resize((432,324),Image.Resampling.NEAREST)
            im.thumbnail((432,260))
            canvas.paste(im,(820,y+26))
    d.text((24,759),"Panel rectangles/marker positions are evaluator overlays; no scene truth in runtime. Actual archived RGBs only.",font=small,fill="#4d657b")
    canvas.save(path);return c["seed"]


def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,required=True);p.add_argument("--plot",type=Path,required=True)
    a=p.parse_args();q,om=account(a.evidence);q["illustrated_seed"]=plot(a.evidence,a.plot)
    target=a.evidence/"rescue_budget_v192"
    (target/"accounting.json").write_text(json.dumps(q,indent=2)+"\n")
    (target/"omission_audit.json").write_text(json.dumps(om,indent=2)+"\n")
    print(json.dumps(q,indent=2));print(json.dumps(om["counts"],indent=2))

if __name__=="__main__":main()
