# SPDX-License-Identifier: Apache-2.0
"""Offline locked-result comparison, actual archived images, no calibration changes."""
import argparse,json,gzip
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from training_public.rescue_marker_qualify_v173 import read,gate_accept,BASELINE,RAW

def fonts():
    try:return ImageFont.truetype("DejaVuSans.ttf",16),ImageFont.truetype("DejaVuSans-Bold.ttf",22)
    except OSError:return ImageFont.load_default(),ImageFont.load_default()
def summarize(path):
    lock=json.loads((path/"locked_candidate.json").read_text());result=json.loads((path/"test_summary.json").read_text())
    dynamic=read(path/"test_dynamic.json.gz")
    selected=lock["selected_scheduler"];g=lock["gate"]
    # Contrast actual scene counts; all accuracy/error fields remain conditional.
    rec=[]
    for r in dynamic:
        p=r["marker"]["target_present"];raw=[f for f in r["frames"] if gate_accept(f["raw_detection"],RAW)]
        rec.append(dict(seed=r["layout_seed"],kind=r["marker"]["marker_kind"],present=p,status=r["status"],
          raw_frames=len(raw),baseline_frames=sum(gate_accept(f["raw_detection"],BASELINE) for f in r["frames"]),
          candidate_frames=sum(gate_accept(f["raw_detection"],g) for f in r["frames"]),
          raw_rms_reject_frames=sum(f["raw_detection"]["pose"]["reprojection_rms_px"]>BASELINE["max_rms_px"] for f in raw)))
    return dict(test_seeds=[r["layout_seed"] for r in dynamic],selected_scheduler=selected,selected_gate=g,
        gate_eligible=lock["eligible"],test_qualification_fail=result["qualification_fail"],test_gain=result["selected_gain"],test_loss=result["selected_loss"],
        per_scene_all_views=rec)

def montage(path,out):
    lock=json.loads((path/"locked_candidate.json").read_text());g=lock["gate"]
    cal=read(path/"cal_dynamic.json.gz");test=read(path/"test_dynamic.json.gz");static=read(path/"test_static.json.gz")
    entries=[]
    # Prefer first actually archived frame at which a candidate changes a gate decision,
    # but label it selected, not a random sample or an independent success.
    for split,rows in (("cal",cal),("test",test)):
        chosen=None
        for r in rows:
            fs={(f["tick"],f["view"]):f for f in r["frames"]}
            with np.load(path/r["sample_archive"],allow_pickle=False) as z:
                for tick,view,rgb in zip(z["ticks"],z["views"],z["rgb"]):
                    f=fs[int(tick),str(view)]
                    if gate_accept(f["raw_detection"],g) and not gate_accept(f["raw_detection"],BASELINE):
                        chosen=(r,f,rgb.copy(),f"{split}: candidate-only gate example");break
            if chosen:break
        if not chosen:
            r=next(r for r in rows if r["marker"]["target_present"])
            with np.load(path/r["sample_archive"],allow_pickle=False) as z:
                fs={(f["tick"],f["view"]):f for f in r["frames"]}
                i=max(range(len(z["ticks"])),key=lambda i:fs[int(z["ticks"][i]),str(z["views"][i])]["visible_pixels"])
                f=fs[int(z["ticks"][i]),str(z["views"][i])];chosen=(r,f,z["rgb"][i].copy(),f"{split}: fixed first positive seed")
        entries.append(chosen)
    # Fixed first test seed of each static class, preserve near-code failure cases.
    seen=set()
    with np.load(path/"test_static_images.npz",allow_pickle=False) as z:
        for r in static:
            k=r["marker"]["marker_kind"]
            if k in seen:continue
            seen.add(k);i=r["archive_index"];f=r["frames"][1]
            entries.append((r,f,z["rgb"][i,1].copy(),"test static: fixed seed"))
    W,H=480,292;canvas=Image.new("RGB",(2*W,((len(entries)+1)//2)*H+65),"#f0f3f6")
    d=ImageDraw.Draw(canvas);font,title=fonts()
    d.text((10,10),"Native simulated marker qualification | actual archived images",font=title,fill="#183044")
    d.text((10,39),"Locked candidate derived from independent calibration; hard negatives shown.",font=font,fill="#42596a")
    for i,(r,f,rgb,label) in enumerate(entries):
        x=i%2*W;y=65+i//2*H
        d.text((x+4,y+3),f'{r["layout_seed"]} {r["marker"]["marker_kind"]} | {label}',font=font,fill="#183044")
        canvas.paste(Image.fromarray(rgb),(x+4,y+23))
        det=f["raw_detection"];p=det["pose"]
        d.text((x+326,y+30),f'raw ID: {det["detected_ids"]}',font=font,fill="#42596a")
        if p:
            d.text((x+326,y+58),f'RMS {p["reprojection_rms_px"]:.2f}px',font=font,fill="#42596a")
            d.text((x+326,y+86),f'side {p["min_side_px"]:.1f}px',font=font,fill="#42596a")
        d.text((x+326,y+120),f'old {gate_accept(det,BASELINE)}',font=font,fill="#183044")
        d.text((x+326,y+148),f'new {gate_accept(det,g)}',font=font,fill="#183044")
        d.text((x+4,y+269),f'view {f["view"]}; tick={f["tick"]}; known target={r["marker"]["target_present"]}',font=font,fill="#42596a")
    out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--montage",type=Path);a=p.parse_args()
    q=summarize(a.path);(a.path/"test_all_view_diagnostic.json").write_text(json.dumps(q,indent=2)+"\n")
    if a.montage:montage(a.path,a.montage)
    print(q,flush=True)
