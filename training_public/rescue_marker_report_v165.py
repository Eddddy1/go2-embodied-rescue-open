# SPDX-License-Identifier: Apache-2.0
"""Archived RGB benchmark visualization/audit and a relative report contract."""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from training_public.rescue_marker_contract import TARGET_ID
from training_public.rescue_marker_detector_v164 import accept,wilson,observation

def relative_report(detection,gate):
    if not accept(detection,gate):return None
    p=detection["pose"];v=np.asarray(p["tvec_cv_m"])
    return dict(schema="sim-rescue-marker-relative/1",instrumented_marker_id=TARGET_ID,
        camera_cv_xyz_m=v.tolist(),range_m=float(np.linalg.norm(v)),bearing_deg=float(math.degrees(math.atan2(v[0],v[2]))),
        reprojection_rms_px=p["reprojection_rms_px"],min_side_px=p["min_side_px"],resolution=detection["resolution"],
        scope="virtual camera; instrumented rescue marker, not person identification")
def summary(path):
    receipts={s:json.loads((path/f"{s}_scene_receipts.json").read_text()) for s in ("development","calibration","test","negative_stress")}
    test=json.loads((path/"test_metrics.json").read_text());stress=json.loads((path/"negative_stress_metrics.json").read_text())
    f=test["full"]["selected_single"];c=test["contract64"]["selected_single"];two=test["full"]["selected_two"]
    pairs={r["seed"]:r for r in c["reports"]};gain=sum(r["report"] and not pairs[r["seed"]]["report"] for r in f["reports"] if r["target_present"])
    loss=sum(not r["report"] and pairs[r["seed"]]["report"] for r in f["reports"] if r["target_present"])
    absent=f["scene_absent_false"]["count"]+stress["full"]["selected_single"]["scene_absent_false"]["count"]
    false=f["scene_absent_false"]["positive"]+stress["full"]["selected_single"]["scene_absent_false"]["positive"]
    return dict(scenes=sum(len(r["scenes"]) for r in receipts.values()),rgb_renders=sum(r["native_rgb_renders"] for r in receipts.values()),
        segmentation_renders=sum(r["native_segmentation_renders"] for r in receipts.values()),dynamics_steps=0,
        locked_gate_sha256=hashlib.sha256((path/"locked_gate.json").read_bytes()).hexdigest(),
        full_vs_contract64_paired_gain=gain,full_vs_contract64_paired_loss=loss,
        two_view_report_losses=sum(r["report"] and not s["report"] for r,s in zip(f["reports"],two["reports"])),
        combined_absent_stress=dict(n=absent,false_reports=false,wilson95=wilson(false,absent)))
def montage(path,out):
    scenes=[];detections={}
    for s in ("test","negative_stress"):
        rec=json.loads((path/f"{s}_scene_receipts.json").read_text())
        ds=json.loads((path/f"{s}_detections.json").read_text())
        detections.update({(x["seed"],x["frame"]):x for x in ds})
        for f in sorted(set(x["family"] for x in rec["scenes"])):
            scenes.append(next(x for x in rec["scenes"] if x["family"]==f))
    cols=2;w=640;h=260
    canvas=Image.new("RGB",(cols*w,((len(scenes)+cols-1)//cols)*h+70),"#f4f5f6");draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype("DejaVuSans.ttf",16);title=ImageFont.truetype("DejaVuSans-Bold.ttf",22)
    except OSError:font=ImageFont.load_default();title=font
    draw.text((16,13),"Virtual rescue-marker benchmark | fixed first scene per family, frame 1",fill="#10263a",font=title)
    lock=json.loads((path/"locked_gate.json").read_text())["resolutions"]
    draw.text((16,40),"Green = decoded ID 7 pose candidate; captions use frozen gate. 64x64 enlarged for display.",fill="#40576c",font=font)
    for idx,s in enumerate(scenes):
        x=(idx%cols)*w;y=70+(idx//cols)*h
        with np.load(path/s["shard"],allow_pickle=False) as z:rgb=z["rgb"][s["shard_index"],1].copy()
        rr=detections[(s["seed"],1)]
        image=Image.fromarray(rgb);d=ImageDraw.Draw(image)
        p=rr["detections"]["full"]["pose"]
        if p:d.line([tuple(a) for a in p["corners_px"]]+[tuple(p["corners_px"][0])],fill="#2fffab",width=2)
        canvas.paste(image,(x+6,y+17))
        low,_=observation(rgb,"contract64");im=Image.fromarray(low).resize((200,200),Image.Resampling.NEAREST)
        canvas.paste(im,(x+334,y+32))
        a=relative_report(rr["detections"]["full"],lock["full"]["selected_gate"])
        b=relative_report(rr["detections"]["contract64"],lock["contract64"]["selected_gate"])
        draw.text((x+6,y),f'{s["family"]} | scene {s["seed"]} | visible={rr["visible_fraction"]:.0%}',fill="#10263a",font=font)
        draw.text((x+335,y+235),f'64x64: {"report" if b else "no report"}',fill="#10263a",font=font)
        draw.text((x+6,y+241),f'320x240: {"report" if a else "no report"}',fill="white",font=font)
    out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--path",type=Path,required=True);p.add_argument("--montage",type=Path);a=p.parse_args()
    q=summary(a.path);(a.path/"summary.json").write_text(json.dumps(q,indent=2)+"\n");print(q)
    if a.montage:montage(a.path,a.montage)
