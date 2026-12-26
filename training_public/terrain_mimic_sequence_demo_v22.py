# SPDX-License-Identifier: Apache-2.0
"""Actual silent continuous native heldout projected sequence replay."""
import argparse,json,lzma,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public import terrain_mimic_sequence_v22 as v
def run(cache,report,out):
    cache=ensure_assets(cache);rep=json.loads(lzma.decompress(report.read_bytes()));old=next(r for r in rep["trials"] if r["arm"]=="projected" and r["success_6"]);frames=[];holder=[]
    tick=0
    def callback(r,c,k,phase):
        nonlocal tick
        tick+=1
        if tick%5:return
        if not holder:
            renderer=mujoco.Renderer(r.m,height=360,width=640);cam=mujoco.MjvCamera();cam.lookat[:]=[.20,0.,.15];cam.distance=1.55;cam.azimuth=135;cam.elevation=-30;holder.extend([renderer,cam])
        renderer,cam=holder;renderer.update_scene(r.d,camera=cam);im=Image.fromarray(renderer.render().copy());d=ImageDraw.Draw(im)
        d.rectangle((0,0,639,52),fill=(15,28,42));d.text((8,4),f"V22 | HELDOUT {old['scene'].upper()} | STEP {k+1}/6 | {phase}",font_size=15,fill="white")
        d.text((8,26),f"continuous t {tick*.02:.2f}s | body x {r.d.qpos[0]:.3f}m | no pose reset",font_size=12,fill="white");frames.append(np.asarray(im).copy())
    try:r,_=v.sequence(cache,old["seed"],old["scene"],old["arm"],callback=callback)
    finally:
        if holder:holder[0].close()
    assert r["trace_sha256"]==old["trace_sha256"] and r["success_6"]
    out.parent.mkdir(parents=True,exist_ok=True);p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","10","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","29",str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":r["seed"],"scene":r["scene"],"trace_sha256":r["trace_sha256"],"exact_replay":True,"complete_steps":r["complete_steps"],"progress_m":r["progress_m"],"risk":r["risk"],"duration_s":len(frames)/10.,"scope":"isolated heldout continuous native sequence, not full course/hardware"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--report",type=Path,default=ROOT/"evidence/mimic_sequence_v22/test_pad.json.xz");p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.report,a.output)
