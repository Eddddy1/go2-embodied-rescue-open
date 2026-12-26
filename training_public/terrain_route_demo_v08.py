# SPDX-License-Identifier: Apache-2.0
"""Render one disclosed example from the continuous route report, without changing physics."""
import argparse,json,subprocess
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_getup_student_v06 import load
from training_public.terrain_route_replan_v08 import trial_v08
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,required=True);p.add_argument("--report",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);rep=json.loads(a.report.read_text());expected=next(r for r in rep["test"]["v08"]["trials"] if r["success"] and not next(x for x in rep["test"]["v07"]["trials"] if x["seed"]==r["seed"])["success"]);params=rep["config"]["candidates"][rep["selected_candidate"]]
    cache=ensure_assets(a.cache);path=fetch_reference(a.reference_cache);actor=load(ROOT/"models/terrain_getup_student_v06.npz")
    writer=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pixel_format","rgb24","-video_size","960x540","-framerate","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(a.output)],stdin=subprocess.PIPE)
    renderer=None;cam=mujoco.MjvCamera();opt=mujoco.MjvOption();opt.geomgroup[5]=1
    try:font=ImageFont.truetype("DejaVuSans.ttf",22)
    except OSError:font=ImageFont.load_default()
    def frame(e,state):
        nonlocal renderer
        if renderer is None:renderer=mujoco.Renderer(e.model,height=540,width=960)
        cam.lookat[:]=[float(e.data.qpos[0]),0.,.22];cam.distance=2.6;cam.azimuth=90;cam.elevation=-20
        renderer.update_scene(e.data,camera=cam,scene_option=opt)
        im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im)
        draw.rectangle((0,0,960,65),fill=(18,27,39));draw.text((14,8),f"GO2 | v0.8 replan | {state} | t={e.data.time:.2f}s",fill="white",font=font)
        draw.text((14,35),f"Selected newly completed example | seed {expected['seed']} | waypoint {e.wp}/{len(e.waypoints)}",fill=(196,224,255),font=font)
        writer.stdin.write(np.asarray(im).tobytes())
    try:actual=trial_v08(cache,path,actor,rep["route_config"],expected["terrain"],expected["seed"],True,rep["config"]["push"],params,False,frame)
    finally:
        writer.stdin.close();writer.wait()
        if renderer is not None:renderer.close()
    if writer.returncode or any(actual[k]!=expected[k] for k in ("status","events","elapsed_s","final_xy","recovery_receipts")):raise RuntimeError("demo replay mismatch")
    print("Example replay exact",expected["seed"],actual["status"],flush=True)
if __name__=="__main__":main()
