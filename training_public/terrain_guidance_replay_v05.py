# SPDX-License-Identifier: Apache-2.0
"""Render a paired, already-measured guidance holdout; simulation only."""
import argparse,json,subprocess
from pathlib import Path
import mujoco
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.rough_reference_guided_v04 import GuidedReference
from training_public.terrain_distill_v04 import C as PRIOR
from training_public.terrain_guidance_v05 import Decoupled,C

def run(output,receipt,cache,ref,checkpoint,seed,mode):
    from PIL import Image,ImageDraw,ImageFont
    if seed not in C["test"][mode]:raise ValueError("only measured test cases")
    cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(checkpoint,allow_pickle=False) as z:p=z["params"]
    b=GuidedReference(cache,mode,path,PRIOR["joint_order"]);b.set_gains(PRIOR["shared_guidance"])
    a=Decoupled(cache,mode,path,p);envs=(b,a)
    for e in envs:e.reset(seed=seed)
    renderers=[mujoco.Renderer(e.model,width=480,height=360) for e in envs]
    opt=mujoco.MjvOption();opt.geomgroup[5]=1  # ray-scanned floor/strips are group 5, hidden by default
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[1.75,0,.12];cam.distance=5.4;cam.azimuth=135;cam.elevation=-28
    proc=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","960x408","-framerate","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(output)],stdin=subprocess.PIPE)
    done=[False,False];info=[{},{}];frame=0;font=ImageFont.load_default(size=15)
    try:
        while not all(done):
            for i,e in enumerate(envs):
                if not done[i]:
                    _,_,term,trunc,info[i]=e.step(np.zeros(15,np.float32));done[i]=term or trunc
            frame+=1
            if frame%2==0:
                canvas=Image.new("RGB",(960,408),(18,26,39));draw=ImageDraw.Draw(canvas)
                for i,(e,r) in enumerate(zip(envs,renderers)):
                    r.update_scene(e.data,camera=cam,scene_option=opt);canvas.paste(Image.fromarray(r.render()),(480*i,48))
                    name=("v0.4 measured reference","v0.5 decoupled guidance")[i]
                    draw.text((480*i+10,6),name,fill=(240,245,255),font=font)
                    draw.text((480*i+10,26),f"seed {seed} | {e.t*.02:.2f} s | {info[i].get('status','RUNNING')}",fill=(172,204,231),font=font)
                proc.stdin.write(canvas.tobytes())
    finally:
        for r in renderers:r.close()
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("video encode")
    receipt.write_text(json.dumps({"selected_paired_replay_only":True,"seed":seed,"terrain":mode,"reference":info[0],"decoupled":info[1]},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--terrain",choices=("fixed","perturbed","irregular"),default="irregular")
    a=p.parse_args();run(a.output,a.receipt,a.cache,a.reference_cache,a.checkpoint,a.seed,a.terrain)
