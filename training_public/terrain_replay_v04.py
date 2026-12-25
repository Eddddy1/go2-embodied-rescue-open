# SPDX-License-Identifier: Apache-2.0
"""Render one previously measured irregular-terrain reference rollout."""
import argparse,json,subprocess
from pathlib import Path
import mujoco
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.rough_reference_guided_v04 import GuidedReference
def run(out,receipt,cache,reference,seed):
    path=fetch_reference(reference);cache=ensure_assets(cache)
    e=GuidedReference(cache,"irregular",path,"type_FLFRRLRR")
    e.set_gains({"cross_gain":1.2,"yaw_gain":1.8,"cross_limit":.4,"integral_gain":.45})
    e.reset(seed=seed);m,d=e.model,e.data
    renderer=mujoco.Renderer(m,width=640,height=360)
    proc=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","640x360","-framerate","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p",str(out)],stdin=subprocess.PIPE)
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[1.8,0,.15];cam.distance=5.2;cam.azimuth=135;cam.elevation=-25
    try:
        while True:
            _,_,term,trunc,info=e.step(np.zeros(15,np.float32))
            if e.t%2==0:
                renderer.update_scene(d,camera=cam);proc.stdin.write(renderer.render().tobytes())
            if term or trunc:break
    finally:
        renderer.close();proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("video writer")
    receipt.write_text(json.dumps({"seed":seed,"arm":"rough_measured","terrain":"irregular",**info},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--receipt",type=Path,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04")
    a=p.parse_args();run(a.output,a.receipt,a.cache,a.reference_cache,a.seed)
