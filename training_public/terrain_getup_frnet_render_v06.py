# SPDX-License-Identifier: Apache-2.0
"""Silent matched visual replay: external frozen PPO versus same-PD direct stand."""
import argparse,subprocess,json
from pathlib import Path
import numpy as np
import torch
import mujoco
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.terrain_getup_frnet_transfer_v06 import TransferEnv,CURLED,extract,load
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path);p.add_argument("--temporary-npz",type=Path);p.add_argument("--student-checkpoint",type=Path);p.add_argument("--receipt",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--seed",type=int,default=60631);p.add_argument("--condition",choices=["side_left","side_right"],default="side_left");a=p.parse_args()
    torch.set_num_threads(1)
    if a.student_checkpoint:
        from training_public.terrain_getup_student_v06 import load as load_student
        if a.checkpoint or a.temporary_npz:p.error("choose either student or external")
        actor=load_student(a.student_checkpoint);label="Native BC student"
    else:
        if not a.checkpoint or not a.temporary_npz:p.error("external checkpoint and temporary NPZ required")
        extract(a.checkpoint,a.temporary_npz);actor=load(a.temporary_npz);label="Frozen companion PPO"
    cache=ensure_assets(a.cache)
    envs=[TransferEnv(cache,a.condition),TransferEnv(cache,a.condition)];obs=[e.reset(seed=a.seed)[0] for e in envs];renderers=[mujoco.Renderer(e.m,height=360,width=640) for e in envs]
    cams=[]
    for e in envs:
        cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[1.,0.,.18];cam.distance=2.15;cam.azimuth=120;cam.elevation=-17;cams.append(cam)
    cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","1280x360","-framerate","25","-i","-","-vf",f"drawtext=text='{label}':x=18:y=15:fontsize=19:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=text='Same-PD direct stand':x=658:y=15:fontsize=19:fontcolor=white:box=1:boxcolor=black@0.6","-an","-c:v","libx264","-pix_fmt","yuv420p",str(a.output)]
    writer=subprocess.Popen(cmd,stdin=subprocess.PIPE);done=[False,False];receipts=[None,None]
    try:
        for t in range(220):
            if t%2==0:
                frames=[]
                for e,r,c in zip(envs,renderers,cams):r.update_scene(e.d,camera=c);frames.append(r.render().copy())
                writer.stdin.write(np.concatenate(frames,axis=1).tobytes())
            for i,e in enumerate(envs):
                if done[i]:continue
                if i==0:
                    with torch.no_grad():action=actor(torch.from_numpy(obs[i])[None])[0].numpy()
                else:action=(DEFAULT-CURLED)/.25
                obs[i],done[i],info=e.source_step(action);receipts[i]=info
    finally:
        for r in renderers:r.close()
        writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError("ffmpeg failed")
    if a.receipt:a.receipt.write_text(json.dumps({"selected_replay":True,"seed":a.seed,"condition":a.condition,"actor":label,"policy":receipts[0],"direct":receipts[1]},indent=2)+"\n")
if __name__=="__main__":main()
