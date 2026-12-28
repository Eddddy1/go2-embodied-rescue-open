# SPDX-License-Identifier: Apache-2.0
"""Exact actual native 2 Hz replay of one labeled joint-report/goal example.
It is a repeat of a selected test route, not an extra independent success.
"""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from training_public import nav_v01 as old,nav_memory_v64 as v64
from training_public.nav_censor_v82 import CensorTracker,DOMAINS
from training_public.rescue_marker_pan_v169 import make_model,NativeCamera
from training_public.rescue_marker_pan_report_v171 import DIRECTIONS,selected_view,read
from training_public.rescue_marker_motion_v166 import Trace
from benchmark.physics_benchmark import policy_session
from benchmark.fetch_assets import ensure_assets

def replay(cache,path,video,seed=17107):
    prior=next(r for r in read(path/"test_rows.json.gz") if r["layout_seed"]==seed)
    rs=prior["robot_seed"];boxes,goal=v64.family(seed);m,meta=make_model(cache,seed,rs,"video",boxes,goal)
    cam=NativeCamera(m,meta);trace=Trace();tracker=CensorTracker("censor");physical={};policy=policy_session(cache)
    video.parent.mkdir(parents=True,exist_ok=True)
    writer=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","960x288","-framerate","2","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
    frames=[];times=0
    try:font=ImageFont.truetype("DejaVuSans.ttf",15)
    except OSError:font=ImageFont.load_default()
    def control(scan,pos,yaw,goal,cmd):
        replacement=tracker(scan,pos,yaw,goal,cmd);trace.put("command",replacement);return replacement
    def observe(tick,d,xy,yaw):
        nonlocal times
        canvas=Image.new("RGB",(960,288),"#182733");draw=ImageDraw.Draw(canvas);reports=[]
        for i,view in enumerate(DIRECTIONS):
            f,rgb,vis,clear=cam.capture(d,tick,xy,yaw,view);frames.append(f)
            x=i*320;canvas.paste(Image.fromarray(rgb),(x,22));rep=bool(f["report"]);reports.append(rep)
            draw.text((x+3,3),f"{view.upper()} | locked report: {'YES' if rep else 'NO'}",font=font,fill="#95efbc" if rep else "white")
            if selected_view(tick)==view:draw.rectangle((x+1,23,x+318,260),outline="#ffcb66",width=3)
        draw.text((5,269),f"t={tick/10:04.1f}s | 2 Hz actual frames; yellow=cyclic choice | simulated instrumented marker | physical path unchanged",font=font,fill="white")
        writer.stdin.write(np.asarray(canvas).tobytes());times+=1
    noise,drop=DOMAINS[prior["domain"]]
    try:
        row=old.rollout(m,policy,None,f"pan_{seed}",rs,"heuristic",goal_override=goal,start_offset_m=.10,initial_yaw_range=.25,
            timeout_s=v64.TIMEOUT,range_noise_m=noise,range_dropout=drop,navigation_override=control,physics_receipt=physical,
            range_observer=trace.ranges,pose_audit_observer=trace.pose,dynamics_audit_observer=trace.dynamics,camera_audit_observer=observe)
    finally:
        cam.close();writer.stdin.close();assert writer.wait()==0
    check=dict(trace=trace.result()==prior["trace"],physics=physical==prior["physics"],status=row["status"]==prior["status"],
        rgb_mask_all=len(frames)==len(prior["frames"]) and all((a["rgb_sha"],a["visible_mask_sha"],a["clear_mask_sha"])==(b["rgb_sha"],b["visible_mask_sha"],b["clear_mask_sha"]) for a,b in zip(frames,prior["frames"])))
    if not all(check.values()):raise RuntimeError(check)
    return dict(seed=seed,robot_seed=rs,selected_example=True,independent=False,status=row["status"],native_steps=physical["native_steps"],
        numeric_valid=physical["numeric_valid"] and not any(physical["warnings"]),native_rgb_renders=len(frames),native_segmentation_renders=2*len(frames),
        video_frames=times,video_fps=2,all_pair_checks=check,scope="actual repeat 2 Hz native virtual optical views; no interpolation, no hardware or person detection")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--path",type=Path,required=True);p.add_argument("--video",type=Path,required=True);a=p.parse_args()
    row=replay(ensure_assets(a.cache),a.path,a.video);(a.path/"selected_replay_receipt.json").write_text(json.dumps(row,indent=2)+"\n");print(row,flush=True)
