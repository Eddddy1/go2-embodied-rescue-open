# SPDX-License-Identifier: Apache-2.0
"""Silent native replay of one heldout low-pad single leg step."""
import argparse,lzma,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public import terrain_cartesian_step_v19 as v
def run(cache,report,out,seed):
    cache=ensure_assets(cache);rep=json.loads(lzma.decompress(report.read_bytes()));row=next(x for x in rep["trials"] if x["seed"]==seed);old=row["branches"][2]
    m,_,leg,status,*_=v.make_case(cache,seed,True);assert status=="READY";s=np.array(row["state"],np.float64);assert v.digest(s)==row["state_sha256"]
    renderer=mujoco.Renderer(m,height=360,width=640);cam=mujoco.MjvCamera();cam.lookat[:]=[row["layout"]["xy"][0]-.12,row["layout"]["xy"][1]*.5,.18];cam.distance=1.25;cam.azimuth=135 if leg in (0,2) else -135;cam.elevation=-25
    frames=[]
    def callback(r,c):
        if c.tick%3:return
        renderer.update_scene(r.d,camera=cam);im=Image.fromarray(renderer.render().copy());d=ImageDraw.Draw(im)
        d.rectangle((0,0,639,54),fill=(15,28,42));d.text((9,4),f"V19 HELDOUT PAD | {v.LEGS[leg]} | {c.phase}",font_size=16,fill="white")
        load=v.contacts(r.m,r.d,r.feet_order)[0];d.text((9,27),f"t {c.tick*.02:.2f}s | swing load {load[leg]:.1f}N | max lift {c.max_lift:.3f}m | dwell {c.dwell}",font_size=12,fill="white")
        frames.append(np.asarray(im).copy())
    try:q=v.rollout(m,s,leg,old["profile"],old["mode"],callback)
    finally:renderer.close()
    assert q["trace_sha256"]==old["trace_sha256"] and q["success"] and q["on_pad"]
    out.parent.mkdir(parents=True,exist_ok=True)
    pipe=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","26",str(out)],stdin=subprocess.PIPE)
    for frame in frames:pipe.stdin.write(frame.tobytes())
    end=Image.fromarray(frames[-1]);d=ImageDraw.Draw(end);d.rectangle((0,327,639,359),fill=(15,28,42));d.text((9,335),"ACTUAL NATIVE SINGLE LEG STEP | PAD CONTACT | ISOLATED SKILL",font_size=12,fill="white")
    for _ in range(12):pipe.stdin.write(np.asarray(end).tobytes())
    pipe.stdin.close();assert pipe.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":seed,"leg":v.LEGS[leg],"layout":row["layout"],"profile":q["profile"],"trace_sha256":q["trace_sha256"],"exact_replay":True,"success":q["success"],"on_pad":q["on_pad"],"lift_m":q["max_lift_m"],"forward_m":q["final_forward_m"],"dwell":q["dwell"],"duration_s":(len(frames)+12)/(50/3),"scope":"selected heldout pad trial; isolated skill, not route or hardware"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--report",type=Path,default=ROOT/"evidence/terrain_cartesian_step_test_pad_v19.json.xz");p.add_argument("--output",type=Path,required=True);p.add_argument("--seed",type=int,default=191061);a=p.parse_args();run(a.cache,a.report,a.output,a.seed)
