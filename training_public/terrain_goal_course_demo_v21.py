# SPDX-License-Identifier: Apache-2.0
"""Exact replay of a selected actual full navigation-course heldout success."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v
def render(cache,ref,receipt,out,seed=21282,arm="v18"):
    cache=ensure_assets(cache);ref=fetch_reference(ref)
    expected=next(x for x in v.read_rows(receipt,"test",arm) if x["seed"]==seed)
    prior=next(x for x in v.read_rows(receipt,"test","baseline") if x["seed"]==seed)
    domain=expected["domain"];assert expected["success"] and not prior["success"]
    frames=[];holder=[];orig=v.CourseProbe
    class Render(orig):
        def advance(self):
            super().advance()
            if self.t%3:return
            if not hasattr(self,"renderer"):
                self.renderer=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.78,-.04,.12];self.cam.distance=5.3;self.cam.azimuth=95;self.cam.elevation=-64;self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
            im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im);d.rectangle((0,0,639,50),fill=(18,31,47))
            d.text((10,4),f"V21 TEST {seed} | {domain} | {arm} diagnostic",font_size=15,fill="white")
            d.text((10,25),f"t {self.data.time:.2f}s | X {self.data.qpos[0]:.2f}m | {self.course_phase} | skill {self.active_kind or 'none'}",font_size=12,fill="white")
            frames.append(np.asarray(im))
    v.CourseProbe=Render
    try:r=v.worker((cache,ref,seed,domain,arm))
    finally:
        v.CourseProbe=orig
        if holder:holder[0].renderer.close()
    assert r==expected,"native replay mismatch"
    out.parent.mkdir(parents=True,exist_ok=True);fps=50/3
    p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","27",str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);d=ImageDraw.Draw(im);d.rectangle((10,326,630,355),fill=(18,31,47));d.text((16,333),"ORIGINAL GOAL REACHED | SELECTED TEST | NOT RESCUE",font_size=14,fill="white")
    for _ in range(17):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":seed,"domain":domain,"arm":arm,"exact_receipt":True,"duration_s":(len(frames)+17)/fps,
        "native_substeps":r["native_substeps"],"peak_body_edge_m":r["peak_body_edge_m"],"peak_obstacle_force_N":r["peak_obstacle_force_N"],
        "initial_xy":r["initial_xy"],"final_xy":r["final_xy"],"goal_distance":r["goal_distance"],"goal_stable_controls":r["goal_stable_controls"],"v18_interventions":r["v18_interventions"],
        "baseline_status":prior["status"],"second_trace_sha256":r["second_trace_sha256"],"goal_trace_sha256":r["goal_trace_sha256"],
        "scope":"actual selected heldout complete navigation course; strict overall gate failed, not rescue mission"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--receipt",type=Path,default=ROOT/"evidence/goal_course_v21");p.add_argument("--output",type=Path,required=True);a=p.parse_args();render(a.cache,a.reference_cache,a.receipt,a.output)
