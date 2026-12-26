# SPDX-License-Identifier: Apache-2.0
"""Silent actual heldout native learned high-level selector first-passage diagnostic replay."""
import argparse,json,lzma,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_success_selector_v32 as m
def run(cache,ref,report,weight,out):
    cache=ensure_assets(cache);ref=fetch_reference(ref);rec=json.loads(lzma.decompress(report.read_bytes()));old=next(q for q in rec["trials"] if q["arm"]=="learned" and q["first_status"]=="SUCCESS" and q["status"]=="SECOND_TIMEOUT" and q["first_feedback"]["learned_controls"]>0 and q["numeric_valid"]);frames=[];holder=[];base=m.v21.CourseProbe
    class Render(base):
        def advance(self):
            super().advance()
            if self.t%3:return
            if not holder:
                self.rend=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.8,0.,.1];self.cam.distance=5.0;self.cam.azimuth=90;self.cam.elevation=-65
                self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.rend.update_scene(self.data,camera=self.cam,scene_option=self.opt);im=Image.fromarray(self.rend.render().copy());d=ImageDraw.Draw(im)
            d.rectangle((0,0,639,51),fill=(15,28,42));d.text((8,3),f"V32 TEST {old['seed']} | {old['domain']} | learned alpha",font_size=15,fill="white");d.text((8,26),f"t {self.data.time:.2f}s | x {self.data.qpos[0]:.2f}m | y {self.data.qpos[1]:.2f}m | {self.course_phase}",font_size=13,fill="white");frames.append(np.asarray(im).copy())
    m.v21.CourseProbe=Render
    try:r=m.worker((cache,ref,old["seed"],old["domain"],"learned","test",out.parent,weight))
    finally:
        m.v21.CourseProbe=base
        for e in holder:e.rend.close()
    assert r==old,"native heldout receipt mismatch"
    p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","28",str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);dr=ImageDraw.Draw(im);dr.rectangle((0,325,639,359),fill=(110,60,12));dr.text((12,335),"FIRST PASS | SECOND TIMEOUT | ACTIVE LEARNED SELECTOR | NOT PROMOTED",font_size=12,fill="white")
    for _ in range(16):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":r["seed"],"domain":r["domain"],"arm":r["arm"],"exact_native_receipt":True,"status":r["status"],"first_status":r["first_status"],"native_substeps":r["native_substeps"],"goal_distance_m":r["goal_distance"],"peak_edge_m":r["peak_body_edge_m"],"peak_obstacle_N":r["peak_obstacle_force_N"],"first_feedback":r["first_feedback"],"duration_s":(len(frames)+16)/(50/3),"scope":"selected actual heldout active learned selector first-pass then second-timeout replay; no goal completion, hardware or promotion claim"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--report",type=Path,default=ROOT/"evidence/success_selector_v32/test.json.xz");p.add_argument("--model",type=Path,default=ROOT/"models/terrain_success_selector_v32.npz");p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.report,a.model,a.output)
