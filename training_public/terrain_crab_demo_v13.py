# SPDX-License-Identifier: Apache-2.0
"""Exact selected independent original-first-gap replay from normal reset."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_crab_entry_v13 as crab
SEED=14244
def run(cache,ref,receipt,out):
    cache=ensure_assets(cache);ref=fetch_reference(ref)
    expected=next(t for t in json.loads(receipt.read_text())["test"]["analytic"]["trials"] if t["seed"]==SEED);assert expected["success"]
    with np.load(ROOT/"models/terrain_motion_model_v11.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    fs=[];holder=[];orig=crab.GapProbe
    class RenderGap(orig):
        def advance(self):
            super().advance()
            if self.t%2==0:
                if not hasattr(self,"renderer"):
                    self.renderer=mujoco.Renderer(self.model,height=430,width=768);self.cam=mujoco.MjvCamera()
                    self.cam.lookat[:]=[.92,-.05,.13];self.cam.distance=3.15;self.cam.azimuth=95;self.cam.elevation=-62
                    self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
                self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
                im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im);d.rectangle((0,0,767,56),fill=(18,31,47))
                d.text((13,8),"NORMAL RESET TO FIRST ORIGINAL GAP | selected fixed test",font_size=18,fill="white")
                d.text((13,32),f"Sim {self.data.time:.2f}s   body edge {self.max_edge:.3f}/.800m   contact {self.peak_force:.2f}N",font_size=14,fill="white")
                fs.append(np.asarray(im))
    crab.GapProbe=RenderGap
    try:r=crab.worker((cache,ref,SEED,"analytic",w))
    finally:
        crab.GapProbe=orig
        if holder:holder[0].renderer.close()
    assert r==expected and r["success"],"native replay mismatch"
    out.parent.mkdir(parents=True,exist_ok=True);fps=25;p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","768x430","-r","25","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","25",str(out)],stdin=subprocess.PIPE)
    for im in fs:p.stdin.write(im.tobytes())
    final=Image.fromarray(fs[-1]);d=ImageDraw.Draw(final);d.rectangle((10,396,758,426),fill=(18,31,47));d.text((20,401),"FIRST GAP REACHED AND STOPPED — NOT FULL ROUTE",font_size=17,fill="white")
    for _ in range(fps):p.stdin.write(np.asarray(final).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"scope":"selected actual independent fixed terrain first gap from normal reset; no whole route","seed":SEED,"native_substeps":r["native_substeps"],"peak_body_edge_m":r["peak_body_edge_m"],"peak_obstacle_force_N":r["peak_obstacle_force_N"],"initial_xy":r["initial_xy"],"final_xy":r["final_xy"],"exact_receipt":True,"duration_s":(len(fs)+fps)/fps},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--receipt",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.receipt,a.output)
