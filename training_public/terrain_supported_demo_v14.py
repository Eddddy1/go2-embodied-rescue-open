# SPDX-License-Identifier: Apache-2.0
"""Replay an actual measured second-gap continuation; never generate a staged motion."""
import argparse,gzip,json,subprocess
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_supported_continuation_v14 as v

def run(cache,ref,receipts,out,split,arm,seed):
    cache=ensure_assets(cache);ref=fetch_reference(ref)
    expected=next(r for r in v.read_archive(receipts,split,arm) if r["seed"]==seed)
    assert expected["success"],"must replay a measured success"
    frames=[];holder=[];orig=v.GapProbe
    class RenderGap(orig):
        def advance(self):
            super().advance()
            if self.t%3!=0:return
            if not hasattr(self,"renderer"):
                self.renderer=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera()
                self.cam.lookat[:]=[1.68,-.05,.12];self.cam.distance=4.9;self.cam.azimuth=95;self.cam.elevation=-64
                self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
            im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im)
            d.rectangle((0,0,639,48),fill=(18,31,47))
            d.text((10,5),f"CONTINUOUS TWO-GAP NATIVE REPLAY | {split} seed {seed}",font_size=15,fill="white")
            d.text((10,26),f"Sim {self.data.time:.2f}s | X {self.data.qpos[0]:.2f}m | edge {self.max_edge:.3f}/.800m | contact {self.peak_force:.2f}N",font_size=12,fill="white")
            frames.append(np.asarray(im))
    v.GapProbe=RenderGap
    try:r=v.worker((cache,ref,seed,arm))
    finally:
        v.GapProbe=orig
        if holder:holder[0].renderer.close()
    assert r==expected,"native receipt mismatch"
    out.parent.mkdir(parents=True,exist_ok=True)
    fps=50/3;p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","27",str(out)],stdin=subprocess.PIPE)
    for im in frames:p.stdin.write(im.tobytes())
    end=Image.fromarray(frames[-1]);d=ImageDraw.Draw(end);d.rectangle((10,326,630,355),fill=(18,31,47))
    d.text((20,333),"TWO ORIGINAL BOXES PASSED — NOT COMPLETE RESCUE",font_size=14,fill="white")
    for _ in range(17):p.stdin.write(np.asarray(end).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"split":split,"arm":arm,"seed":seed,"native_substeps":r["native_substeps"],"exact_receipt":True,
        "duration_s":(len(frames)+17)/fps,"initial_xy":r["initial_xy"],"final_xy":r["final_xy"],"handoff":r["handoff"],
        "peak_body_edge_m":r["peak_body_edge_m"],"peak_obstacle_force_N":r["peak_obstacle_force_N"],"scope":"actual simulation from normal reset through both original tall boxes, no reset; not full rescue"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--receipts",type=Path,default=ROOT/"evidence/terrain_supported_continuation_v14");p.add_argument("--output",type=Path,required=True);p.add_argument("--split",required=True);p.add_argument("--arm",required=True);p.add_argument("--seed",type=int,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.receipts,a.output,a.split,a.arm,a.seed)
