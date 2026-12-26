# SPDX-License-Identifier: Apache-2.0
"""Exact native v15 heldout two-gap replay, bounded low-level residual diagnostic."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_foot_branch_v15 as v
from training_public.terrain_foot_receipts_v15 import read
def run(cache,ref,receipts,out,seed):
    cache=ensure_assets(cache);ref=fetch_reference(ref)
    expected=next(r for r in read(receipts,"test_heuristic") if r["seed"]==seed)
    assert expected["success"]
    frames=[];holder=[];orig=v.FootProbe
    class RenderFoot(orig):
        def advance(self):
            super().advance()
            if self.t%3!=0:return
            if not hasattr(self,"renderer"):
                self.renderer=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.68,-.05,.12];self.cam.distance=4.9;self.cam.azimuth=95;self.cam.elevation=-64
                self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
            img=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(img)
            d.rectangle((0,0,639,50),fill=(18,31,47));d.text((10,5),f"V15 TEST {seed} | actual heuristic foot residual",font_size=15,fill="white")
            d.text((10,26),f"t {self.data.time:.2f}s | body X {self.data.qpos[0]:.2f}m | residual {np.max(np.abs(self.last_delta)):.3f}rad | edge {self.max_edge:.3f}m",font_size=12,fill="white")
            frames.append(np.asarray(img))
    v.FootProbe=RenderFoot
    try:r,_=v.worker((cache,ref,seed,"heuristic",None))
    finally:
        v.FootProbe=orig
        if holder:holder[0].renderer.close()
    assert r==expected,"native receipt mismatch"
    out.parent.mkdir(parents=True,exist_ok=True);fps=50/3
    p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","27",str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    end=Image.fromarray(frames[-1]);draw=ImageDraw.Draw(end);draw.rectangle((10,326,630,355),fill=(18,31,47))
    draw.text((18,333),"ACTUAL TWO-GAP SUCCESS | HEURISTIC, NOT PROMOTED",font_size=14,fill="white")
    for _ in range(17):p.stdin.write(np.asarray(end).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":seed,"split":"test","arm":"heuristic","exact_receipt":True,"duration_s":(len(frames)+17)/fps,
      "native_substeps":r["native_substeps"],"peak_body_edge_m":r["peak_body_edge_m"],"peak_obstacle_force_N":r["peak_obstacle_force_N"],
      "nonzero_residual_controls":r["diagnostics"]["nonzero_residual_controls"],"initial_xy":r["initial_xy"],"final_xy":r["final_xy"],"second_trace_sha256":r["second_trace_sha256"],"scope":"selected original fixed terrain test from normal reset; no full rescue or learned policy claim; heuristic not promoted"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--receipts",type=Path,default=ROOT/"evidence/foot_branch_v15");p.add_argument("--seed",type=int,default=15568);p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.receipts,a.output,a.seed)
