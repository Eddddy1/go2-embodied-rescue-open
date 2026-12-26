# SPDX-License-Identifier: Apache-2.0
"""Selected retained success from v18 normal-start exploratory test."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_domain_gate_v18 as v
def render(cache,ref,receipt,out):
    cache=ensure_assets(cache);ref=fetch_reference(ref);seed=18202;domain="nominal";arm="integrated"
    expected=next(x for x in v.read_rows(receipt,"test",arm) if x["seed"]==seed)
    prior=next(x for x in v.read_rows(receipt,"test","baseline") if x["seed"]==seed)
    assert expected["success"] and prior["success"] and expected["interventions"]["snag"]>0
    frames=[];holder=[];orig=v.DomainProbe
    class RenderProbe(orig):
        def advance(self):
            super().advance()
            if self.t%3:return
            if not hasattr(self,"renderer"):
                self.renderer=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.68,-.05,.12];self.cam.distance=4.9;self.cam.azimuth=95;self.cam.elevation=-64;self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
            im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im);d.rectangle((0,0,639,50),fill=(18,31,47))
            d.text((10,5),"V18 TEST 18202 | integrated, retained success",font_size=15,fill="white")
            d.text((10,26),f"t {self.data.time:.2f}s | X {self.data.qpos[0]:.2f}m | skill {self.active_kind or 'none'} | edge {self.max_edge:.3f}m",font_size=12,fill="white")
            frames.append(np.asarray(im))
    v.DomainProbe=RenderProbe
    try:r=v.worker((cache,ref,seed,domain,arm))
    finally:
        v.DomainProbe=orig
        if holder:holder[0].renderer.close()
    assert r==expected,"native replay mismatch"
    out.parent.mkdir(parents=True,exist_ok=True);fps=50/3
    p=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","27",str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);d=ImageDraw.Draw(im);d.rectangle((10,326,630,355),fill=(18,31,47));d.text((16,333),"BOTH ARMS SUCCEED; NOT AN IMPROVEMENT CLAIM",font_size=14,fill="white")
    for _ in range(17):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":seed,"domain":domain,"arm":arm,"exact_receipt":True,"duration_s":(len(frames)+17)/fps,"native_substeps":r["native_substeps"],
         "peak_body_edge_m":r["peak_body_edge_m"],"peak_obstacle_force_N":r["peak_obstacle_force_N"],"interventions":r["interventions"],"events":r["events"],"initial_xy":r["initial_xy"],"final_xy":r["final_xy"],"second_trace_sha256":r["second_trace_sha256"],"baseline_also_success":True,"scope":"retained nominal test success, not higher test rate and not full rescue"},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--receipt",type=Path,default=ROOT/"evidence/domain_gate_v18");p.add_argument("--output",type=Path,required=True);a=p.parse_args();render(a.cache,a.reference_cache,a.receipt,a.output)
