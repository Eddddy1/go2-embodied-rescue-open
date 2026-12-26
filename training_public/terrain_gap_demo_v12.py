# SPDX-License-Identifier: Apache-2.0
"""Silent exact native replay of one isolated original-geometry successful gap.
Robot is explicitly initialized at gap entry; not a full-route demonstration.
"""
import argparse,json,subprocess
from pathlib import Path
import mujoco,numpy as np
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_gap_probe_v12 as gap
SEED=13801;OBSTACLE=0;SIDE=-1
def run(cache,ref,receipt,out):
    cache=ensure_assets(cache);path=fetch_reference(ref);expected=next(r for r in json.loads(receipt.read_text())["trials"] if (r["seed"],r["obstacle"],r["side"])==(SEED,OBSTACLE,SIDE))
    assert expected["success"]
    frames=[];holder=[];original=gap.GapProbe
    class RenderGap(original):
        def advance(self):
            super().advance()
            if self.t%2==0:
                if not hasattr(self,"renderer"):
                    self.renderer=mujoco.Renderer(self.model,height=430,width=768)
                    self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.32,-.08,.15];self.cam.azimuth=95;self.cam.elevation=-65;self.cam.distance=2.65
                    self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
                self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
                im=Image.fromarray(self.renderer.render().copy());draw=ImageDraw.Draw(im)
                draw.rectangle((0,0,767,55),fill=(19,30,46))
                draw.text((15,8),"ORIGINAL FIRST GAP | initialized at entrance, no push",font_size=18,fill="white")
                draw.text((15,32),f"Sim {self.data.time:.2f}s | body edge {self.max_edge:.3f}/0.800m | obstacle force {self.peak_force:.2f}N",font_size=14,fill="white")
                frames.append(np.asarray(im))
    gap.GapProbe=RenderGap
    try:r=gap.trial((cache,path,SEED,OBSTACLE,SIDE))
    finally:
        gap.GapProbe=original
        if holder:holder[0].renderer.close()
    assert r==expected and r["success"]
    out.parent.mkdir(parents=True,exist_ok=True);fps=25
    cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","768x430","-r","25","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","25",str(out)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for frame in frames:p.stdin.write(frame.tobytes())
    final=Image.fromarray(frames[-1]);draw=ImageDraw.Draw(final);draw.rectangle((10,397,758,425),fill=(19,30,46));draw.text((20,403),"ISOLATED GAP SUCCESS | not a complete rescue route",font_size=15,fill="white")
    for _ in range(fps):p.stdin.write(np.asarray(final).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"scope":"actual exact replay of isolated successful entry pose; not full route","seed":SEED,"obstacle":OBSTACLE,"side":SIDE,"native_substeps":r["native_substeps"],"peak_body_edge_m":r["peak_body_edge_m"],"peak_obstacle_force_N":r["peak_obstacle_force_N"],"fps":fps,"duration_s":(len(frames)+fps)/fps,"exact_receipt":True},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--receipt",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.receipt,a.output)
