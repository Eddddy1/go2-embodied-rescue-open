# SPDX-License-Identifier: Apache-2.0
"""Silent paired native replay of one held-out isolated turn, not a route demo."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_envelope_v10 import Probe
from training_public import terrain_motion_model_v11 as motion
SEED=12505
def run(cache,ref,source,receipt,out):
    cache=ensure_assets(cache);path=fetch_reference(ref)
    meta=json.loads(receipt.read_text());assert meta["isolated_turn_gate"]
    with np.load(source/"motion_model.npz",allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    frames={};results={};orig=motion.create
    for arm in ("baseline","turn_only"):
        buf=[];holder=[]
        class RenderProbe(Probe):
            def advance(self):
                super().advance()
                if self.t%2==0:
                    renderer=self.renderer
                    self.cam.lookat[:]=[self.center[0],self.center[1],.16]
                    renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
                    frame=renderer.render().copy()
                    image=Image.fromarray(frame);draw=ImageDraw.Draw(image)
                    draw.rectangle((0,0,479,48),fill=(22,33,48))
                    draw.text((12,7),"ANALYTIC" if arm=="baseline" else "LEARNED TURN ONLY",fill="white",font_size=16)
                    draw.text((12,26),f"Simulation {self.data.time:.2f} s   yaw {motion.yaw(self):+.3f} rad",fill="white",font_size=13)
                    buf.append(np.asarray(image))
        def make(c,p,s):
            e=RenderProbe(c,"fixed" if s%2==0 else "irregular",p);e.reset(seed=s);e.substeps=0
            e.renderer=mujoco.Renderer(e.model,height=288,width=480);e.cam=mujoco.MjvCamera()
            e.center=e.data.qpos[:2].copy();e.cam.distance=1.8;e.cam.azimuth=125;e.cam.elevation=-67
            e.opt=mujoco.MjvOption();e.opt.geomgroup[5]=1;holder.append(e);return e
        motion.create=make
        try:r=motion.trial((cache,path,SEED,arm,w))
        finally:
            motion.create=orig
            if holder:holder[0].renderer.close()
        expected=next(x for x in meta["primitives"]["test"][arm]["trials"] if x["seed"]==SEED)
        assert r==expected, (arm,r["trace_sha256"],expected["trace_sha256"])
        results[arm]={"status":r["status"],"heading_error_rad":r["final_heading_error_rad"],"trace_sha256":r["trace_sha256"],"frames":len(buf)}
        frames[arm]=buf
    length=max(map(len,frames.values()));out.parent.mkdir(exist_ok=True,parents=True)
    cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x324","-r","25","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","24",str(out)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i in range(length+25):
        panels=[]
        for arm in ("baseline","turn_only"):
            fs=frames[arm];im=Image.fromarray(fs[min(i,len(fs)-1)]);canvas=Image.new("RGB",(480,324),(18,29,44));canvas.paste(im,(0,0));d=ImageDraw.Draw(canvas)
            end=i>=len(fs)
            t=f"{results[arm]['status']} | final err {results[arm]['heading_error_rad']:.3f} rad" if end else "Held-out isolated turn | same initial seed"
            d.text((12,298),t,fill=(230,238,246),font_size=14);panels.append(np.asarray(canvas))
        p.stdin.write(np.concatenate(panels,axis=1).tobytes())
    p.stdin.close();assert p.wait()==0
    report={"scope":"actual matched native replay, no physics reset, silent, held-out isolated turn not obstacle traversal","seed":SEED,"fps":25,"frame_count":length+25,"duration_s":(length+25)/25,"arms":results,"exact_receipts":True}
    out.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache"/"rough_reference_v04");p.add_argument("--source",type=Path,required=True);p.add_argument("--receipt",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.source,a.receipt,a.output)
