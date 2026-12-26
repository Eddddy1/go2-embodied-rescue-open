# SPDX-License-Identifier: Apache-2.0
"""Silent exact matched-onset native v17 replay, frozen versus learned."""
import argparse,gzip,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_snag_release_v17 as v
def run(cache,ref,report,out,seed):
    cache=ensure_assets(cache);ref=fetch_reference(ref);r=json.loads(gzip.decompress(report.read_bytes()))
    row=next(x for x in r["trials"] if x["seed"]==seed);c=row["captures"][0];state=np.array(c["state"],np.float64);assert v.digest(state)==c["state_sha256"]
    s=((state,np.array(c["reference_last"],np.float32),np.array(c["last"]),np.array(c["cmd"]),c["t"],c["substeps"],c["edge"],c["peak_obstacle_force_N"]),c["numeric_peak"],c["max_contact"],np.array(c["warnings"]))
    videos=[];receipt=[]
    for arm in (0,2):
        e=v.build(cache,ref,seed);frames=[];renderer=mujoco.Renderer(e.model,height=360,width=480);cam=mujoco.MjvCamera();cam.lookat[:]=[2.20,-.1,.18];cam.distance=2.9;cam.azimuth=80;cam.elevation=-48
        opt=mujoco.MjvOption();opt.geomgroup[5]=1
        orig=e.advance
        def capture():
            orig()
            if (e.t-c["t"])%3:return
            renderer.update_scene(e.data,camera=cam,scene_option=opt);img=Image.fromarray(renderer.render().copy());d=ImageDraw.Draw(img)
            d.rectangle((0,0,479,52),fill=(15,28,42));d.text((8,5),f"{'FROZEN' if arm==0 else 'LEARNED'} | mode {v.MODES[c['actions'][arm]]}",font_size=14,fill="white")
            d.text((8,25),f"t {(e.t-c['t'])*.02:.2f}s | x {e.data.qpos[0]:.3f}m | {v.LEGS[c['snag_leg']]} snag {v.strip_snag(e)[c['snag_leg']]:.1f}N",font_size=12,fill="white")
            frames.append(np.asarray(img).copy())
        e.advance=capture
        try:q=v.rollout(e,s,c["snag_leg"],c["actions"][arm])
        finally:renderer.close()
        assert q["trace_sha256"]==c["branches"][arm]["trace_sha256"];videos.append(frames);receipt.append({"arm":arm,"trace_sha256":q["trace_sha256"],"progress_m":q["progress_m"],"success":q["success"],"strip_rear_clear":q["strip_rear_clear"]})
    n=max(map(len,videos));out.parent.mkdir(parents=True,exist_ok=True)
    pipe=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x360","-r","50/3","-i","-","-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","27",str(out)],stdin=subprocess.PIPE)
    for i in range(n+12):
        frame=np.concatenate([v[min(i,len(v)-1)] for v in videos],axis=1)
        if i>=n:
            im=Image.fromarray(frame);d=ImageDraw.Draw(im);d.rectangle((0,325,959,359),fill=(15,28,42));d.text((10,334),"SELECTED VALIDATION EXAMPLE | CONDITIONAL MATCHED ONSET | NOT PROMOTED",font_size=14,fill="white");frame=np.asarray(im)
        pipe.stdin.write(frame.tobytes())
    pipe.stdin.close();assert pipe.wait()==0
    out.with_suffix(".json").write_text(json.dumps({"seed":seed,"scope":"selected validation native onset replay, not full route or reliable learned skill","exact_replay":True,"arms":receipt,"duration_s":(n+12)/(50/3)},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");p.add_argument("--reference-cache",type=Path,default=ROOT/".asset_cache/rough_reference_v04");p.add_argument("--report",type=Path,default=ROOT/"evidence/terrain_snag_release_validation_v17.json.gz");p.add_argument("--seed",type=int,default=170948);p.add_argument("--output",type=Path,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.report,a.output,a.seed)
