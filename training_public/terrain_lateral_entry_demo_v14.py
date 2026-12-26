# SPDX-License-Identifier: Apache-2.0
"""Render a successful native normal-reset first-gap trial, not whole rescue."""
import argparse,gzip,lzma,json,subprocess
from pathlib import Path
import mujoco,numpy as np,torch
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_lateral_entry_v14 as g
def run(cache,ref,receipt,out,seed):
    opener=lzma.open if receipt.suffix=='.xz' else gzip.open
    report=json.load(opener(receipt,'rt'));p=report['selected'];rows=[r for q in report['development'] if q['params']==p for r in q['trials']]
    for split in ('validation','test'):
        if split in report and 'selected' in report[split]:rows+=report[split]['selected']['trials']
    expected=next(r for r in rows if r['seed']==seed and r['success'])
    cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(ROOT/'models/terrain_motion_model_v11.npz',allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    frames=[];holder=[];original=g.v13.StrictProbe
    class RenderGap(original):
        def advance(self):
            super().advance()
            if self.t%2==0:
                if not hasattr(self,'renderer'):
                    self.renderer=mujoco.Renderer(self.model,height=430,width=768)
                    self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.,-.12,.15];self.cam.azimuth=95;self.cam.elevation=-60;self.cam.distance=3.3
                    self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
                self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
                im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im)
                d.rectangle((0,0,767,55),fill=(19,30,46))
                d.text((15,8),f"V14 YAW-LOCKED FIRST GAP | native seed {seed}, no push",font_size=18,fill="white")
                d.text((15,32),f"Sim {self.data.time:.2f}s | peak body edge {self.max_edge:.3f}/0.800m | obstacle force {self.peak_force:.2f}N",font_size=14,fill="white")
                frames.append(np.asarray(im))
    g.v13.StrictProbe=RenderGap
    try:r=g.trial((cache,path,seed,expected['arm'],p,w))
    finally:
        g.v13.StrictProbe=original
        if holder:holder[0].renderer.close()
    assert r==expected and r['success']
    out.parent.mkdir(parents=True,exist_ok=True);fps=25
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','768x430','-r','25','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','25',str(out)],stdin=subprocess.PIPE)
    for f in frames:proc.stdin.write(f.tobytes())
    final=Image.fromarray(frames[-1]);d=ImageDraw.Draw(final);d.rectangle((10,397,758,425),fill=(19,30,46));d.text((20,403),'FIRST GAP ONLY | selected successful trial, not full route',font_size=15,fill='white')
    for _ in range(fps):proc.stdin.write(np.asarray(final).tobytes())
    proc.stdin.close();assert proc.wait()==0
    out.with_suffix('.json').write_text(json.dumps(dict(scope='exact native replay from normal reset, selected successful first-gap trial, no full route claim',seed=seed,split=next(k for k,v in report['seeds'].items() if seed in v),native_substeps=r['native_substeps'],peak_body_edge_m=r['peak_body_edge_m'],peak_obstacle_force_N=r['peak_obstacle_force_N'],fps=fps,duration_s=(len(frames)+fps)/fps,exact_receipt=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.receipt,a.output,a.seed)
