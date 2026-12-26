# SPDX-License-Identifier: Apache-2.0
"""Exact native replay of a selected successful learned v15 first-gap trial."""
import argparse,gzip,json,subprocess
from pathlib import Path
import mujoco,numpy as np,torch
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_foot_gap_v15 as g
def run(cache,ref,receipt,checkpoint,out,seed):
    report=json.load(gzip.open(receipt,'rt'));split=next(k for k in ('validation','test') if seed in report['seeds'][k]);expected=next(r for r in report[split]['learned']['trials'] if r['seed']==seed and r['success'])
    torch.set_num_threads(1);cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(ROOT/'models/terrain_motion_model_v11.npz',allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    frames=[];holder=[];original=g.FootProbe
    class RenderFoot(original):
        def advance(self):
            super().advance()
            if self.t%2==0:
                if not hasattr(self,'renderer'):
                    self.renderer=mujoco.Renderer(self.model,height=430,width=768);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.,-.12,.15];self.cam.azimuth=95;self.cam.elevation=-60;self.cam.distance=3.3
                    self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
                self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt)
                im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im);d.rectangle((0,0,767,55),fill=(19,30,46))
                d.text((15,8),f"V15 NATIVE FOOT RESIDUAL | {split} seed {seed}",font_size=18,fill="white")
                mode='learned foot residual' if self.active else 'frozen entrance'
                d.text((15,32),f"{mode} | Sim {self.data.time:.2f}s | peak edge {self.max_edge:.3f}/.800m | force {self.peak_force:.2f}N",font_size=14,fill='white');frames.append(np.asarray(im))
    g.FootProbe=RenderFoot
    try:r=g.evaluate(cache,path,w,[seed],g.load(checkpoint),'learned')[0]
    finally:
        g.FootProbe=original
        if holder:holder[0].renderer.close()
    assert r==expected and r['success']
    out.parent.mkdir(parents=True,exist_ok=True);fps=25
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','768x430','-r','25','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','25',str(out)],stdin=subprocess.PIPE)
    for f in frames:proc.stdin.write(f.tobytes())
    final=Image.fromarray(frames[-1]);d=ImageDraw.Draw(final);d.rectangle((10,397,758,425),fill=(19,30,46));d.text((20,403),'SELECTED FIRST-GAP SUCCESS ONLY | not complete route or safety proof',font_size=15,fill='white')
    for _ in range(fps):proc.stdin.write(np.asarray(final).tobytes())
    proc.stdin.close();assert proc.wait()==0
    out.with_suffix('.json').write_text(json.dumps(dict(scope='exact selected continuous native normal reset first-gap success; not full route',seed=seed,split=split,native_substeps=r['total_native_substeps'],post_handoff_substeps=r['native_substeps'],peak_body_edge_m=r['peak_body_edge_m'],peak_obstacle_force_N=r['peak_obstacle_force_N'],fps=fps,duration_s=(len(frames)+fps)/fps,exact_receipt=True),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--receipt',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=ROOT/'models/terrain_foot_gap_v15.npz');p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.cache,a.reference_cache,a.receipt,a.checkpoint,a.output,a.seed)
