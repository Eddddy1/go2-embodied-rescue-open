# SPDX-License-Identifier: Apache-2.0
"""Exact actual native replay of a selected held-out v30 full course."""
import argparse,json,lzma,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_first_gap_v30 as r
from training_public import terrain_goal_course_v21 as v
from training_public import terrain_first_gap_handoff_v30 as h

def render(cache,archive,out,arm,seed):
    rows=json.loads(lzma.decompress((archive/f'test_{arm}.json.xz').read_bytes()));expected=next(x for x in rows if x['seed']==seed);frames=[];holder=[];orig=v.CourseProbe
    class Render(orig):
        def domain_reset(self,*a):
            z=super().domain_reset(*a);self.render_count=0;return z
        def advance(self):
            try:super().advance()
            finally:self.draw_frame()
        def draw_frame(self):
            if not hasattr(self,'render_count'):return
            self.render_count+=1
            if self.render_count%3:return
            if not hasattr(self,'renderer'):
                self.renderer=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.78,-.04,.12];self.cam.distance=5.3;self.cam.azimuth=95;self.cam.elevation=-64;self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt);im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im);d.rectangle((0,0,639,53),fill=(18,31,47));d.text((10,4),f'V30 TEST {seed} | {expected["domain"]} | {arm}',font_size=14,fill='white');d.text((10,25),f't {self.data.time:.2f}s | X {self.data.qpos[0]:.2f}m | Y {self.data.qpos[1]:.2f}m | {self.course_phase}',font_size=13,fill='white');frames.append(np.asarray(im))
    v.CourseProbe=Render
    try:actual=(h.worker if arm==h.ARM else r.worker)((cache,fetch_reference(cache/'rough_reference_v04'),seed,expected['domain'],arm))
    finally:
        v.CourseProbe=orig
        if holder:holder[0].renderer.close()
    assert actual==expected,'native replay mismatch';assert len(frames)>5
    out.parent.mkdir(parents=True,exist_ok=True);p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','50/3','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','27',str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);d=ImageDraw.Draw(im);d.rectangle((0,326,639,359),fill=(18,75,44) if actual['success'] else (145,37,20));msg='ORIGINAL GOAL REACHED | SIMULATION ONLY' if actual['success'] else actual['status']+' | ACTUAL FAILURE';d.text((10,332),msg,font_size=14,fill='white')
    for _ in range(17):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix('.json').write_text(json.dumps({'seed':seed,'domain':actual['domain'],'arm':arm,'status':actual['status'],'first_status':actual['first_status'],'exact_native_receipt':True,'native_substeps':actual['native_substeps'],'duration_s':(len(frames)+17)/(50/3),'goal_distance_m':actual['goal_distance'],'final_xy':actual['final_xy'],'peak_obstacle_N':actual['peak_obstacle_force_N'],'peak_edge_m':actual['peak_body_edge_m'],'first_feedback':actual.get('first_feedback'),'scope':'selected actual heldout simulation replay; not hardware or victim detection'},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--archive',type=Path,default=ROOT/'evidence/first_gap_v30');p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=r.ARMS+(h.ARM,),required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();render(ensure_assets(a.cache),a.archive,a.out,a.arm,a.seed)
