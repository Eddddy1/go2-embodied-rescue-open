# SPDX-License-Identifier: Apache-2.0
"""Exact selected v36 held-out analytic controller replay (simulation only)."""
import argparse,json,lzma,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_low_friction_reserve_v36 as r
from training_public import terrain_slip_integration_v36 as learned
from training_public import terrain_goal_course_v21 as v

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
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt);im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im);d.rectangle((0,0,639,55),fill=(18,31,47));d.text((10,4),f'V36 TEST {seed} | {expected["domain"]} | {arm}',font_size=14,fill='white');d.text((10,25),f't {self.data.time:.2f}s | X {self.data.qpos[0]:.2f}m | Y {self.data.qpos[1]:.2f}m | {self.course_phase}',font_size=13,fill='white')
            if arm in ('inward_reserve','inward_slip'):
                q=getattr(self,'v36_controller',{});d.rectangle((0,326,639,359),fill=(24,54,75));d.text((10,331),f'Actual reserve controls: {q.get("reserve_controls",0)} | slowed: {q.get("slowed_controls",0)} | sim only',font_size=13,fill='white')
            frames.append(np.asarray(im))
    v.CourseProbe=Render
    try:actual=r.worker((cache,fetch_reference(cache/'rough_reference_v04'),seed,expected['domain'],arm))
    finally:
        v.CourseProbe=orig
        if holder:holder[0].renderer.close()
    assert actual==expected,'native replay mismatch';assert len(frames)>5
    out.parent.mkdir(parents=True,exist_ok=True);p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','50/3','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','27',str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);d=ImageDraw.Draw(im);d.rectangle((0,326,639,359),fill=(18,75,44) if actual['success'] else (145,37,20));msg='ORIGINAL GOAL REACHED | SELECTED SIM TEST' if actual['success'] else actual['status']+' | ACTUAL FAILURE';d.text((10,332),msg,font_size=14,fill='white')
    for _ in range(17):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix('.json').write_text(json.dumps({'seed':seed,'domain':actual['domain'],'arm':arm,'status':actual['status'],'first_status':actual['first_status'],'exact_native_receipt':True,'native_substeps':actual['native_substeps'],'duration_s':(len(frames)+17)/(50/3),'goal_distance_m':actual['goal_distance'],'final_xy':actual['final_xy'],'peak_obstacle_N':actual['peak_obstacle_force_N'],'peak_edge_m':actual['peak_body_edge_m'],'goal_stable_controls':actual['goal_stable_controls'],'first_feedback_learned_controls':(actual.get('first_feedback') or {}).get('learned_controls',0),'frozen_v32_scalar_controls':(actual.get('reserve_controller') or {}).get('learned_controls',0),'reserve_controller':actual.get('reserve_controller'),'scope':'selected actual heldout simulation replay; not hardware or victim detection; no promotion'},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--archive',type=Path,default=ROOT/'evidence/low_friction_reserve_v36');p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=r.ARMS,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();render(ensure_assets(a.cache),a.archive,a.out,a.arm,a.seed)
