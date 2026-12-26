# SPDX-License-Identifier: Apache-2.0
"""Exact native v40 replay; actual phase labels, no generated motion."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_contact_release_v40 as r
def render(cache,archive,out,split,arm,seed,profile):
    expected=next(q for q in r.read(archive,split,arm) if q['seed']==seed)
    frames=[];holder=[];orig=r.ContactProbe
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
                self.renderer=mujoco.Renderer(self.model,height=360,width=640)
                self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[1.8,-.05,.16];self.cam.distance=4.8;self.cam.azimuth=90;self.cam.elevation=-53;self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
            self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt);im=Image.fromarray(self.renderer.render().copy())
            d=ImageDraw.Draw(im);d.rectangle((0,0,639,54),fill=(18,31,47))
            d.text((10,4),f'V40 {split.upper()} | {seed} | {arm}',font_size=14,fill='white')
            d.text((10,25),f't {self.data.time:.2f}s | x {self.data.qpos[0]:.2f}m | {self.course_phase}',font_size=13,fill='white')
            s=getattr(self,'v40_skill',None)
            if s and s.attempted:
                d.rectangle((0,326,639,359),fill=(25,54,75))
                d.text((10,331),f'Actual skill {s.phase} | {s.status} | leg {s.leg} | dwell {s.dwell}',font_size=13,fill='white')
            frames.append(np.asarray(im))
    r.ContactProbe=Render
    try:actual=r.worker((cache,fetch_reference(cache/'rough_reference_v04'),seed,expected['domain'],arm,profile))
    finally:
        r.ContactProbe=orig
        if holder:holder[0].renderer.close()
    assert actual==expected,'exact native replay mismatch';assert frames
    out.parent.mkdir(parents=True,exist_ok=True)
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','50/3','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','27',str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);d=ImageDraw.Draw(im);d.rectangle((0,326,639,359),fill=(18,75,44) if actual['success'] else (145,37,20))
    d.text((10,332),f'COURSE: {actual["status"]} | SELECTED SIM {split.upper()}',font_size=13,fill='white')
    for _ in range(17):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    s=actual['second_controller']['foot_skill']
    out.with_suffix('.json').write_text(json.dumps(dict(seed=seed,split=split,domain=actual['domain'],arm=arm,profile=profile,status=actual['status'],first_status=actual['first_status'],exact_native_receipt=True,native_substeps=actual['native_substeps'],duration_s=(len(frames)+17)/(50/3),goal_distance_m=actual['goal_distance'],final_xy=actual['final_xy'],peak_obstacle_N=actual['peak_obstacle_force_N'],peak_edge_m=actual['peak_body_edge_m'],foot_step_status=s['status'],actual_direct_controls=s['total'],unloaded=s['unloaded'],reached=s['reached'],dwell=s['dwell'],max_lift_m=s['max_lift_m'],max_reach_m=s['max_reach_m'],scope='selected actual simulation replay, local step status distinct from course result; no promotion'),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--archive',type=Path,default=ROOT/'evidence/contact_release_v40');p.add_argument('--out',required=True,type=Path);p.add_argument('--arm',required=True);p.add_argument('--split',required=True,choices=tuple(r.SEEDS));p.add_argument('--seed',required=True,type=int);p.add_argument('--profile',required=True,type=int);a=p.parse_args();render(ensure_assets(a.cache),a.archive,a.out,a.split,a.arm,a.seed,a.profile)
