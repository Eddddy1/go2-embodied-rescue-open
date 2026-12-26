# SPDX-License-Identifier: Apache-2.0
"""Actual native heldout failure replay with an offline risk-screen flag."""
import argparse,gzip,json,lzma,subprocess
from pathlib import Path
import numpy as np,mujoco
from PIL import Image,ImageDraw
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v

def render(cache,out,archive):
    index=json.loads(lzma.decompress((archive/'native_index.json.xz').read_bytes()));key='test_24443_v18';expected=index[key]['receipt'];screens=json.loads(gzip.decompress((archive/'test_screens.json.gz').read_bytes()));score=np.array([x['world_score']+.25*x['world_geometry_score'] for x in screens]);top=set(np.argsort(-score,kind='stable')[:int(np.ceil(.30*len(score)))].tolist());idx=next(i for i,x in enumerate(screens) if x['episode']==key and x['unsafe'] and i in top);flag=screens[idx];flag_control=flag['start_control'];frames=[];holder=[];orig=v.CourseProbe
    class Render(orig):
        def domain_reset(self,*a):
            r=super().domain_reset(*a);self.control_count=0;self.ready_render=True;return r
        def advance(self):
            try:super().advance()
            finally:self.draw_frame()
        def draw_frame(self):
                if not getattr(self,'ready_render',False):return
                self.control_count+=1;cnt=self.control_count
                if cnt<flag_control-110 or (cnt%2 and cnt<flag_control):return
                if not hasattr(self,'renderer'):
                    self.renderer=mujoco.Renderer(self.model,height=360,width=640);self.cam=mujoco.MjvCamera();self.cam.lookat[:]=[2.15,-.23,.12];self.cam.distance=3.3;self.cam.azimuth=95;self.cam.elevation=-65;self.opt=mujoco.MjvOption();self.opt.geomgroup[5]=1;holder.append(self)
                self.renderer.update_scene(self.data,camera=self.cam,scene_option=self.opt);im=Image.fromarray(self.renderer.render().copy());d=ImageDraw.Draw(im)
                d.rectangle((0,0,639,53),fill=(18,31,47));d.text((10,5),'V24 held-out | Native contact failure | seed 24443',font_size=14,fill='white');d.text((10,25),f'Control {cnt} | x {self.data.qpos[0]:.2f}m | t {self.data.time:.2f}s',font_size=13,fill='white')
                if cnt>=flag_control:
                    d.rectangle((0,326,639,359),fill=(145,64,20));d.text((10,331),'Offline world + geometry screen flagged this action window',font_size=13,fill='white')
                frames.append(np.asarray(im))
    v.CourseProbe=Render
    try:r=v.worker((cache,fetch_reference(cache/'rough_reference_v04'),24443,expected['domain'],'v18'))
    finally:
        v.CourseProbe=orig
        if holder:holder[0].renderer.close()
    assert all(r[k]==expected[k] for k in r), 'replay differs from native receipt'
    assert r['status'].endswith('_CONTACT') and len(frames)>20
    out.parent.mkdir(parents=True,exist_ok=True);p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','25','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','25',str(out)],stdin=subprocess.PIPE)
    for f in frames:p.stdin.write(f.tobytes())
    im=Image.fromarray(frames[-1]);d=ImageDraw.Draw(im);d.rectangle((0,326,639,359),fill=(145,35,20));d.text((10,331),'CONTACT STOP | actual physics | not an avoided failure',font_size=14,fill='white')
    for _ in range(25):p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close();assert p.wait()==0
    out.with_suffix('.json').write_text(json.dumps({'native_receipt_exact':True,'seed':24443,'status':r['status'],'native_substeps':r['native_substeps'],'flag':flag,'score_rank':int(np.where(np.argsort(-score,kind='stable')==idx)[0][0])+1,'screened_top_fraction':.30,'duration_s':(len(frames)+25)/25,'scope':'selected actual failure replay, offline screening only; no intervention'},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--archive',type=Path,default=ROOT/'evidence/world_screen_v24');p.add_argument('--out',type=Path,required=True);a=p.parse_args();render(ensure_assets(a.cache),a.out,a.archive)
