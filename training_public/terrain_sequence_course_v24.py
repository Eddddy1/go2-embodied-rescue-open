# SPDX-License-Identifier: Apache-2.0
"""Native normal-start course adapter for the v22 projected sequential teacher.
Diagnostic only: identical v21 prefix, same stall trigger and safety envelope.
The sequence may abstain; never force a failed motion or replace the benchmark.
"""
import argparse, json, gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_cartesian_step_v19 as v19
from training_public import terrain_mimic_sequence_v22 as seq
from training_public.terrain_world_screen_v24 import SEEDS

class SequenceCourse(v21.CourseProbe):
    def init_v19(self):
        self.teacher=seq.SequenceTeacher.from_env(self,bounds=(-.8,-.22),projected=True)
        self.new_ctrl=None;self.seq_tried=False;self.seq_completed=0;self.seq_hold=0;self.seq_target=None
    def prepare_v19(self):
        d=self.data;self.new_stall=self.new_stall+1 if self.cmd[0]>.18 and abs(d.qvel[0])<.08 else 0
        i=int(self.terrain_ids[2]);R=d.geom_xmat[i].reshape(3,3);xmax=float(d.geom_xpos[i,0]+np.abs(R[0])@self.model.geom_size[i]);lo,hi=self.envelope.bounds(d)
        near=bool(v14.TARGET1-.05<=d.qpos[0]<=xmax+.14 and max(abs(lo[1]),abs(hi[1]))<.76)
        if not self.seq_tried and self.new_stall>=15 and near and v19.support_ok(self.model,d,self.base,self.foot_ids):
            self.seq_tried=True;self.new_ctrl=self.teacher.start_next()
            if self.new_ctrl is None:self.new_events.append({'event':'abstain','time':float(d.time),'reason':self.teacher.rejections.copy()})
            else:self._new_start();self.new_events[-1].update({'arm':'v22_sequence','leg':int(self.new_ctrl.leg)})
        if self.new_live:self.cmd=np.zeros(3);return True
        return None
    def new_target(self,nominal,prepared):
        if not self.new_live or not prepared:return None
        if self.seq_hold:return self.seq_target
        self.seq_target=self.new_ctrl.target().copy();return self.seq_target
    def observe_v19(self):
        if self.k==0:
            self._new_finish('terminal_handoff',False);return
        c=self.new_ctrl
        if self.seq_hold:
            self.seq_hold-=1
            if self.seq_hold==0:
                if self.seq_completed>=seq.C['steps']:
                    self._new_finish('six_steps',True);return
                nxt=self.teacher.start_next()
                if nxt is None:
                    self._new_finish('next_admission_reject',False);self.new_events[-1]['rejections']=self.teacher.rejections.copy();return
                self.new_ctrl=nxt;self.new_events.append({'event':'step_start','step':self.seq_completed+1,'leg':int(nxt.leg),'time':float(self.data.time)})
            return
        if c.done:
            self.seq_completed+=1;self.seq_hold=seq.C['settle_between'];self.new_events.append({'event':'step_done','step':self.seq_completed,'leg':int(c.leg),'time':float(self.data.time),'body_x':float(self.data.qpos[0]),'lift_m':float(c.max_lift),'forward_m':float(c.max_forward),'dwell':int(c.dwell)})
        elif c.failed or not c.active:
            self._new_finish('phase_failed',False);self.new_events[-1]['reject_reason']=getattr(c,'reject_reason',None)
    def new_observe(self):
        if self.new_live:
            if self.k!=0 and not self.seq_hold:self.new_ctrl.observe()
            self.new_budget+=1;self.observe_v19()

def worker(task):
    cache,ref,seed,domain=task;orig=v21.CourseProbe;holder=[]
    class P(SequenceCourse):
        def __init__(self,*a,**k):super().__init__(*a,**k);holder.append(self)
    v21.CourseProbe=P
    try:r=v21.worker((cache,ref,seed,domain,'v19'))
    finally:v21.CourseProbe=orig
    e=holder[0];r['arm']='v22_sequence';r['completed_physical_steps']=getattr(e,'seq_completed',0);r['sequence_trigger_attempt']=getattr(e,'seq_tried',False)
    return r

def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ('validation','test'):
            rows=list(pool.map(worker,[(cache,ref,s,d) for d,ss in SEEDS[split].items() for s in ss]))
            (out/f'{split}_v22_sequence.json.gz').write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));print(split,v21.stats(rows)['all'],sum(r['completed_physical_steps'] for r in rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=2);a=p.parse_args();cache=ensure_assets(a.cache);run(cache,fetch_reference(cache/'rough_reference_v04'),a.out,a.workers)
