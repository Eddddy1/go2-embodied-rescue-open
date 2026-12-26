# SPDX-License-Identifier: Apache-2.0
"""Separate native weight-shift diagnostic on third-strip settled supports.
No learned promotion or replacement of initial v16 stagnation experiment.
"""
import argparse,fcntl,gzip,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.rough_reference_v04 import fetch_reference
from training_public.terrain_second_gap_v13 import min_ground_dist
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public.terrain_envelope_v10 import digest
from training_public import terrain_supported_step_v16 as v
SPLITS={'development':list(range(17100,17106)), 'validation':list(range(17120,17128)), 'test':list(range(17140,17150))}
PARAMS=[dict(shift=.045,limits=[.32,.62,.70]),dict(shift=.065,limits=[.42,.72,.80])]
ORIGINAL=v.PhaseStepController
class Transfer(ORIGINAL):
    params=PARAMS[0]
    def start(self,index=None):
        if not super().start(index):return False
        self.shift_n=20;self.frames+=self.shift_n
        root=self.e.data.qpos[:2].copy();other=np.delete(self.anchors[:,:2],self.leg,axis=0)
        direction=other.mean(0)-root;norm=np.linalg.norm(direction)
        self.root_goal=root+direction/max(norm,.001)*self.params['shift'];self.root_start=root
        return True
    def targets(self):
        k=self.k+1
        if k<=self.shift_n:
            self.phase='SHIFT';return self.anchors.copy()
        self.k-=self.shift_n
        try:return super().targets()
        finally:self.k+=self.shift_n
    def delta(self,nominal_target):
        if not self.active:return np.zeros(12)
        e=self.e;d,m=e.data,e.model;targets=self.targets();out=np.zeros(12)
        frac=min(1.,(self.k+1)/self.shift_n)
        wanted=self.root_start+frac*(self.root_goal-self.root_start)
        shift_error=np.clip(wanted-d.qpos[:2],-.075,.075)
        # Virtual relative foot displacement induces body shift while actual
        # contacts remain native. No body force or root pose manipulation.
        for i,gid in enumerate(e.foot_ids):
            ix=slice(3*i,3*i+3);mujoco.mj_jacGeom(m,d,e.jac,None,int(gid))
            error=targets[i]-d.geom_xpos[gid]
            if self.k<self.shift_n or i!=self.leg:error[:2]-=shift_error
            q=d.qpos[e.qa[ix]]+1.25*v.solve(e.jac[:,e.va[ix]],np.clip(error,-.135,.135))
            out[ix]=np.clip(q-nominal_target[ix],-np.asarray(self.params['limits']),self.params['limits'])
        return out
def settled(e,seed):
    e.reset(seed=seed);e.substeps=0;e.max_edge=0.;e.peak_force=0.;e.phase_ctrl=None;e.active=False
    d=e.data;m=e.model;rng=np.random.default_rng(seed+160000)
    x=2.04+rng.uniform(-.035,.035);y=v.v14.CENTER2+rng.uniform(-.025,.025)
    d.qpos[:3]=[x,y,.34];d.qpos[3:7]=[1.,0.,0.,0.];d.qpos[e.qa]=DEFAULT;d.qvel[:]=0;d.ctrl[:]=0;mujoco.mj_forward(m,d);raised=0.
    for _ in range(30):
        pen=min_ground_dist(e)
        if pen>=-.001:break
        dz=max(.002,min(.025,-pen+.002));d.qpos[2]+=dz;raised+=dz;mujoco.mj_forward(m,d)
    if min_ground_dist(e)<-.001:return 'INITIAL_PENETRATION',None
    e.reference_last[:]=0;e.last[:]=0;e.cmd=np.zeros(3);e.t=0
    initial=dict(xy=d.qpos[:2].tolist(),z=float(d.qpos[2]),raised_m=raised,min_contact_dist_m=min_ground_dist(e));stable=0
    for _ in range(120):
        st=v.native(e,[0,0,0])
        if st!='RUNNING':return st,initial
        stable=stable+1 if v.support_ok(e) else 0
        if stable>=5:return 'SUPPORT',initial
    return 'NO_SETTLED_SUPPORT',initial
def trial(item):
    cache,path,seed,arm,p=item;torch.set_num_threads(1)
    with (Path(cache)/'.v13_gap_build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=v.PhaseProbe(cache,'fixed' if seed%2==0 else 'irregular',path)
    st,initial=settled(e,seed);r=dict(seed=seed,terrain='fixed' if seed%2==0 else 'irregular',arm=arm,onset=st=='SUPPORT',onset_status=st,status=st,success=False,phase_completed=False,initial=initial,prefix_substeps=e.substeps)
    if st=='SUPPORT':
        f,_=e.foot_info();r['onset_xy']=e.data.qpos[:2].tolist();r['onset_load_N']=f[:,0].tolist();r['onset_sha256']=digest(np.r_[e.data.qpos,e.data.qvel,e.reference_last,e.last,e.cmd])
        k=v.analytic(e);Transfer.params=p
        old=v.PhaseStepController;v.PhaseStepController=Transfer if arm=='transfer' else ORIGINAL
        try:r.update(v.skill(e,k,'analytic'))
        finally:v.PhaseStepController=old
    return r
def run(cache,path,out,workers):
    out.mkdir(parents=True,exist_ok=False);rep=dict(scope='separate isolated original third-strip settled support (not positive-demand stagnation), physical weight-shift via joint targets only, no pose change after time zero, analytic class only',seeds=SPLITS,candidates=PARAMS,development=[])
    def save():
        with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def execute(split,arm,p):
            rows=list(pool.map(trial,[(cache,path,s,arm,p) for s in SPLITS[split]]));q=dict(summary=v.metrics(rows),trials=rows);print(split,arm,p,q['summary'],flush=True);return q
        for p in PARAMS:
            q=execute('development','transfer',p);rep['development'].append(dict(params=p,**q));save()
        def score(q):
            m=q['summary']['all'];return(m['success'],-sum(m['statuses'].get(k,0) for k in v.RISK),sum(r.get('unloaded',False) for r in q['trials']),sum(r.get('max_forward_m',0) for r in q['trials']))
        p=max(rep['development'],key=score)['params'];rep['selected']=p
        for split in ('validation','test'):
            rep[split]={}
            for arm in ('original','transfer'):
                rep[split][arm]=execute(split,arm,p);save()
            rep[split+'_gate']=v.gate(rep[split]['transfer']['summary'],rep[split]['original']['summary']);save()
    rep['qualified']=rep['validation_gate'] and rep['test_gate'];rep['route_promotion']=False;save()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,a.workers)
