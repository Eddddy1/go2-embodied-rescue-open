# SPDX-License-Identifier: Apache-2.0
"""Measured joint tracking-lead diagnostic on native second-course passage.

Motivated by https://arxiv.org/abs/2612.40820, not a reproduction. A small
bounded feedback correction to the frozen reference target is applied only
in the unchanged SECOND phase. No simulator parameter identification or
oracle domain labels enter the correction. All physics guards are unmodified.
"""
import argparse,json,hashlib
from collections import deque
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.rough_reference_v04 import C as REF,fetch_reference
from training_public import terrain_goal_course_v21 as v21,terrain_second_handoff_v37 as v37,terrain_corridor_route_v27 as v27,terrain_second_integration_v39 as v39,terrain_first_gap_v30 as v30
DOMAINS=v21.DOMAINS
SEEDS={s:{d:list(range(b+20*i,b+20*i+(low if d=='low_friction' else n))) for i,d in enumerate(DOMAINS)} for s,b,n,low in [('validation',42200,2,5),('test',42400,3,8)]}
ARMS=('control','stall_lead','near_lead')
CFG=dict(gain=.12,cap_rad=.035,history_controls=12,stall_progress_m=.035,min_support=2,min_upright=.92,min_margin_m=.04,max_nonfoot_N=8.,max_loaded_slip_mps=.22,min_forward_cmd=.20,lag_deadband_rad=.045)

def correction(nominal,prior,q,loads):
    # Input/outputs are in canonical FL FR RL RR joint order. Never amplify
    # a stale tracking error across a sign change in the requested direction.
    lag=prior-q;err=nominal-q
    same=(lag*err>0.)&(np.abs(lag)>=CFG['lag_deadband_rad'])
    return np.where(np.repeat(loads>5.,3)&same,np.clip(CFG['gain']*lag,-CFG['cap_rad'],CFG['cap_rad']),0.)

class Lead:
    def __init__(self,arm):
        self.arm=arm;self.hist=deque(maxlen=CFG['history_controls']);self.prev=None
        self.samples=0;self.active=0;self.eligible=0;self.ed=0.;self.eda=0.;self.sum_abs=0.;self.max_abs=0.;self.steps=[]
    def call(self,e,cmd,k,original):
        if e.course_phase!='SECOND':return original(e,cmd,k)
        d=e.data;load,slip,nf,_=e.contact_probe.sample();lo,hi=e.envelope.bounds(d)
        x=float(d.qpos[0]);self.hist.append(x)
        margin=v27.bounds_margin(lo,hi,v27.LOW)
        stalled=len(self.hist)==self.hist.maxlen and x-self.hist[0]<CFG['stall_progress_m']
        safe=bool(not e.numeric_invalid and lo[0]<v37.strip_xmax(e) and x>=v37.v14.TARGET1-.08 and margin>=CFG['min_margin_m'] and d.xmat[e.base,8]>=CFG['min_upright'] and np.sum(load>5.)>=CFG['min_support'] and nf<CFG['max_nonfoot_N'] and max(slip[load>5.],default=0.)<=CFG['max_loaded_slip_mps'] and cmd[0]>CFG['min_forward_cmd'])
        apply=bool(safe and self.arm!='control' and (stalled or self.arm=='near_lead'))
        fn=e.reference_action;capture=[]
        def wrap(obs):
            raw=np.asarray(fn(obs));mapped=np.zeros(12);mapped[e.perm]=raw
            q=np.asarray(d.qpos[e.qa]).copy();nom=np.clip(DEFAULT+REF['action_scale_rad']*mapped,e.lo_lim,e.hi_lim)
            prior=nom if self.prev is None else self.prev
            delta=correction(nom,prior,q,load) if apply and self.prev is not None else np.zeros(12)
            mod=np.clip(nom+delta,e.lo_lim,e.hi_lim);actual=mod-nom
            # Unchanged action for zero delta; avoid artificial rounding drift.
            output=raw if not np.any(actual) else ((mod-DEFAULT)/REF['action_scale_rad'])[e.perm].astype(raw.dtype)
            capture.append((nom,mod,actual));return output
        e.reference_action=wrap
        try:st,row=original(e,cmd,k)
        finally:e.reference_action=fn
        if capture:
            nom,mod,delta=capture[-1];self.prev=mod.copy();self.samples+=1;self.eligible+=int(safe)
            q_after=np.asarray(d.qpos[e.qa]);err=float(np.mean(np.square(nom-q_after)))
            changed=bool(np.any(delta));self.active+=int(changed);self.ed+=err
            if changed:self.eda+=err;self.sum_abs+=float(np.sum(np.abs(delta)));self.max_abs=max(self.max_abs,float(np.max(np.abs(delta))))
            # A fixed schema per control, actual future pose not an input.
            self.steps.append([float(d.time),x,float(margin),int(np.sum(load>5.)),float(nf),int(safe),int(stalled),int(changed),float(np.max(np.abs(delta))),err,float(d.qpos[0]),float(d.xmat[e.base,8])])
        return st,row
    def diag(self):
        return dict(controls=self.samples,eligible=self.eligible,active=self.active,tracking_rmse_rad=float(np.sqrt(self.ed/self.samples)) if self.samples else None,active_tracking_rmse_rad=float(np.sqrt(self.eda/self.active)) if self.active else None,correction_mean_abs_rad=self.sum_abs/(12*self.active) if self.active else 0.,correction_max_abs_rad=self.max_abs,trace=self.steps)

def worker(task):
    cache,ref,seed,domain,arm=task
    layer=Lead(arm);native=v21.native
    def n(e,c,k):return layer.call(e,c,k,native)
    v21.native=n
    try:r=v37.worker((cache,ref,seed,domain,'recovery'),first_arm='v32_lower')
    finally:v21.native=native
    r['arm']=arm;r['tracking_lead']=layer.diag();return r

def run(cache,ref,out,workers):
    for split,by in SEEDS.items():
        for arm in ARMS:
            tasks=[(cache,ref,seed,domain,arm) for domain,seeds in by.items() for seed in seeds]
            with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(worker,tasks))
            v39.save_rows(out,split,arm,rows)
            print(split,arm,v39.metrics(rows)['all'],flush=True)

def summarize(out):
    result=dict(scope=__doc__,parameters=CFG,seeds=SEEDS,arms=ARMS,summary={},scoped_second_gates={},strict_gates={},promoted=False,trace_fields=['time','pre_x','pre_margin','pre_loaded_feet','pre_nonfoot','eligible','stalled','active','delta_max_rad','next_nominal_joint_mse','post_x','post_upright'])
    for s in SEEDS:
        rr={a:v39.read_rows(out,s,a) for a in ARMS}
        assert all(len(x)==sum(map(len,SEEDS[s].values())) for x in rr.values())
        assert all(v30.match_setup(rr['control'],rr[a]) for a in ARMS)
        assert all(all(all(x[k]==y[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff')) for x,y in zip(rr['control'],rr[a])) for a in ARMS)
        common=[all(rr[a][i]['numeric_valid'] for a in ARMS) for i in range(len(rr['control']))]
        result['summary'][s]=dict(all={a:v39.metrics(z) for a,z in rr.items()},common={a:v39.metrics([x for x,ok in zip(z,common) if ok]) for a,z in rr.items()},common_n=sum(common),courses=sum(map(len,rr.values())),native_substeps=sum(r['native_substeps'] for z in rr.values() for r in z),lead={a:dict(eligible=sum(r['tracking_lead']['eligible'] for r in z),active=sum(r['tracking_lead']['active'] for r in z),activated_courses=sum(r['tracking_lead']['active']>0 for r in z),max_delta_rad=max(r['tracking_lead']['correction_max_abs_rad'] for r in z)) for a,z in rr.items()})
    for a in ARMS[1:]:
        result['scoped_second_gates'][a]=all(v37.second_gate(result['summary'][s][q][a],result['summary'][s][q]['control']) for s in SEEDS for q in ('all','common'))
        result['strict_gates'][a]=all(v30.gate(result['summary'][s][q][a],result['summary'][s][q]['control']) for s in SEEDS for q in ('all','common'))
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=2);p.add_argument('--summarize-only',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.summarize_only:
        cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04');run(cache,ref,a.out,a.workers)
    summarize(a.out)
