# SPDX-License-Identifier: Apache-2.0
"""v52-54: diagnose and bound continuous handoff following strict physical step.
Native joint state and action history are carried; never reset pose or velocity.
"""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public import terrain_contact_release_v40 as v40
from training_public import terrain_prepare_recovery_v43 as v43
from training_public import terrain_early_contact_v49 as v49
from training_public import terrain_second_handoff_v37 as v37
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_cartesian_step_v19 as v19
BASE_PROBE=v40.ContactProbe
FRESH={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m))) for i,d in enumerate(v40.DOMAINS)}
       for s,b,n,m in [('train',52000,8,4),('validation',54000,4,2),('test',54200,8,4)]}
MODES=('old_reverse','v40','early_strict','v40_ramp','early_ramp','early_center')
C=dict(ramp_ticks=30,min_vx=.10,recenter_ticks=40,lateral_cap=.07,min_margin=.04,max_nonfoot=12.,min_upright=.86,trace_controls=100)
class HandoffProbe(BASE_PROBE):
    def advance(self):
        s=getattr(self,'v40_skill',None)
        post=bool(s and s.status=='STRICT_STEP_SUCCESS' and not s.active and self.course_phase=='SECOND')
        previous=np.asarray(self.last).copy()
        super().advance()
        if not post:return
        if not hasattr(self,'handoff_trace'):self.handoff_trace=[]
        if len(self.handoff_trace)>=C['trace_controls']:return
        d=self.data;lo,hi=self.envelope.bounds(d);f,sl,nf=v40.measurements(self)
        prev_q=np.clip(DEFAULT+RC['action_scale_rad']*previous,self.lo_lim,self.hi_lim)
        target=np.clip(DEFAULT+RC['action_scale_rad']*np.asarray(self.last),self.lo_lim,self.hi_lim)
        self.handoff_trace.append(dict(time=float(d.time),x=float(d.qpos[0]),y=float(d.qpos[1]),z=float(d.qpos[2]),
             velocity=d.qvel[:3].tolist(),upright=float(d.xmat[self.base,8]),yaw=float(v40.yaw(self)),
             load=f.tolist(),slip=sl.tolist(),nonfoot=float(nf),outer=float(lo[1]-v37.LOW[0]),inner=float(v37.LOW[1]-hi[1]),
             target_delta_rms=float(np.sqrt(np.mean((target-prev_q)**2))),target_error_rms=float(np.sqrt(np.mean((target-d.qpos[self.qa])**2))),
             effective_target=target.tolist(),actual_q=d.qpos[self.qa].tolist(),cmd=self.cmd.tolist()))
class Controller(v49.EarlyController):
    ARM='early_strict'
    MODE='early_strict'
    def __init__(self,e,profile='recovery'):
        super().__init__(e,profile);self.handoff_events=[];self.handoff_tick=0;self.aborted=False
    def command(self,passed):
        reactive=self.ARM in ('v40','v40_ramp')
        base=v49.BASE.command(self,passed) if reactive else super().command(passed)
        if self.ARM in ('v40','early_strict') or self.skill.active or self.skill.status!='STRICT_STEP_SUCCESS':return base
        if self.aborted or self.handoff_tick>= (C['recenter_ticks'] if self.ARM=='early_center' else C['ramp_ticks']):return base
        e=self.e;d=e.data;lo,hi=e.envelope.bounds(d);f,sl,nf=v40.measurements(e)
        margin=min(lo[1]-v37.LOW[0],v37.LOW[1]-hi[1])
        if passed or lo[0]>=v37.REAR or not v40.allowed(e) or nf>=C['max_nonfoot'] or np.sum(f>5.)<2:
            self.aborted=True;self.handoff_events.append(dict(event='abort',tick=self.handoff_tick,time=float(d.time),
                margin=float(margin),nonfoot=float(nf),loaded=int(np.sum(f>5.)),upright=float(d.xmat[e.base,8])))
            return base
        self.handoff_tick+=1
        T=C['recenter_ticks'] if self.ARM=='early_center' else C['ramp_ticks']
        w=v19.smooth(self.handoff_tick/T)
        psi=v40.yaw(e);rot=v37.rot(psi);world=rot@np.asarray(base[:2])
        raw=world.copy()
        # Continuous positive forward demand: don't repeat the pause/restart
        # strategy. Only cap a positive requested velocity; preserve reverse.
        if world[0]>C['min_vx']:
            world[0]=C['min_vx']+(world[0]-C['min_vx'])*w
        if self.ARM=='early_center':
            mid=.5*(lo[1]+hi[1]);target=np.mean(v37.LOW)
            wanted=v37.v27.project_velocity(2.8*(target-mid)-.8*d.qvel[1],lo,hi,v37.LOW,horizon=.18,reserve=.035)
            world[1]+=np.clip(wanted-world[1],-C['lateral_cap']*(1-w),C['lateral_cap']*(1-w))
        cmd=np.clip(np.r_[rot.T@world,base[2]],v37.LO,v37.HI)
        self.handoff_events.append(dict(event='command',tick=self.handoff_tick,time=float(d.time),margin=float(margin),nonfoot=float(nf),
            loaded=int(np.sum(f>5.)),raw=raw.tolist(),command=world.tolist(),adjusted=bool(np.linalg.norm(raw-world)>1e-8)))
        return cmd
    def diagnostics(self):
        return super().diagnostics()|dict(handoff_events=self.handoff_events,handoff_trace=getattr(self.e,'handoff_trace',[]))
def worker(task):
    cache,ref,seed,domain,arm=task
    if arm=='old_reverse':return v43.worker(task)
    oldC,oldP=v40.ContactController,v40.ContactProbe
    class Ctl(Controller):ARM=arm
    v40.ContactController=Ctl;v40.ContactProbe=HandoffProbe
    try:r=v40.worker((cache,ref,seed,domain,'contact_'+arm,0))
    finally:v40.ContactController=oldC;v40.ContactProbe=oldP
    r['arm']=arm;return r
def historic(out):
    src=ROOT/'evidence/early_contact_v49';q=[]
    for s in ('train','validation','test'):
        for arm in ('v40','early_strict'):
            for x in v43.read(src,s,arm):
                f=(x.get('second_controller') or {}).get('foot_skill') or {}
                if f.get('status')!='STRICT_STEP_SUCCESS':continue
                t=f['events'][-1]['time'];tr=[r for r in x['second_trace'] if r[0]>t+1e-9 and r[0]<=t+2.0]
                q.append(dict(split=s,arm=arm,seed=x['seed'],status=x['status'],strict_finish=t,terminal_time=x['second_trace'][-1][0],
                    terminal_gap_s=x['second_trace'][-1][0]-t,post_window=tr,peak_obstacle=x['peak_obstacle_force_N'],
                    max_window_speed=max((r[5] for r in tr),default=None),min_window_upright=min((r[3] for r in tr),default=None)))
    out.mkdir(parents=True,exist_ok=True);(out/'historical_transients.json').write_text(json.dumps(q,indent=2))
def local(rows):
    ds=[r.get('second_controller') or {} for r in rows];f=[d.get('foot_skill') or {} for d in ds]
    strict=[i for i,s in enumerate(f) if s.get('status')=='STRICT_STEP_SUCCESS'];active=[i for i,d in enumerate(ds) if any(e.get('adjusted') for e in d.get('handoff_events',[]))]
    return dict(strict=len(strict),strict_goal=sum(rows[i]['success'] and rows[i]['numeric_valid'] for i in strict),
        modified=len(active),modified_goals=sum(rows[i]['success'] and rows[i]['numeric_valid'] for i in active),
        command_controls=sum(e.get('event')=='command' for d in ds for e in d.get('handoff_events',[])),
        changed_controls=sum(bool(e.get('adjusted')) for d in ds for e in d.get('handoff_events',[])),
        aborted=sum(any(e.get('event')=='abort' for e in d.get('handoff_events',[])) for d in ds),
        trace_controls=sum(len(d.get('handoff_trace',[])) for d in ds))
def run(cache,ref,out,split,workers,selected=None):
    arms=MODES if split=='train' else ('old_reverse','v40','early_strict',selected)
    tasks=[(cache,ref,n,d,a) for d,ns in FRESH[split].items() for n in ns for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as p:rows=list(p.map(worker,tasks))
    mm={}
    for a in arms:
        z=[r for r in rows if r['arm']==a];v43.save(out,split,a,z);mm[a]=v40.metrics(z)['all']|{'handoff':local(z)}
        print(split,a,mm[a],flush=True)
    if split=='train':
        def key(a):
            q=mm[a];return(q['numeric_valid'],-q['contacts']-q['exits']-q['falls'],q['goal_success'],q['handoff']['modified_goals'],-MODES.index(a))
        # Calibrate only a new variant that really changes an action on train;
        # if none, still test one fixed comparator without claiming learning.
        eligible=[a for a in MODES[3:] if mm[a]['handoff']['modified']>0] or list(MODES[3:])
        (out/'selection.json').write_text(json.dumps(dict(selected=max(eligible,key=key),dev_best=max(MODES,key=key),metrics=mm),indent=2))
def summarize(out):
    j=json.loads((out/'selection.json').read_text());sel=j['selected'];r=dict(config=C,selection=j,split={},promoted=False,gate=False)
    for s in FRESH:
        arms=MODES if s=='train' else ('old_reverse','v40','early_strict',sel)
        z={a:v43.read(out,s,a) for a in arms};b=z['old_reverse']
        for a,x in z.items():
            assert v30.match_setup(x,b)
            assert all(all(q[k]==p[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback')) for q,p in zip(x,b))
        common=[all(x[i]['numeric_valid'] for x in z.values()) for i in range(len(b))]
        r['split'][s]=dict(all={a:v40.metrics(x) for a,x in z.items()},common={a:v40.metrics([q for q,c in zip(x,common) if c]) for a,x in z.items()},common_n=sum(common),local={a:local(x) for a,x in z.items()},native_courses=sum(map(len,z.values())),native_substeps=sum(q['native_substeps'] for x in z.values() for q in x))
    r['gate']=all(v40.gate(r['split'][s][q][sel],r['split'][s][q][a]) for s in ('validation','test') for q in ('all','common') for a in ('old_reverse','v40','early_strict'))
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=('train','validation','test','all'),default='all');a=p.parse_args()
    if a.split=='all':historic(a.out)
    cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in FRESH if a.split=='all' else (a.split,):
        selected=json.loads((a.out/'selection.json').read_text())['selected'] if s!='train' else None
        run(cache,ref,a.out,s,a.workers,selected)
    if (a.out/'test_old_reverse.json.xz').exists():summarize(a.out)
