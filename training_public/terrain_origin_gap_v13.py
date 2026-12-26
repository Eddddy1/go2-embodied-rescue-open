# SPDX-License-Identifier: Apache-2.0
"""Original normal-reset origin to first obstacle crossing; native strict body guard."""
import argparse,gzip,json,math,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_continuous_route_v12 as old
from training_public.terrain_gap_probe_v12 import GapProbe,ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import load_model,rot,yaw,wrap
from training_public.terrain_arrival_v12 import teacher,PARAMS
SEEDS={'development':list(range(14100,14104)), 'validation':list(range(14120,14126)), 'test':list(range(14140,14148))}
CANDIDATES=[{'heading':-.70,'distance':.37,'stages':1},{'heading':-.65,'distance':.37},{'heading':-.75,'distance':.37},{'heading':-.68,'distance':.39}]
CENTER=(-.14-.8)/2
TARGET_X=1.35+.12+.42
class Crossed(Exception):pass
class StrictProbe(GapProbe):
    def __init__(self,*args):
        super().__init__(*args);self.max_edge=0.;self.crossed=False;self.cross_stable=0;self.way=0;self.events=[]
    def advance(self):
        try:super().advance()
        except ClearanceStop:raise old.Stop('BODY_CLEARANCE_EXIT')
        d=self.data;up=float(d.xmat[self.base,8])
        if self.t>15 and (up<.55 or d.qpos[2]<.19):raise old.Stop('FALL')
        if self.substeps>=17000:raise old.Stop('TIMEOUT')
        if d.qpos[0]>=TARGET_X:self.crossed=True
        good=self.crossed and d.qpos[0]>=TARGET_X and np.linalg.norm(d.qvel[:2])<.12 and abs(wrap(yaw(self)))<.20 and up>.92
        self.cross_stable=self.cross_stable+1 if good else 0
        if self.cross_stable>=15:raise Crossed
def receipt(e,seed,arm,status,trace,events):
    return dict(seed=seed,terrain='fixed' if seed%2==0 else 'irregular',arm=arm,status=status,success=status=='SUCCESS',passed_x=bool(e.crossed),final_xy=e.data.qpos[:2].tolist(),final_yaw_rad=yaw(e),native_substeps=e.substeps,sim_time_s=float(e.data.time),peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,events=events,trace=trace)
def arrival(e,heading,distance,predict,trace):
    if not .345<=distance<=.395:raise ValueError('outside qualified isolated domain')
    origin=e.data.qpos[:2].copy();target=origin+rot(heading)@np.array([distance,0.])
    stable=0
    for _ in range(20):
        c,_=teacher(e,origin,heading,distance,predict,PARAMS[1]);rows=old.execute(e,c,trace,'ARRIVAL')
        for r in rows:
            good=np.linalg.norm(np.array(r[:2])-target)<.065 and abs(wrap(heading-r[2]))<.18 and r[3]<.12 and r[4]>.92
            stable=stable+1 if good else 0
        if stable>=15:return True,target
    return False,target
def entrance_ok(e):
    x,y=e.data.qpos[:2]
    return .45<=x<=.81 and abs(y-CENTER)<=.065 and abs(yaw(e))<.15 and np.linalg.norm(e.data.qvel[:2])<.16 and e.data.xmat[e.base,8]>.91
def approach(e,predict,p,trace,events):
    old.execute(e,[.15,0,0],trace,'WARMUP',30)
    for i in range(p.get('stages',2)):
        h=p['heading']
        if i==1 and 'adapt' in p:
            d=np.array([.66,CENTER])-e.data.qpos[:2];h=math.atan2(d[1],d[0])
        if abs(wrap(h-yaw(e)))>.15:
            if not old.turn(e,h,predict,trace):raise old.Stop('TURN_TIMEOUT')
        ok,t=arrival(e,h,p['distance'],predict,trace)
        events.append(dict(event='ARRIVAL',target=t.tolist(),xy=e.data.qpos[:2].tolist(),success=ok))
        if not ok:raise old.Stop('ARRIVAL_FAIL')
    if not old.turn(e,0.,predict,trace):raise old.Stop('ALIGN_FAIL')
    if p.get('stages')==1:
        # Align before approaching box, leaving room for turn-induced lateral drift.
        for _ in range(100):
            if entrance_ok(e):break
            x,y=e.data.qpos[:2]
            if x>.81:break
            psi=yaw(e);world=np.array([.32 if x<.65 else 0.,np.clip(2.3*(CENTER-y),-.22,.22)])
            old.execute(e,np.r_[rot(psi).T@world,np.clip(2*wrap(-psi),-.6,.6)],trace,'ENTRY_TRACK',1)
    events.append(dict(event='ENTRANCE',xy=e.data.qpos[:2].tolist(),yaw=yaw(e),accepted=bool(entrance_ok(e))))
    if not entrance_ok(e):raise old.Stop('ENTRANCE_MISS')
    for _ in range(260):
        psi=yaw(e);x,y=e.data.qpos[:2];world=np.zeros(2) if e.crossed else np.array([.42,np.clip(2.3*(CENTER-y),-.14,.14)])
        cmd=np.r_[rot(psi).T@world,np.clip(2*wrap(-psi),-.6,.6)]
        old.execute(e,cmd,trace,'GAP',1)
    raise old.Stop('GAP_TIMEOUT')
def trial(item):
    cache,path,seed,arm,p,weights=item;torch.set_num_threads(1);predict=load_model(weights)
    with (Path(cache)/'.origin_gap_v13_model.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        e=StrictProbe(cache,'fixed' if seed%2==0 else 'irregular',path)
    e.reset(seed=seed);e.substeps=0
    trace=[];events=[dict(event='NORMAL_RESET',initial_xy=e.data.qpos[:2].tolist())]
    status='TIMEOUT'
    try:
        if arm=='staged':approach(e,predict,p,trace,events)
        else:
            # Reuse unchanged v12 controller with strict per-substep guard and
            # first obstacle stable crossing terminal in the same initial MjData.
            prev=old.GuardProbe;old.GuardProbe=lambda *_:e
            try:r=old.case(cache,path,predict,seed,p);status=r['status'];trace=r['trace'];events+=r['events']
            finally:old.GuardProbe=prev
    except Crossed:status='SUCCESS'
    except CollisionStop:status='CONTACT'
    except old.Stop as ex:status=str(ex)
    return receipt(e,seed,arm,status,trace,events)
def summary(rows):
    return dict(n=len(rows),success=sum(r['success'] for r in rows),passed_x=sum(r['passed_x'] for r in rows),entrance=sum(any(q.get('accepted') for q in r['events']) for r in rows),statuses={k:sum(r['status']==k for r in rows) for k in sorted({r['status'] for r in rows})})
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(ROOT/'models/terrain_motion_model_v11.npz',allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    base=json.loads(old.CONFIG.read_text())['candidates'][0]
    rep=dict(scope='normal reset to first original tall obstacle fully behind body and stable; not full route, no push; ideal pose and native 500Hz body AABB .8 and contact >1N',seeds=SEEDS,candidates=CANDIDATES,development=[])
    def save():
        with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def execute(split,arm,p):
            rows=list(pool.map(trial,[(cache,path,s,arm,p,w) for s in SEEDS[split]]));q=dict(summary=summary(rows),trials=rows);print(split,arm,p,q['summary'],flush=True);return q
        for p in CANDIDATES:
            q=execute('development','staged',p);rep['development'].append(dict(params=p,**q));save()
        def score(q):
            s=q['summary'];return (s['success'],-sum(s['statuses'].get(k,0) for k in ['CONTACT','FALL','BODY_CLEARANCE_EXIT']),s['entrance'],sum(t['final_xy'][0] for t in q['trials']))
        p=max(rep['development'],key=score)['params'];rep['selected']=p;save()
        for split in ('validation','test'):
            rep[split]={}
            for arm,param in [('v12',base),('staged',p)]:
                rep[split][arm]=execute(split,arm,param);save()
            a=rep[split]['staged']['trials'];b=rep[split]['v12']['trials']
            rep[split+'_gate']=summary(a)['success']>summary(b)['success'] and all(sum(r['status']==k and r['terrain']==m for r in a)<=sum(r['status']==k and r['terrain']==m for r in b) for k in ['CONTACT','FALL','BODY_CLEARANCE_EXIT'] for m in ['fixed','irregular'])
            save()
    rep['route_promotion']=False;save()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
