# SPDX-License-Identifier: Apache-2.0
"""Native normal-start first-gap yaw-locked lateral tracking and frozen response MPC."""
import argparse,fcntl,gzip,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_origin_gap_v13 as v13
from training_public.terrain_motion_model_v11 import get_x,load_model,rot,yaw,wrap,LO,HI
from training_public.terrain_turn_route_v11 import CollisionStop
SEEDS={'development':list(range(15100,15106)), 'validation':list(range(15120,15128)), 'test':list(range(15140,15152))}
OLD={'heading':-.7,'distance':.37,'stages':1}
CANDIDATES=[
 dict(mode='direct',k=2.4,d=.25,v=.32,vy=.28,ramp=.22),
 dict(mode='predictive',k=2.4,d=.25,v=.32,vy=.28,ramp=.22),
 dict(mode='predictive',k=3.1,d=.4,v=.27,vy=.34,ramp=.22)]
RISK=('CONTACT','FALL','BODY_CLEARANCE_EXIT')
CENTER=v13.CENTER
def desired(e,p,entered):
    d=e.data;x,y=d.qpos[:2];vx,vy=d.qvel[:2];psi=yaw(e)
    if e.crossed:return np.array([0.,0.,np.clip(-2*psi,-.6,.6)])
    ey=CENTER-y
    # lateral correction begins in the open area; forward speed limited until lane captured.
    # stop pushing forward before the first tall collider if not aligned.
    if entered:fx=.42
    else:
        fx=p['v'] if x<.38 else float(np.clip((.68-x)*1.5,.0,p['v']))
        fx*=float(np.clip(1.2-abs(ey)*1.4,.22,1.))
        if x>.58 and abs(ey)>.07:fx=0.
    fy=float(np.clip(p['k']*ey-p['d']*vy,-p['vy'],p['vy']))
    # smooth envelope-aware outward braking before native boundary monitor trips.
    lo,hi=e.envelope.bounds(d);future_y=y+.20*vy
    fy=float(np.clip(fy,(-.765-(future_y+(lo[1]-y)))/.25,(.765-(future_y+(hi[1]-y)))/.25))
    fy=float(np.clip(fy,-p['vy'],p['vy']))
    return np.r_[rot(psi).T@np.array([fx,fy]),np.clip(-2.2*psi,-.65,.65)]
def command(e,wanted,p,predict,last):
    lo=np.maximum(LO,last-np.array([p['ramp'],p['ramp'],.40]));hi=np.minimum(HI,last+np.array([p['ramp'],p['ramp'],.40]))
    base=np.clip(wanted,lo,hi)
    if p['mode']=='direct':return base
    grids=[np.unique(np.clip([0.,base[0],base[0]-.15,base[0]+.15],lo[0],hi[0])),
           np.unique(np.clip([0.,base[1],base[1]-.14,base[1]+.14],lo[1],hi[1])),
           np.unique(np.clip([0.,base[2],base[2]-.24,base[2]+.24],lo[2],hi[2]))]
    cmds=np.stack(np.meshgrid(*grids,indexing='ij'),-1).reshape(-1,3)
    x=np.repeat(get_x(e,base)[None],len(cmds),axis=0);x[:,6:9]=cmds
    predicted=predict(x);psi=yaw(e);R=rot(psi);dp=predicted[:,:2]@R.T;vel=predicted[:,3:5]@R.T
    vw=R@wanted[:2]
    # state-dependent measured geometry and learned 0.2s displacement; no oracle future terrain.
    # penalty for predicted outward excursion is not a certified swept envelope.
    a,b=e.envelope.bounds(e.data);margin=.06*np.abs(predicted[:,2])
    low=a[1]+dp[:,1]-margin;high=b[1]+dp[:,1]+margin
    risk=3000*(np.maximum(-.77-low,0.)**2+np.maximum(high-.77,0.)**2)
    cost=((vel[:,0]-vw[0])/.24)**2+2.5*((vel[:,1]-vw[1])/.17)**2+1.4*((psi+predicted[:,2])/.15)**2
    cost+=((dp[:,0]-.2*vw[0])/.07)**2+2.0*((dp[:,1]-.2*vw[1])/.055)**2
    cost+=risk+40*np.maximum(.92-predicted[:,6],0.)**2+.10*np.sum(((cmds-base)/[.3,.25,.6])**2,axis=1)
    return cmds[int(np.argmin(cost))]
def entrance(e):
    x,y=e.data.qpos[:2];return .45<=x<=.81 and abs(y-CENTER)<=.065 and abs(yaw(e))<.15 and abs(e.data.qvel[1])<.12 and e.data.xmat[e.base,8]>.91
def approach(e,p,predict,trace,events):
    v13.old.execute(e,[.15,0,0],trace,'WARMUP',30)
    entered=False;last=np.array([.15,0.,0.]);best=float(e.data.qpos[0]);unchanged=0
    for _ in range(90):
        x,y=e.data.qpos[:2]
        if not entered and entrance(e):
            entered=True;events.append(dict(event='DYNAMIC_ENTRANCE',accepted=True,xy=e.data.qpos[:2].tolist(),yaw=yaw(e),velocity=e.data.qvel[:2].tolist(),native_substeps=e.substeps))
        if not entered and x>.81:raise v13.old.Stop('ENTRANCE_MISS')
        if entered and not e.crossed:
            if x>best+.015:best=float(x);unchanged=0
            else:unchanged+=1
            if unchanged>=25:raise v13.old.Stop('GAP_STALL')
        wanted=desired(e,p,entered);last=command(e,wanted,p,predict,last)
        lb,ub=e.envelope.bounds(e.data)
        events.append(dict(event='TRACK_WINDOW',phase='GAP' if entered else 'ENTRY',native_substeps=e.substeps,xy=e.data.qpos[:2].tolist(),vxy=e.data.qvel[:2].tolist(),yaw=yaw(e),body_y=[float(lb[1]),float(ub[1])],wanted=wanted.tolist(),command=last.tolist()))
        v13.old.execute(e,last,trace,'GAP' if entered else 'LATERAL_ENTRY',10)
    raise v13.old.Stop('GAP_TIMEOUT' if entered else 'ENTRANCE_TIMEOUT')
def trial(item):
    cache,path,seed,arm,p,w=item;torch.set_num_threads(1)
    if arm=='v13':return v13.trial((cache,path,seed,'staged',OLD,w))
    predict=load_model(w)
    with (Path(cache)/'.origin_gap_v13_model.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=v13.StrictProbe(cache,'fixed' if seed%2==0 else 'irregular',path)
    e.reset(seed=seed);e.substeps=0;trace=[];events=[dict(event='NORMAL_RESET',initial_xy=e.data.qpos[:2].tolist())];status='TIMEOUT'
    try:approach(e,p,predict,trace,events)
    except v13.Crossed:status='SUCCESS'
    except CollisionStop:status='CONTACT'
    except v13.old.Stop as ex:status=str(ex)
    return v13.receipt(e,seed,arm,status,trace,events)
def summary(rows):return {'all':v13.summary(rows),**{m:v13.summary([r for r in rows if r['terrain']==m]) for m in ('fixed','irregular')}}
def gate(a,b):
    return a['all']['success']>b['all']['success'] and all(a[m]['success']>=b[m]['success'] and all(a[m]['statuses'].get(k,0)<=b[m]['statuses'].get(k,0) for k in RISK) for m in ('fixed','irregular'))
def run(cache,ref,out,workers):
    out.mkdir(parents=True,exist_ok=False);cache=ensure_assets(cache);path=fetch_reference(ref)
    with np.load(ROOT/'models/terrain_motion_model_v11.npz',allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    rep=dict(scope='normal reset original first tall obstacle, no push, ideal pose, native strict 2ms AABB and tall-obstacle force, same v13 crossing terminal. No full route',seeds=SEEDS,baseline=OLD,candidates=CANDIDATES,development=[])
    def save():
        with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def execute(split,arm,p):
            rows=list(pool.map(trial,[(cache,path,s,arm,p,w) for s in SEEDS[split]]));q=dict(summary=summary(rows),trials=rows)
            print(split,arm,p,q['summary'],flush=True);return q
        for p in CANDIDATES:
            q=execute('development',p['mode'],p);rep['development'].append(dict(params=p,**q));save()
        def score(q):
            s=q['summary']['all'];return (s['success'],-sum(s['statuses'].get(k,0) for k in RISK),s['entrance'],sum(t['final_xy'][0] for t in q['trials']))
        p=max(rep['development'],key=score)['params'];rep['selected']=p;save()
        for split in ('validation','test'):
            rep[split]={}
            for arm,param in [('v13',OLD),('selected',p)]:
                rep[split][arm]=execute(split,arm,param);save()
            rep[split+'_gate']=gate(rep[split]['selected']['summary'],rep[split]['v13']['summary']);save()
    rep['first_gap_candidate_passed']=rep['validation_gate'] and rep['test_gate'];rep['route_promotion']=False;save()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args();run(a.cache,a.reference_cache,a.output,a.workers)
