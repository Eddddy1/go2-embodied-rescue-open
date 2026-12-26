# SPDX-License-Identifier: Apache-2.0
"""Native full navigation course: body-envelope lower vs wider upper corridor.
Fresh paired normal-origin seeds and unchanged v21 actuator/collision/numeric
contract. A wider gap is not assumed safer: lateral crossover must occur in
the measured x-clear region between tall boxes, on the actual raised strip.
This is an oracle pose/map planning ablation, not learned world-model control.
"""
import argparse, fcntl, gzip, hashlib, json, lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_supported_continuation_v14 as v14
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
from training_public.terrain_envelope_v10 import digest

DOMAINS=v21.DOMAINS
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(DOMAINS)} for s,b,n in (("validation",27200,2),("test",27400,4))}
ARMS=("baseline","v18","lower_guard","upper_crossover")
B1,B2=v21.BOXES
GAP_X=(B1[0]+B1[2]+.02,B2[0]-B2[2]-.02)
LOW=(-.8,B2[1]-B2[3]);UP=(B2[1]+B2[3],.8)
GAP_RESERVE=.025
CROSS_LIMIT=420 # measured crossover consumes the same 480-control second budget
MAX_SECOND=480;MAX_GOAL=250

def bounds_margin(lo,hi,bounds,axis=1):return float(min(lo[axis]-bounds[0],bounds[1]-hi[axis]))
def project_velocity(v,lo,hi,bounds,axis=1,horizon=.20,reserve=GAP_RESERVE):
    low=(bounds[0]+reserve-lo[axis])/horizon;high=(bounds[1]-reserve-hi[axis])/horizon
    # If the projected interval is empty, recenter instead of forcing a
    # velocity sign pretending the entire collision envelope fits.
    if low>high:return float(np.clip((low+high)/2,-.28,.28))
    a=max(-.28,low);b=min(.28,high)
    return float(np.clip(v,a,b)) if a<=b else float(np.clip((low+high)/2,-.28,.28))

def local_cmd(e,world):
    psi=yaw(e);return np.clip(np.r_[rot(psi).T@np.asarray(world),np.clip(-2.8*psi-.18*e.data.qvel[5],-.65,.65)],LO,HI)

def cross_command(e):
    lo,hi=e.envelope.bounds(e.data);mid=.5*(lo+hi);v=e.data.qvel
    xref=float(np.mean(GAP_X));yref=float(np.mean(UP));ex=xref-mid[0];ey=yref-mid[1]
    vx=project_velocity(np.clip(2.0*ex-.40*v[0],-.15,.15),lo,hi,GAP_X,axis=0,horizon=.25)
    vx=float(np.clip(vx,-.16,.16));vy=project_velocity(np.clip(1.9*ey-.35*v[1],-.26,.26),lo,hi,(-.8,.8),horizon=.20)
    # Keep the x-span centered before demand toward the other lane.
    if abs(ex)>.10 or bounds_margin(lo,hi,GAP_X,0)<.04:vy*=.35
    return local_cmd(e,[vx,vy])

def guarded_command(e,side,passed):
    if passed:return local_cmd(e,[0.,0.])
    lo,hi=e.envelope.bounds(e.data);mid=.5*(lo+hi);d=e.data;bounds=LOW if side<0 else UP;center=float(np.mean(bounds));err=center-mid[1]
    blend=1. if side>0 else np.clip((d.qpos[0]-v14.TARGET1)/.26,0.,1.)
    if side<0: center=(1.-blend)*v14.CENTER1+blend*center;err=center-mid[1]
    # Feedback on full projected body envelope rather than root center.
    vy=project_velocity(3.6*err-.65*d.qvel[1],lo,hi,bounds,horizon=.18)
    # A small error should not induce the abrupt stop/restart that previously
    # stalled the frozen gait on the 13cm strip. Keep bounded positive demand.
    margin=bounds_margin(lo,hi,bounds);vx=float(np.clip(.42-1.7*max(0.,abs(err)-.025)-.30*abs(yaw(e))-.6*max(0.,.04-margin),.27,.42))
    # Pre-turn geometry must be feasible before approaching obstacle; no
    # assertion of dynamic safety from this soft command projection.
    if hi[1]-lo[1] > bounds[1]-bounds[0]-.01: vx=.18
    return local_cmd(e,[vx,vy])

def goal_command(e,side,clear):
    if clear:return v21.goal_return_command(e,True)
    d=e.data;lo,hi=e.envelope.bounds(d);mid=.5*(lo+hi);b=LOW if side<0 else UP
    w=np.array([.23,project_velocity(2.3*(np.mean(b)-mid[1])-.28*d.qvel[1],lo,hi,b,horizon=.20)])
    return local_cmd(e,w)

def make_course(cache,ref,seed,domain):
    with (cache/'.v13_gap_build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=v21.CourseProbe(cache,'fixed' if seed%2==0 else 'irregular',ref);setup=e.domain_reset(seed,domain);fcntl.flock(lock,fcntl.LOCK_UN)
    return e,setup

def candidate(task,callback=None):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);e,setup=make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].copy()
    first,ptrace,_=v14.prefix(e);handoff=v14.support(e);first_steps=e.substeps;status='FIRST_'+first;cross=[];rows=[];goals=[];side=1 if arm=='upper_crossover' else -1;cross_ok=side<0;second_ok=False;passed=False;stable=0;goal_stable=0;strip_clear=False;rear_clear=False;min_cross_margin=None;min_passage_margin=None;adjusted_controls=0;cross_steps=0;second_steps=0;goal_steps=0
    def step(cmd,k,phase,out):
        nonlocal adjusted_controls
        e.course_phase=phase;e.active=True;st,row=v21.native(e,cmd,k);out.append(row);adjusted_controls+=1
        if callback:callback(e,phase,st)
        return st,row
    if first=='SUCCESS':
        e.course_arm='baseline';e.active=True;e.init_course_controller()
        if side>0:
            stable=0;status='CROSS_TIMEOUT';lo,hi=e.envelope.bounds(e.data);margin=bounds_margin(lo,hi,GAP_X,0);min_cross_margin=margin
            # Never enter the opposing lane without measured full rear/front clearance.
            if margin<0:status='CROSS_ADMISSION_REJECT'
            else:
                for _ in range(CROSS_LIMIT):
                    st,row=step(cross_command(e),0,'CROSSOVER',cross);lo,hi=e.envelope.bounds(e.data);margin=bounds_margin(lo,hi,GAP_X,0);min_cross_margin=min(min_cross_margin,margin)
                    if st!='RUNNING':status='CROSS_'+st;break
                    if margin<0:status='CROSS_X_MARGIN_EXIT';break
                    mid=.5*(lo+hi);inside=bounds_margin(lo,hi,UP)>.015
                    stable=stable+1 if inside and abs(mid[1]-np.mean(UP))<.05 and row[5]<.13 and abs(row[4])<.20 and row[3]>.92 else 0
                    if stable>=15:cross_ok=True;status='CROSS_SUCCESS';break
            cross_steps=e.substeps-first_steps
        if cross_ok:
            status='SECOND_TIMEOUT';stable=0
            i=int(e.terrain_ids[2]);R=e.data.geom_xmat[i].reshape(3,3);strip_xmax=float(e.data.geom_xpos[i,0]+np.abs(R[0])@e.model.geom_size[i])
            # Same total SECOND control budget including the crossover.
            for _ in range(max(0,MAX_SECOND-len(cross))):
                if e.data.qpos[0]>=v14.TARGET2:passed=True
                st,row=step(guarded_command(e,side,passed),0,'SECOND',rows);lo,hi=e.envelope.bounds(e.data);strip_clear|=bool(lo[0]>=strip_xmax)
                if hi[0]>=B2[0]-B2[2] and lo[0]<=B2[0]+B2[2]:
                    margin=bounds_margin(lo,hi,UP if side>0 else LOW);min_passage_margin=margin if min_passage_margin is None else min(min_passage_margin,margin)
                if st!='RUNNING':status='SECOND_'+st;break
                stable=stable+1 if passed and row[1]>=v14.TARGET2-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
                if stable>=15:second_ok=True;status='SECOND_SUCCESS';break
            second_steps=e.substeps-first_steps-cross_steps
            if second_ok:
                status='GOAL_TIMEOUT';goal_stable=0
                for _ in range(MAX_GOAL):
                    lo,_=e.envelope.bounds(e.data);rear_clear=bool(lo[0]>=B2[0]+B2[2]+.02)
                    st,row=step(goal_command(e,side,rear_clear),0,'GOAL',goals)
                    if st!='RUNNING':status='GOAL_'+st;break
                    dist=float(np.linalg.norm(e.data.qpos[:2]-v21.GOAL));goal_stable=goal_stable+1 if rear_clear and dist<v21.GOAL_RADIUS and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
                    if goal_stable>=15:status='SUCCESS';break
                goal_steps=e.substeps-first_steps-cross_steps-second_steps
    return {'seed':seed,'domain':domain,'terrain':'fixed' if seed%2==0 else 'irregular','arm':arm,'setup':setup,'initial_xy':origin.tolist(),'first_status':first,'first_trace_sha256':digest(np.asarray(ptrace)),'first_substeps':first_steps,'handoff':handoff,'second_success':second_ok,'status':status,'success':status=='SUCCESS','final_xy':e.data.qpos[:2].tolist(),'goal_distance':float(np.linalg.norm(e.data.qpos[:2]-v21.GOAL)),'native_substeps':e.substeps,'cross_substeps':cross_steps,'second_substeps':second_steps,'goal_return_substeps':goal_steps,'cross_eligible':first=='SUCCESS' and side>0,'cross_success':cross_ok if side>0 else None,'cross_controls':len(cross),'second_controls':len(rows),'goal_stable_controls':goal_stable,'min_cross_x_margin_m':min_cross_margin,'min_passage_margin_m':min_passage_margin,'peak_body_edge_m':e.max_edge,'peak_obstacle_force_N':e.peak_force,'numeric_valid':not e.numeric_invalid,'peak_total_normal_N':e.sample_peak_total_force,'min_contact_distance_m':e.sample_min_dist,'physics_force_samples':e.sample_n,'strip_rear_clear':strip_clear,'adjusted_controls':adjusted_controls,'new_controls':0,'new_started':0,'new_done':0,'cross_trace':cross,'second_trace':rows,'goal_trace':goals,'cross_trace_sha256':digest(np.asarray(cross)),'second_trace_sha256':digest(np.asarray(rows)),'goal_trace_sha256':digest(np.asarray(goals))}

def worker(task):return v21.worker(task) if task[-1] in ('baseline','v18') else candidate(task)

def stats(rows):
    d=v21.stats(rows)
    for k in d:
        rr=rows if k=='all' else [r for r in rows if r['second_success']] if k=='conditional_second_pass' else [r for r in rows if r['domain']==k or r['terrain']==k]
        d[k]['cross_margin_exits']=sum(r['status']=='CROSS_X_MARGIN_EXIT' for r in rr);d[k]['cross_admission_rejects']=sum(r['status']=='CROSS_ADMISSION_REJECT' for r in rr);d[k]['cross_eligible']=sum(bool(r.get('cross_eligible')) for r in rr);d[k]['cross_success']=sum(bool(r.get('cross_success')) for r in rr)
    return d

def gate(a,b):
    return v21.gate(a,b) and all(a[k]['cross_margin_exits']<=b[k]['cross_margin_exits'] for k in (*DOMAINS,'fixed','irregular'))

def run(cache,ref,out,workers,split):
    out.mkdir(parents=True,exist_ok=True);tasks=[(cache,ref,s,d,a) for d,ss in SEEDS[split].items() for s in ss for a in ARMS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(worker,tasks))
    for arm in ARMS:
        rr=[r for r in results if r['arm']==arm];path=out/f'{split}_{arm}.json.xz';path.write_bytes(lzma.compress(json.dumps(rr,separators=(',',':')).encode(),preset=6));print(split,arm,stats(rr)['all'],flush=True)

def summarize(out):
    report={'scope':__doc__,'geometry':{'gap_x_m':GAP_X,'lower_m':LOW,'upper_m':UP,'reserve_m':GAP_RESERVE},'seeds':SEEDS,'arms':ARMS,'gate':{},'split':{}}
    for split in SEEDS:
        rr={a:json.loads(lzma.decompress((out/f'{split}_{a}.json.xz').read_bytes())) for a in ARMS};base=rr['baseline'];assert all(v21.matched(base,rr[a]) for a in ARMS[1:]);common=[all(rr[a][j]['numeric_valid'] for a in ARMS) for j in range(len(base))]
        report['split'][split]={'all':{a:stats(r) for a,r in rr.items()},'common':{a:stats([x for x,ok in zip(r,common) if ok]) for a,r in rr.items()},'common_n':sum(common),'native_courses':sum(len(r) for r in rr.values()),'native_substeps':sum(x['native_substeps'] for r in rr.values() for x in r),'numeric_invalid':[{k:x[k] for k in ('seed','arm','domain','status','peak_total_normal_N')} for r in rr.values() for x in r if not x['numeric_valid']]}
    for a in ARMS[1:]:report['gate'][a]=all(gate(report['split'][s][q][a],report['split'][s][q][b]) for s in SEEDS for q in ('all','common') for b in ('baseline','v18') if a!=b)
    report['promoted']=False;(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=tuple(SEEDS)+('all',),default='all');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in (SEEDS if a.split=='all' else [a.split]):run(cache,ref,a.out,a.workers,s)
    if all((a.out/f'{s}_{r}.json.xz').exists() for s in SEEDS for r in ARMS):summarize(a.out)
