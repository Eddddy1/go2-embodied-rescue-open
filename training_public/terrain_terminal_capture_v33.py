# SPDX-License-Identifier: Apache-2.0
"""Native first-gap terminal capture and anticipatory margin ablation.
Original normal reset, same physical course/goal/risk and per-stage budget.
No learned low-level actor or unqualified world model is used. Native phase
receipts distinguish rear-clear terminal states from obstacle occupancy.
"""
import argparse,json,lzma
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_corridor_route_v27 as v27
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_supported_continuation_v14 as v14
from training_public.terrain_motion_model_v11 import yaw,rot

DOMAINS=v21.DOMAINS
DEV={d:list(range(33000+20*i,33002+20*i)) for i,d in enumerate(DOMAINS)}
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(DOMAINS)} for s,b,n in (("validation",33200,2),("test",33400,4))}
ARMS=('baseline','v30_reacquire','capture_only','anticipatory_capture')
C= {'capture_trigger_x':float(v14.TARGET1-.12),'capture_target_x':float(v14.TARGET1+.035),'rear_margin':.02,'outer_reserve':.025,'predict_horizon':.14,'capture_y_center':-.47}
B1,B2=v21.BOXES;FACE_X=v30.FACE_X;FACE_REAR=v30.FACE_REAR;LANE=v30.LANE;CENTER=v30.CENTER
OBS_FIELDS=['time','x','y','z','upright','yaw','vx','vy','vz','wy','lo_x','hi_x','lo_y','hi_y','loaded_feet','nonfoot_N','max_slip','peak_total_normal_N','cmd_vx','cmd_vy','cmd_yaw','phase']

def measurement(e):
    d=e.data;lo,hi=e.envelope.bounds(d);load,slip,nonfoot,max_slip=e.contact_probe.sample()
    phase=0 if d.qpos[0]<v30.ENTRY_X else (2 if lo[0]>=FACE_REAR+.02 else 1)
    return [float(d.time),*d.qpos[:3].tolist(),float(d.xmat[e.base,8]),float(yaw(e)),*d.qvel[:3].tolist(),float(d.qvel[4]),float(lo[0]),float(hi[0]),float(lo[1]),float(hi[1]),int(np.sum(load>5.)),float(nonfoot),float(max_slip),float(e.sample_peak_total_force),*np.asarray(e.cmd).tolist(),phase]

def observed_prefix(e,fn,detail=False):
    """Observe only actual native physical steps; include partial risk stop.
    No oracle force injection, no contact label fabrication."""
    samples=[];orig=e.advance
    def advance():
        try:orig()
        finally:samples.append(measurement(e))
    e.advance=advance
    try:status,tr,cmd=fn(e)
    finally:e.advance=orig
    a=np.asarray(samples,float);last=a[-1] if len(a) else np.zeros(len(OBS_FIELDS));phases={str(k):int(np.sum(a[:,-1]==k)) for k in (0,1,2)} if len(a) else {}
    diag={'sample_count':len(samples),'phase_controls':phases,'phase_at_stop':int(last[-1]),'terminal_rear_clear':bool(last[10]>=FACE_REAR+.02),'target_x_reached':bool(len(a) and np.max(a[:,1])>=v14.TARGET1),'last':dict(zip(OBS_FIELDS,last.tolist())),'peak_nonfoot_N':float(np.max(a[:,15])) if len(a) else 0.,'max_abs_outward_vy_mps':float(np.max(np.maximum(-a[:,7],0))) if len(a) else 0.,'min_outer_margin_m':float(np.min(.8+a[:,12])) if len(a) else None};e.v33_measure=diag
    if detail:diag['trace']=samples
    return status,tr,cmd

def capture_command(e):
    """Feedback only in actual inter-box corridor, forward+terminal hold.
    Preserve lateral correction until stable; projected requested velocities
    are not a physics or safety guarantee."""
    d=e.data;lo,hi=e.envelope.bounds(d);mid=.5*(lo+hi);psi=yaw(e);x=float(d.qpos[0]);rear=lo[0]>=FACE_REAR+C['rear_margin']
    vx=float(np.clip(2.2*(C['capture_target_x']-x)-.45*d.qvel[0],-.10,.30))
    # Never back toward first tall box when close to its rear face.
    if lo[0]<FACE_REAR+.06:vx=max(vx,0.)
    vx=v27.project_velocity(vx,lo,hi,(FACE_REAR+.02,B2[0]-B2[2]-.02),axis=0,horizon=.18,reserve=.015)
    vx=float(np.clip(vx,-.10,.30))
    vy=v27.project_velocity(2.8*(C['capture_y_center']-mid[1])-.60*d.qvel[1],lo,hi,(-.8,.8),axis=1,horizon=.18,reserve=C['outer_reserve'])
    vy=float(np.clip(vy,-.22,.22));return np.r_[rot(psi).T@np.array([vx,vy]),np.clip(-2.5*psi-.15*d.qvel[5],-.65,.65)]

def prefix(e,anticipatory=False):
    d=e.data;origin=d.qpos[:2].copy();goal=np.array([origin[0]+.10,CENTER]);rows=[];commands=[];stable=0;entry=False;passed=False;hold=False;hold_stable=0;capture=False
    diag={'approach_controls':0,'traverse_controls':0,'guard_controls':0,'reacquire_entries':0,'reacquire_controls':0,'reacquire_releases':0,'entry_accepted':False,'first_rear_clear':False,'capture_started':False,'capture_controls':0,'capture_start_x':None,'capture_loss_rear':0,'capture_start_margin':None,'anticipated_guard_controls':0}
    e.v33_controller=diag
    # Same v30 original crab approach and physical entry-reacquisition contract.
    for _ in range(22):
        c=v14.approach(e,goal,'analytic',None);st,z=v14.move(e,c,10);rows+=z;commands.extend([c.tolist()]*len(z));diag['approach_controls']+=len(z)
        if st!='RUNNING':return st,rows,commands
        if abs(d.qpos[1]-CENTER)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:break
    else:return 'APPROACH_TIMEOUT',rows,commands
    for _ in range(v30.TRAVERSE):
        lo,hi,mid,margin=v30.state(e);psi=yaw(e);old_ok=bool(abs(d.qpos[1]-CENTER)<.085 and abs(psi)<.20);robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-CENTER)<.08)
        if not entry:
            if not hold and d.qpos[0]>=v30.ENTRY_X-.07 and not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
            if hold:
                if hi[0]>=FACE_X-.02 and not robust_ok:return 'REALIGN_FRONT_GUARD',rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=v30.REACQUIRE_STABLE:hold=False;diag['reacquire_releases']+=1
            if not hold and d.qpos[0]>=v30.ENTRY_X:
                if not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
                else:entry=True;diag['entry_accepted']=True
        if d.qpos[0]>=v14.TARGET1:passed=True
        rear=lo[0]>=FACE_REAR+C['rear_margin']
        if not capture and entry and rear and d.qpos[0]>=C['capture_trigger_x']:
            capture=True;diag['capture_started']=True;diag['capture_start_x']=float(d.qpos[0]);diag['capture_start_margin']=float(min(lo[0]-FACE_REAR-.02,.8+lo[1],.8-hi[1]))
        if capture and rear:
            c=capture_command(e);diag['capture_controls']+=1
        else:
            if capture and not rear:diag['capture_loss_rear']+=1
            base=np.array([.42,np.clip(2.3*(CENTER-d.qpos[1]),-.14,.14)])
            alpha=float(np.clip((.085-margin)/.065,0.,1.));orig_alpha=alpha
            if anticipatory:
                # Predict only lateral displacement over a short fixed time
                # using measured current velocity (not unqualified world model).
                projected=min(lo[1]+C['predict_horizon']*d.qvel[1]-LANE[0],LANE[1]-hi[1]-C['predict_horizon']*d.qvel[1]);alpha=max(alpha,float(np.clip((.085-projected)/.065,0.,1.)))
                if alpha>orig_alpha+1e-6:diag['anticipated_guard_controls']+=1
            if hold:c=v30.first_command(e,False,True)
            elif passed and not rear:
                # Preserve positive advance until actual rear clearance,
                # not a stop at root x alone. Do not alter physical guards.
                world=np.array([.15,base[1]]);c=np.r_[rot(psi).T@world,np.clip(-2*psi,-.6,.6)]
            elif alpha>0:
                vy=v27.project_velocity(3.5*(CENTER-mid[1])-.5*d.qvel[1],lo,hi,LANE,horizon=.2);w=np.array([.42-.06*alpha,(1-alpha)*base[1]+alpha*vy]);c=np.r_[rot(psi).T@w,np.clip(-(2+.6*alpha)*psi-.12*alpha*d.qvel[5],-.65,.65)];diag['guard_controls']+=1
            else:c=np.r_[rot(psi).T@base,np.clip(-2*psi,-.6,.6)]
        st,z=v14.move(e,c,1);rows+=z;commands.append(np.asarray(c).tolist());diag['traverse_controls']+=1;diag['reacquire_controls']+=int(hold)
        lo,hi,mid,margin=v30.state(e);diag['first_rear_clear']=bool(lo[0]>=FACE_REAR+.02)
        if st!='RUNNING':return st,rows,commands
        if z:
            row=z[-1];passed|=row[1]>=v14.TARGET1
            stable=stable+1 if passed and diag['first_rear_clear'] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:return 'SUCCESS',rows,commands
    return 'GAP_TIMEOUT',rows,commands

def worker(task,detail=False):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);old=v14.prefix;holder=[]
    def p(e):
        holder.append(e)
        fn=old if arm=='baseline' else (lambda x:v30.prefix(x,True)) if arm=='v30_reacquire' else (lambda x:prefix(x,arm=='anticipatory_capture'))
        return observed_prefix(e,fn,detail)
    v14.prefix=p
    try:r=v21.worker((cache,ref,seed,domain,'baseline')) if arm=='baseline' else v27.candidate((cache,ref,seed,domain,'lower_guard'))
    finally:v14.prefix=old
    r['arm']=arm;r['first_measure']=holder[0].v33_measure;r['capture_controller']=getattr(holder[0],'v33_controller',None);return r

def dev_worker(task):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].tolist()
    fn=v14.prefix if arm=='baseline' else (lambda x:v30.prefix(x,True)) if arm=='v30_reacquire' else (lambda x:prefix(x,arm=='anticipatory_capture'))
    st,tr,cmd=observed_prefix(e,fn,True);return {'seed':seed,'domain':domain,'arm':arm,'setup':setup,'initial_xy':origin,'status':st,'native_substeps':e.substeps,'numeric_valid':not e.numeric_invalid,'peak_total_normal_N':e.sample_peak_total_force,'peak_obstacle_force_N':e.peak_force,'peak_body_edge_m':e.max_edge,'first_measure':e.v33_measure,'capture_controller':getattr(e,'v33_controller',None)}

def metrics(rows):
    q=v30.stats(rows);a=q['all'];a['capture_started']=sum(bool((x.get('capture_controller') or {}).get('capture_started')) for x in rows);a['capture_controls']=sum((x.get('capture_controller') or {}).get('capture_controls',0) for x in rows);a['first_failure_phase']={str(k):sum(x['first_status']!='SUCCESS' and x['first_measure']['phase_at_stop']==k for x in rows) for k in (0,1,2)};a['first_fail_target_x_reached']=sum(x['first_status']!='SUCCESS' and x['first_measure']['target_x_reached'] for x in rows);return q

def run(cache,ref,out,workers,split):
    out.mkdir(parents=True,exist_ok=True);by=DEV if split=='dev' else SEEDS[split];tasks=[(cache,ref,s,d,a) for d,ss in by.items() for s in ss for a in ARMS]
    with ProcessPoolExecutor(max_workers=workers) as pool:rr=list(pool.map(dev_worker if split=='dev' else worker,tasks))
    for arm in ARMS:
        z=[r for r in rr if r['arm']==arm];(out/f'{split}_{arm}.json.xz').write_bytes(lzma.compress(json.dumps(z,separators=(',',':')).encode(),preset=6));print(split,arm,({k:sum(x['status']==k for x in z) for k in sorted({x['status'] for x in z})} if split=='dev' else metrics(z)['all']),flush=True)

def summarize(out):
    report={'scope':__doc__,'parameters':C,'dev':DEV,'seeds':SEEDS,'arms':ARMS,'observation_fields':OBS_FIELDS,'split':{},'gate':{},'promoted':False}
    for split in SEEDS:
        rr={a:json.loads(lzma.decompress((out/f'{split}_{a}.json.xz').read_bytes())) for a in ARMS};base=rr['baseline'];assert all(v30.match_setup(base,rr[a]) for a in ARMS[1:]);common=[all(rr[a][i]['numeric_valid'] for a in ARMS) for i in range(len(base))]
        report['split'][split]={'all':{a:metrics(x) for a,x in rr.items()},'common':{a:metrics([r for i,r in enumerate(x) if common[i]]) for a,x in rr.items()},'common_n':sum(common),'native_courses':sum(len(x) for x in rr.values()),'native_substeps':sum(r['native_substeps'] for x in rr.values() for r in x),'numeric_invalid':[{k:r[k] for k in ('seed','arm','domain','status','peak_total_normal_N')} for x in rr.values() for r in x if not r['numeric_valid']]}
    for a in ARMS[2:]:report['gate'][a]=all(v30.gate(report['split'][s][q][a],report['split'][s][q][b]) for s in SEEDS for q in ('all','common') for b in ARMS[:2]);
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=tuple(SEEDS)+('all','dev'),default='all');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in (SEEDS if a.split=='all' else [a.split]):run(cache,ref,a.out,a.workers,s)
    if all((a.out/f'{s}_{r}.json.xz').exists() for s in SEEDS for r in ARMS):summarize(a.out)
