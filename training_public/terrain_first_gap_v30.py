# SPDX-License-Identifier: Apache-2.0
"""First-gap live envelope feedback and safe entry-reacquisition ablation.
Same original v27 complete goal and native motor/physical checks. No pose
reset, geometry modification, world-model inference or learned actor use.
Only the first normal-start approach/first lane controller is replaced;
second and goal phases are frozen v27 lower-envelope feedback. All first
phase budgets are held fixed (220 approach + 380 traversal controls).
"""
import argparse,json,lzma,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_corridor_route_v27 as v27
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
from training_public.terrain_envelope_v10 import digest

DOMAINS=v21.DOMAINS
SEEDS={s:{d:list(range(b+20*i,b+20*i+n)) for i,d in enumerate(DOMAINS)} for s,b,n in (("validation",30000,2),("test",30200,4))}
ARMS=('baseline','v27_lower','first_feedback','first_reacquire','upper_both')
DEV={d:list(range(29800+20*i,29802+20*i)) for i,d in enumerate(DOMAINS)}
B1=v21.BOXES[0];LANE=(-.8,B1[1]-B1[3]);CENTER=float(np.mean(LANE));ENTRY_X=B1[0]-B1[2]-.57;FACE_X=B1[0]-B1[2];FACE_REAR=B1[0]+B1[2]
APPROACH=220;TRAVERSE=380;REACQUIRE_STABLE=5
UPPER_FIRST=(B1[1]+B1[3],.8)

def local(e,world):return v27.local_cmd(e,world)
def state(e):
    lo,hi=e.envelope.bounds(e.data);mid=.5*(lo+hi);margin=v27.bounds_margin(lo,hi,LANE)
    return lo,hi,mid,margin

def approach_command(e,xref):
    lo,hi,mid,margin=state(e);v=e.data.qvel
    vx=np.clip(1.8*(xref-mid[0])-.35*v[0],-.14,.14)
    vy=v27.project_velocity(np.clip(2.2*(CENTER-mid[1])-.50*v[1],-.28,.28),lo,hi,(-.8,.8),horizon=.25)
    return local(e,[vx,vy])

def aligned(e):
    lo,hi,mid,margin=state(e);d=e.data
    return abs(mid[1]-CENTER)<.055 and margin>.025 and abs(d.qpos[1]-CENTER)<.085 and abs(yaw(e))<.16 and np.linalg.norm(d.qvel[:2])<.16 and d.xmat[e.base,8]>.90

def first_command(e,passed,hold=False):
    if passed:return local(e,[0.,0.])
    lo,hi,mid,margin=state(e);d=e.data;err=CENTER-mid[1]
    vy=v27.project_velocity(3.6*err-.65*d.qvel[1],lo,hi,LANE,horizon=.18)
    vx=float(np.clip(.42-1.7*max(0.,abs(err)-.025)-.30*abs(yaw(e))-.6*max(0.,.04-margin),.27,.42))
    if hi[1]-lo[1]>LANE[1]-LANE[0]-.01:vx=.18
    if hold:
        # Keep full front collision envelope before the first tall box while
        # recovering actual lateral alignment. Longitudinal demand derives
        # from measured current root and body envelope, never a pose reset.
        safe_x=min(ENTRY_X-.025,float(d.qpos[0]+FACE_X-.08-hi[0]))
        vx=float(np.clip(1.8*(safe_x-d.qpos[0])-.45*d.qvel[0],-.12,.10))
    return local(e,[vx,vy])

def prefix_pilot(e,reacquire):
    d=e.data;origin=d.qpos[:2].copy();xref=float(np.clip(origin[0]+.10,.03,.20));rows=[];commands=[];status='APPROACH_TIMEOUT';stable=0;entry=False;passed=False;hold=False;hold_stable=0
    diag={'approach_controls':0,'traverse_controls':0,'reacquire_entries':0,'reacquire_controls':0,'reacquire_releases':0,'entry_accepted':False,'entry_margin_m':None,'min_actual_lane_margin_m':None,'first_rear_clear':False,'approach_aligned':False,'guard_stop':False}
    e.first_v30_diag=diag
    def live(c):
        st,row=v21.native(e,c,0);rows.append(row);commands.append(np.asarray(c).tolist());return st,row
    for _ in range(APPROACH):
        st,row=live(approach_command(e,xref));diag['approach_controls']+=1
        if st!='RUNNING':return st,rows,commands
        lo,hi,mid,margin=state(e)
        stable=stable+1 if aligned(e) and abs(mid[0]-xref)<.14 else 0
        if stable>=REACQUIRE_STABLE:diag['approach_aligned']=True;break
    else:return status,rows,commands
    stable=0
    for _ in range(TRAVERSE):
        lo,hi,mid,margin=state(e)
        if not entry:
            # Keep the old root/yaw entry contract. The reacquire arm may
            # actively retry it before the obstacle, never simply waive it.
            old_ok=bool(abs(d.qpos[1]-CENTER)<.085 and abs(yaw(e))<.20)
            robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-CENTER)<.065)
            if reacquire and not hold and d.qpos[0]>=ENTRY_X-.07 and not robust_ok:
                hold=True;hold_stable=0;diag['reacquire_entries']+=1
            if hold:
                if hi[0]>=FACE_X-.02 and not robust_ok:
                    diag['guard_stop']=True;return 'REALIGN_FRONT_GUARD',rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=REACQUIRE_STABLE:hold=False;diag['reacquire_releases']+=1
            if not hold and d.qpos[0]>=ENTRY_X:
                if not old_ok or (reacquire and not robust_ok):
                    if reacquire:
                        hold=True;hold_stable=0;diag['reacquire_entries']+=1
                    else:return 'ENTRY_MISS',rows,commands
                else:
                    entry=True;diag['entry_accepted']=True;diag['entry_margin_m']=margin
        if d.qpos[0]>=v14.TARGET1:passed=True
        c=first_command(e,passed,hold);st,row=live(c);diag['traverse_controls']+=1;diag['reacquire_controls']+=int(hold)
        lo,hi,mid,margin=state(e)
        if hi[0]>=FACE_X and lo[0]<=FACE_REAR:diag['min_actual_lane_margin_m']=margin if diag['min_actual_lane_margin_m'] is None else min(diag['min_actual_lane_margin_m'],margin)
        diag['first_rear_clear']=bool(lo[0]>=FACE_REAR+.02)
        if st!='RUNNING':return st,rows,commands
        stable=stable+1 if passed and diag['first_rear_clear'] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
        if stable>=15:return 'SUCCESS',rows,commands
    return 'GAP_TIMEOUT',rows,commands

def prefix(e,reacquire):
    """Dev-motivated selective correction: preserve the successful original
    approach and normal demand; intervene only near the measured lane edge.
    The pilot's always-on envelope projection was less effective on train.
    """
    d=e.data;origin=d.qpos[:2].copy();goal=np.array([origin[0]+.10,CENTER]);rows=[];commands=[];stable=0;entry=False;passed=False;hold=False;hold_stable=0
    diag={'approach_controls':0,'traverse_controls':0,'reacquire_entries':0,'reacquire_controls':0,'reacquire_releases':0,'entry_accepted':False,'entry_margin_m':None,'min_actual_lane_margin_m':None,'first_rear_clear':False,'approach_aligned':False,'guard_stop':False,'guard_controls':0}
    e.first_v30_diag=diag
    for _ in range(22):
        c=v14.approach(e,goal,'analytic',None);st,z=v14.move(e,c,10);rows+=z;commands.extend([c.tolist()]*len(z));diag['approach_controls']+=len(z)
        if st!='RUNNING':return st,rows,commands
        if abs(d.qpos[1]-CENTER)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:diag['approach_aligned']=True;break
    else:return 'APPROACH_TIMEOUT',rows,commands
    for _ in range(TRAVERSE):
        lo,hi,mid,margin=state(e);psi=yaw(e);old_ok=bool(abs(d.qpos[1]-CENTER)<.085 and abs(psi)<.20);robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-CENTER)<.08)
        if not entry:
            if reacquire and not hold and d.qpos[0]>=ENTRY_X-.07 and not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
            if hold:
                if hi[0]>=FACE_X-.02 and not robust_ok:diag['guard_stop']=True;return 'REALIGN_FRONT_GUARD',rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=REACQUIRE_STABLE:hold=False;diag['reacquire_releases']+=1
            if not hold and d.qpos[0]>=ENTRY_X:
                if not old_ok or (reacquire and not robust_ok):
                    if reacquire:hold=True;hold_stable=0;diag['reacquire_entries']+=1
                    else:return 'ENTRY_MISS',rows,commands
                else:entry=True;diag['entry_accepted']=True;diag['entry_margin_m']=margin
        if d.qpos[0]>=v14.TARGET1:passed=True
        base=np.array([.42,np.clip(2.3*(CENTER-d.qpos[1]),-.14,.14)])
        alpha=float(np.clip((.085-margin)/.065,0.,1.))
        if passed:world=np.zeros(2);c=np.r_[rot(psi).T@world,np.clip(-2*psi,-.6,.6)]
        elif hold:c=first_command(e,False,True)
        elif alpha>0:
            vy=v27.project_velocity(3.5*(CENTER-mid[1])-.5*d.qvel[1],lo,hi,LANE,horizon=.2)
            world=np.array([.42-.06*alpha,(1-alpha)*base[1]+alpha*vy]);c=np.r_[rot(psi).T@world,np.clip(-(2+.6*alpha)*psi-.12*alpha*d.qvel[5],-.65,.65)];diag['guard_controls']+=1
        else:c=np.r_[rot(psi).T@base,np.clip(-2*psi,-.6,.6)]
        st,z=v14.move(e,c,1);rows+=z;commands.append(np.asarray(c).tolist());diag['traverse_controls']+=1;diag['reacquire_controls']+=int(hold)
        lo,hi,mid,margin=state(e)
        if hi[0]>=FACE_X and lo[0]<=FACE_REAR:diag['min_actual_lane_margin_m']=margin if diag['min_actual_lane_margin_m'] is None else min(diag['min_actual_lane_margin_m'],margin)
        diag['first_rear_clear']=bool(lo[0]>=FACE_REAR+.02)
        if st!='RUNNING':return st,rows,commands
        if z:
            row=z[-1];stable=stable+1 if passed and diag['first_rear_clear'] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:return 'SUCCESS',rows,commands
    return 'GAP_TIMEOUT',rows,commands

def worker(task,callback=None):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1)
    if arm=='baseline':return v21.worker((cache,ref,seed,domain,'baseline'))
    if arm=='v27_lower':
        r=v27.candidate((cache,ref,seed,domain,'lower_guard'),callback);r['arm']=arm;return r
    # v27 uses a genuine native prefix, then unchanged lower/goal phases.
    # Replace only that function inside this process; the v27 source remains
    # immutable. Callback can render actual physical replay (not reset).
    old=v14.prefix;holder=[]
    def p(e):
        global LANE,CENTER
        holder.append(e)
        if arm!='upper_both':return prefix(e,arm=='first_reacquire')
        prior=(LANE,CENTER);LANE=UPPER_FIRST;CENTER=float(np.mean(LANE))
        try:return prefix(e,True)
        finally:LANE,CENTER=prior
    v14.prefix=p
    try:r=v27.candidate((cache,ref,seed,domain,'upper_crossover' if arm=='upper_both' else 'lower_guard'),callback)
    finally:v14.prefix=old
    r['arm']=arm;r['first_feedback']=holder[0].first_v30_diag
    return r

def dev_worker(task):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.
    orig=e.data.qpos[:2].copy();status,trace,cmd=v14.prefix(e) if arm=='baseline' else (prefix_pilot if arm.startswith('pilot_') else prefix)(e,arm.endswith('reacquire'))
    return {'seed':seed,'domain':domain,'arm':arm,'initial_xy':orig.tolist(),'setup':setup,'status':status,'native_substeps':e.substeps,'final_xy':e.data.qpos[:2].tolist(),'peak_edge_m':e.max_edge,'peak_obstacle_force_N':e.peak_force,'numeric_valid':not e.numeric_invalid,'max_total_normal_N':e.sample_peak_total_force,'diagnostic':getattr(e,'first_v30_diag',None),'trace':trace,'commands':cmd}

def dev_run(cache,ref,out,workers,pilot=False):
    out.mkdir(parents=True,exist_ok=True);arms=('baseline','pilot_feedback','pilot_reacquire') if pilot else ('baseline','first_feedback','first_reacquire');tasks=[(cache,ref,s,d,a) for d,ss in DEV.items() for s in ss for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as pool:rr=list(pool.map(dev_worker,tasks))
    (out/('development_pilot_first_only.json.xz' if pilot else 'development_first_only.json.xz')).write_bytes(lzma.compress(json.dumps(rr,separators=(',',':')).encode(),preset=6))
    for arm in arms:
        r=[x for x in rr if x['arm']==arm];print('DEV',arm,{k:sum(x['status']==k for x in r) for k in sorted({x['status'] for x in r})},flush=True)

def stats(rows):
    q=v21.stats(rows)
    for k in q:
        rr=rows if k=='all' else [r for r in rows if r['second_success']] if k=='conditional_second_pass' else [r for r in rows if r['terrain']==k or r['domain']==k]
        q[k]['first_contacts']=sum(r['first_status']=='CONTACT' for r in rr);q[k]['first_exits']=sum(r['first_status']=='BODY_CLEARANCE_EXIT' for r in rr);q[k]['first_falls']=sum(r['first_status']=='FALL' for r in rr);q[k]['first_entry_miss']=sum(r['first_status']=='ENTRY_MISS' for r in rr);q[k]['first_realign_guard']=sum(r['first_status']=='REALIGN_FRONT_GUARD' for r in rr)
        q[k]['cross_margin_exits']=sum(r['status']=='CROSS_X_MARGIN_EXIT' for r in rr);q[k]['first_timeouts']=sum('TIMEOUT' in r['first_status'] for r in rr);q[k]['reacquire_entries']=sum(r.get('first_feedback',{}).get('reacquire_entries',0) for r in rr);q[k]['reacquire_releases']=sum(r.get('first_feedback',{}).get('reacquire_releases',0) for r in rr)
    return q

def gate(a,b):
    # Both first passage AND full mission metrics. Extra guard is explicitly
    # counted; stricter safety than comparing only aggregate goal successes.
    return a['all']['first_pass']>b['all']['first_pass'] and a['all']['goal_success']>b['all']['goal_success'] and all(a[k]['first_pass']>=b[k]['first_pass'] and a[k]['goal_success']>=b[k]['goal_success'] and a[k]['numeric_valid']>=b[k]['numeric_valid'] and all(a[k][m]<=b[k][m] for m in ('contacts','exits','falls','first_contacts','first_exits','first_falls','first_realign_guard','cross_margin_exits')) for k in (*DOMAINS,'fixed','irregular'))

def match_setup(a,b):
    return len(a)==len(b) and all(x['seed']==y['seed'] and x['domain']==y['domain'] and x['setup']==y['setup'] and x['initial_xy']==y['initial_xy'] for x,y in zip(a,b))

def run(cache,ref,out,workers,split):
    out.mkdir(parents=True,exist_ok=True);tasks=[(cache,ref,s,d,a) for d,ss in SEEDS[split].items() for s in ss for a in ARMS]
    with ProcessPoolExecutor(max_workers=workers) as pool:results=list(pool.map(worker,tasks))
    for arm in ARMS:
        rows=[r for r in results if r['arm']==arm];(out/f'{split}_{arm}.json.xz').write_bytes(lzma.compress(json.dumps(rows,separators=(',',':')).encode(),preset=6));print(split,arm,stats(rows)['all'],flush=True)

def summarize(out):
    report={'scope':__doc__,'seeds':SEEDS,'arms':ARMS,'first_lane_m':LANE,'upper_first_lane_m':UPPER_FIRST,'entry_x_m':ENTRY_X,'split':{},'gate':{},'promoted':False}
    for s in SEEDS:
        rr={a:json.loads(lzma.decompress((out/f'{s}_{a}.json.xz').read_bytes())) for a in ARMS};base=rr['baseline'];assert all(match_setup(base,rr[a]) for a in ARMS[1:]);assert v21.matched(base,rr['v27_lower']);common=[all(rr[a][i]['numeric_valid'] for a in ARMS) for i in range(len(base))]
        report['split'][s]={'all':{a:stats(x) for a,x in rr.items()},'common':{a:stats([r for i,r in enumerate(x) if common[i]]) for a,x in rr.items()},'common_n':sum(common),'native_courses':sum(len(x) for x in rr.values()),'native_substeps':sum(r['native_substeps'] for x in rr.values() for r in x),'numeric_invalid':[{k:r[k] for k in ('seed','arm','domain','status','peak_total_normal_N')} for x in rr.values() for r in x if not r['numeric_valid']]}
    for a in ARMS[2:]:report['gate'][a]=all(gate(report['split'][s][q][a],report['split'][s][q][b]) for s in SEEDS for q in ('all','common') for b in ARMS[:2]);
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=tuple(SEEDS)+('all','dev','pilot'),default='all');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    if a.split in ('dev','pilot'):dev_run(cache,ref,a.out,a.workers,a.split=='pilot')
    else:
        for s in (SEEDS if a.split=='all' else [a.split]):run(cache,ref,a.out,a.workers,s)
    if all((a.out/f'{s}_{r}.json.xz').exists() for s in SEEDS for r in ARMS):summarize(a.out)
