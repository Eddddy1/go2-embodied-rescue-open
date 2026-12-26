# SPDX-License-Identifier: Apache-2.0
"""Low-friction focused native course: asymmetric passage reserve + slip ablation.
Motivated by v33 measured low-friction outward y exits despite unused inner
clearance. Only real pose/envelope, contact slip and body velocity enter
candidate commands; domain label is never used by the controller. Frozen
rough gait and v32 scalar, original first/second budgets and physics guards.
"""
import argparse,json,lzma,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_corridor_route_v27 as v27
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_terminal_capture_v33 as v33
from training_public import terrain_success_selector_v32 as v32
from training_public.terrain_motion_model_v11 import yaw,rot
DOMAINS=v21.DOMAINS
DEV={d:list(range(36000+20*i,36000+20*i+(8 if d=='low_friction' else 2))) for i,d in enumerate(DOMAINS)}
SEEDS={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m))) for i,d in enumerate(DOMAINS)} for s,b,n,m in (('validation',36200,6,2),('test',36400,12,4))}
ARMS=('baseline','v32_lower','inward_reserve','inward_slip')
WEIGHT=ROOT/'models/terrain_success_selector_v32.npz'
C={'inward_bias_m':.085,'preentry_bias_m':.040,'inner_reserve_m':.035,'outer_reserve_m':.035,'slip_ema':.2,'slip_slow_threshold_mps':.10,'slip_slow_range_mps':.25,'min_vx_mps':.29}

def reserve_target(lo,hi,bias):
    half=.5*(hi[1]-lo[1]);low=v30.LANE[0]+half+C['outer_reserve_m'];high=v30.LANE[1]-half-C['inner_reserve_m']
    # Empty feasible target interval is not a certificate; re-center to the
    # measured lane midpoint rather than assume the robot fits.
    return float(np.clip(v30.CENTER+bias,low,high)) if low<=high else float(v30.CENTER)

def prefix_pilot(e,actor,slip_adaptive=False):
    d=e.data;origin=d.qpos[:2].copy();goal=np.array([origin[0]+.10,v30.CENTER]);rows=[];commands=[];stable=0;entry=False;passed=False;hold=False;hold_stable=0;slip=0.
    diag={'approach_controls':0,'traverse_controls':0,'entry_accepted':False,'reacquire_entries':0,'reacquire_releases':0,'reacquire_controls':0,'first_rear_clear':False,'learned_controls':0,'guard_controls':0,'ood_fallback':0,'tight_margin_floor':0,'outside_guard':0,'reserve_controls':0,'slowed_controls':0,'peak_loaded_slip_mps':0.,'mean_target_bias_m':None,'bias_total':0.,'min_inner_margin_m':None,'min_outer_margin_m':None}
    e.v36_controller=diag
    # Same original native approach; no change to starting poses or seed.
    for _ in range(22):
        c=v14.approach(e,goal,'analytic',None);st,z=v14.move(e,c,10);rows+=z;commands.extend([c.tolist()]*len(z));diag['approach_controls']+=len(z)
        if st!='RUNNING':return st,rows,commands
        if abs(d.qpos[1]-v30.CENTER)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:break
    else:return 'APPROACH_TIMEOUT',rows,commands
    for _ in range(v30.TRAVERSE):
        lo,hi,mid,margin=v30.state(e);psi=yaw(e);old_ok=bool(abs(d.qpos[1]-v30.CENTER)<.085 and abs(psi)<.20);robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-v30.CENTER)<.08)
        if not entry:
            if not hold and d.qpos[0]>=v30.ENTRY_X-.07 and not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
            if hold:
                if hi[0]>=v30.FACE_X-.02 and not robust_ok:return 'REALIGN_FRONT_GUARD',rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=v30.REACQUIRE_STABLE:hold=False;diag['reacquire_releases']+=1
            if not hold and d.qpos[0]>=v30.ENTRY_X:
                if not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
                else:entry=True;diag['entry_accepted']=True
        if d.qpos[0]>=v14.TARGET1:passed=True
        load,slips,nonfoot,max_slip=e.contact_probe.sample();raw=float(np.max(slips[load>5.])) if np.any(load>5.) else 0.;slip=(1-C['slip_ema'])*slip+C['slip_ema']*raw;diag['peak_loaded_slip_mps']=max(diag['peak_loaded_slip_mps'],raw)
        if passed:c=np.r_[0.,0.,np.clip(-2*psi,-.6,.6)]
        elif hold:c=v30.first_command(e,False,True)
        else:
            alpha,mode=v32.choose_alpha(e,actor);diag['learned_controls' if mode=='learned' else mode]+=1;diag['guard_controls']+=int(alpha>0)
            # Bias grows only as onset approaches, and is limited by measured
            # available space on the obstacle (inner) side. It is not a
            # relaxation of the original physical collision threshold.
            blend=float(np.clip((d.qpos[0]-.28)/.24,0.,1.));bias=(C['inward_bias_m'] if entry else C['preentry_bias_m'])*blend
            if slip_adaptive and entry:bias=min(.12,bias+.04*float(np.clip((slip-.08)/.22,0,1))+.03*float(np.clip(-d.qvel[1]/.2,0,1)))
            target=reserve_target(lo,hi,bias);diag['bias_total']+=target-v30.CENTER;diag['reserve_controls']+=1
            vy=v27.project_velocity(3.0*(target-mid[1])-.50*d.qvel[1],lo,hi,v30.LANE,horizon=.20,reserve=.025)
            # Blend frozen original lateral demand with asymmetric geometry;
            # avoid discontinuous zero-speed stalling on rubble.
            original=np.clip(2.3*(v30.CENTER-d.qpos[1]),-.14,.14);w=max(alpha,blend*.75);lateral=float(np.clip((1-w)*original+w*vy,-.28,.28));vx=.42-.06*alpha
            if slip_adaptive:
                gain=float(np.clip((slip-C['slip_slow_threshold_mps'])/C['slip_slow_range_mps'],0,1));new=max(C['min_vx_mps'],vx*(1-.28*gain));diag['slowed_controls']+=int(new<vx-1e-6);vx=new
            c=np.r_[rot(psi).T@np.array([vx,lateral]),np.clip(-(2+.6*w)*psi-.12*w*d.qvel[5],-.65,.65)]
        st,z=v14.move(e,c,1);rows+=z;commands.append(np.asarray(c).tolist());diag['traverse_controls']+=1;diag['reacquire_controls']+=int(hold)
        lo,hi,mid,margin=v30.state(e);diag['first_rear_clear']=bool(lo[0]>=v30.FACE_REAR+.02)
        if hi[0]>=v30.FACE_X and lo[0]<=v30.FACE_REAR:
            inn=float(v30.LANE[1]-hi[1]);ou=float(lo[1]-v30.LANE[0]);diag['min_inner_margin_m']=inn if diag['min_inner_margin_m'] is None else min(inn,diag['min_inner_margin_m']);diag['min_outer_margin_m']=ou if diag['min_outer_margin_m'] is None else min(ou,diag['min_outer_margin_m'])
        if diag['reserve_controls']:diag['mean_target_bias_m']=diag['bias_total']/diag['reserve_controls']
        if st!='RUNNING':return st,rows,commands
        if z:
            row=z[-1];stable=stable+1 if passed and diag['first_rear_clear'] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:return 'SUCCESS',rows,commands
    return 'GAP_TIMEOUT',rows,commands

def prefix(e,actor,slip_adaptive=False):
    """Revised development-only hazard-triggered asymmetric correction.
    Preserve v32 exactly in safe regions; avoid pilot's continuous inward
    bias and global slip slowdown (observed contacts and stalls on dev).
    """
    d=e.data;origin=d.qpos[:2].copy();goal=np.array([origin[0]+.10,v30.CENTER]);rows=[];commands=[];stable=0;entry=False;passed=False;hold=False;hold_stable=0;slip=0.
    diag={'approach_controls':0,'traverse_controls':0,'entry_accepted':False,'reacquire_entries':0,'reacquire_releases':0,'reacquire_controls':0,'first_rear_clear':False,'learned_controls':0,'guard_controls':0,'ood_fallback':0,'tight_margin_floor':0,'outside_guard':0,'reserve_controls':0,'slowed_controls':0,'peak_loaded_slip_mps':0.,'mean_target_bias_m':None,'bias_total':0.,'min_inner_margin_m':None,'min_outer_margin_m':None}
    e.v36_controller=diag
    for _ in range(22):
        c=v14.approach(e,goal,'analytic',None);st,z=v14.move(e,c,10);rows+=z;commands.extend([c.tolist()]*len(z));diag['approach_controls']+=len(z)
        if st!='RUNNING':return st,rows,commands
        if abs(d.qpos[1]-v30.CENTER)<.075 and abs(d.qpos[0]-goal[0])<.14 and abs(yaw(e))<.15 and np.linalg.norm(d.qvel[:2])<.16:break
    else:return 'APPROACH_TIMEOUT',rows,commands
    for _ in range(v30.TRAVERSE):
        lo,hi,mid,margin=v30.state(e);psi=yaw(e);old_ok=bool(abs(d.qpos[1]-v30.CENTER)<.085 and abs(psi)<.20);robust_ok=bool(old_ok and margin>.02 and abs(mid[1]-v30.CENTER)<.08)
        if not entry:
            if not hold and d.qpos[0]>=v30.ENTRY_X-.07 and not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
            if hold:
                if hi[0]>=v30.FACE_X-.02 and not robust_ok:return 'REALIGN_FRONT_GUARD',rows,commands
                hold_stable=hold_stable+1 if robust_ok and abs(d.qvel[1])<.12 else 0
                if hold_stable>=v30.REACQUIRE_STABLE:hold=False;diag['reacquire_releases']+=1
            if not hold and d.qpos[0]>=v30.ENTRY_X:
                if not robust_ok:hold=True;hold_stable=0;diag['reacquire_entries']+=1
                else:entry=True;diag['entry_accepted']=True
        if d.qpos[0]>=v14.TARGET1:passed=True
        load,slips,nonfoot,max_slip=e.contact_probe.sample();raw=float(np.max(slips[load>5.])) if np.any(load>5.) else 0.;slip=.8*slip+.2*raw;diag['peak_loaded_slip_mps']=max(diag['peak_loaded_slip_mps'],raw)
        if passed:c=np.r_[0.,0.,np.clip(-2*psi,-.6,.6)]
        elif hold:c=v30.first_command(e,False,True)
        else:
            alpha,mode=v32.choose_alpha(e,actor);diag['learned_controls' if mode=='learned' else mode]+=1
            base=np.array([.42,np.clip(2.3*(v30.CENTER-d.qpos[1]),-.14,.14)])
            if alpha>0:
                vy=v27.project_velocity(3.5*(v30.CENTER-mid[1])-.5*d.qvel[1],lo,hi,v30.LANE,horizon=.2);world=np.array([.42-.06*alpha,(1-alpha)*base[1]+alpha*vy]);turn=float(np.clip(-(2+.6*alpha)*psi-.12*alpha*d.qvel[5],-.65,.65));diag['guard_controls']+=1
            else:world=base;turn=float(np.clip(-2*psi,-.6,.6))
            outer_pred=lo[1]-v30.LANE[0]+.22*min(0.,d.qvel[1]);inner=v30.LANE[1]-hi[1]
            # Gate on outward predicted margin AND unused inner clearance.
            # No domain label, no action when healthy, no inward demand near
            # obstacle side. At most .05m target offset and .10m/s extra vy.
            beta=float(np.clip((.105-outer_pred)/.085,0,1)*np.clip((inner-.06)/.08,0,1)) if entry else 0.
            if beta>0:
                bias=.055*beta;target=reserve_target(lo,hi,bias);candidate=v27.project_velocity(3.3*(target-mid[1])-.60*d.qvel[1],lo,hi,v30.LANE,horizon=.20,reserve=.035)
                increase=float(np.clip(candidate-world[1],0.,.10*beta));world[1]+=increase;diag['reserve_controls']+=int(increase>1e-7);diag['bias_total']+=bias
                if slip_adaptive and slip>.18 and d.qvel[1]<-.04:
                    new=max(.32,world[0]*(1-.18*beta*float(np.clip((slip-.18)/.22,0,1))));diag['slowed_controls']+=int(new<world[0]-1e-6);world[0]=new
            c=np.r_[rot(psi).T@world,turn]
        st,z=v14.move(e,c,1);rows+=z;commands.append(np.asarray(c).tolist());diag['traverse_controls']+=1;diag['reacquire_controls']+=int(hold)
        lo,hi,mid,margin=v30.state(e);diag['first_rear_clear']=bool(lo[0]>=v30.FACE_REAR+.02)
        if hi[0]>=v30.FACE_X and lo[0]<=v30.FACE_REAR:
            inn=float(v30.LANE[1]-hi[1]);ou=float(lo[1]-v30.LANE[0]);diag['min_inner_margin_m']=inn if diag['min_inner_margin_m'] is None else min(inn,diag['min_inner_margin_m']);diag['min_outer_margin_m']=ou if diag['min_outer_margin_m'] is None else min(ou,diag['min_outer_margin_m'])
        if diag['reserve_controls']:diag['mean_target_bias_m']=diag['bias_total']/diag['reserve_controls']
        if st!='RUNNING':return st,rows,commands
        if z:
            row=z[-1];stable=stable+1 if passed and diag['first_rear_clear'] and row[1]>=v14.TARGET1-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
            if stable>=15:return 'SUCCESS',rows,commands
    return 'GAP_TIMEOUT',rows,commands

def choose_fn(arm,actor,old):
    if arm=='baseline':return old
    if arm=='v32_lower':return lambda e:v32.first_prefix(e,actor)
    if arm.startswith('pilot_'):return lambda e:prefix_pilot(e,actor,arm.endswith('slip'))
    return lambda e:prefix(e,actor,arm=='inward_slip')

def worker(task,detail=False):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);actor=v32.load_actor(WEIGHT);old=v14.prefix;holder=[]
    def p(e):holder.append(e);return v33.observed_prefix(e,choose_fn(arm,actor,old),detail)
    v14.prefix=p
    try:r=v21.worker((cache,ref,seed,domain,'baseline')) if arm=='baseline' else v27.candidate((cache,ref,seed,domain,'lower_guard'))
    finally:v14.prefix=old
    r['arm']=arm;r['first_measure']=holder[0].v33_measure;r['reserve_controller']=getattr(holder[0],'v36_controller',None);r['first_feedback']=getattr(holder[0],'first_v30_diag',None);return r

def dev_worker(task):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;actor=v32.load_actor(WEIGHT);origin=e.data.qpos[:2].tolist();st,_,_=v33.observed_prefix(e,choose_fn(arm,actor,v14.prefix),True)
    return {'seed':seed,'domain':domain,'arm':arm,'setup':setup,'initial_xy':origin,'status':st,'native_substeps':e.substeps,'numeric_valid':not e.numeric_invalid,'peak_total_normal_N':e.sample_peak_total_force,'peak_obstacle_force_N':e.peak_force,'peak_body_edge_m':e.max_edge,'first_measure':e.v33_measure,'reserve_controller':getattr(e,'v36_controller',None),'first_feedback':getattr(e,'first_v30_diag',None)}

def metrics(rows):
    # v30 metric expects absent first_feedback or dict, avoid nullable key.
    clean=[{**x,'first_feedback':x.get('first_feedback') or {}} for x in rows];q=v30.stats(clean);a=q['all'];a['first_failure_phase']={str(k):sum(x['first_status']!='SUCCESS' and x['first_measure']['phase_at_stop']==k for x in rows) for k in (0,1,2)};a['reserve_controls']=sum((x.get('reserve_controller') or {}).get('reserve_controls',0) for x in rows);a['slowed_controls']=sum((x.get('reserve_controller') or {}).get('slowed_controls',0) for x in rows);return q

def run(cache,ref,out,workers,split):
    out.mkdir(parents=True,exist_ok=True);by=DEV if split in ('dev','pilot') else SEEDS[split];arms=('baseline','v32_lower','pilot_inward_reserve','pilot_inward_slip') if split=='pilot' else ARMS;tasks=[(cache,ref,s,d,a) for d,ss in by.items() for s in ss for a in arms]
    with ProcessPoolExecutor(max_workers=workers) as pool:rr=list(pool.map(dev_worker if split in ('dev','pilot') else worker,tasks))
    for arm in arms:
        z=[r for r in rr if r['arm']==arm];raw=json.dumps(z,separators=(',',':')).encode();b=lzma.compress(raw,preset=6)
        if len(b)>880000:
            # Preserve exact per-arm source rows in two deterministic fragments.
            for i,group in enumerate((z[:len(z)//2],z[len(z)//2:])):(out/f'{split}_{arm}_part{i}.json.xz').write_bytes(lzma.compress(json.dumps(group,separators=(',',':')).encode(),preset=6))
        else:(out/f'{split}_{arm}.json.xz').write_bytes(b)
        if split in ('dev','pilot'):print(split,arm,{k:sum(r['status']==k for r in z) for k in sorted({r['status'] for r in z})},'low_friction',[(r['seed'],r['status']) for r in z if r['domain']=='low_friction'],flush=True)
        else:print(split,arm,metrics(z)['all'],'low_friction',metrics(z)['low_friction'],flush=True)

def read_rows(out,s,arm):
    p=out/f'{s}_{arm}.json.xz'
    if p.exists():return json.loads(lzma.decompress(p.read_bytes()))
    files=sorted(out.glob(f'{s}_{arm}_part*.json.xz'));assert files;return [r for f in files for r in json.loads(lzma.decompress(f.read_bytes()))]

def summarize(out):
    report={'scope':__doc__,'parameters':C,'dev':DEV,'seeds':SEEDS,'arms':ARMS,'actor_sha256':hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),'split':{},'gate':{},'promoted':False}
    for s in SEEDS:
        rr={a:read_rows(out,s,a) for a in ARMS};base=rr['baseline'];assert all(v30.match_setup(base,rr[a]) for a in ARMS[1:]);common=[all(rr[a][i]['numeric_valid'] for a in ARMS) for i in range(len(base))]
        report['split'][s]={'all':{a:metrics(x) for a,x in rr.items()},'common':{a:metrics([r for i,r in enumerate(x) if common[i]]) for a,x in rr.items()},'common_n':sum(common),'native_courses':sum(len(x) for x in rr.values()),'native_substeps':sum(r['native_substeps'] for x in rr.values() for r in x),'numeric_invalid':[{k:r[k] for k in ('seed','arm','domain','status','peak_total_normal_N')} for x in rr.values() for r in x if not r['numeric_valid']]}
    for a in ARMS[2:]:report['gate'][a]=all(v30.gate(report['split'][s][q][a],report['split'][s][q][b]) for s in SEEDS for q in ('all','common') for b in ARMS[:2]);
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=tuple(SEEDS)+('all','dev','pilot'),default='all');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in (SEEDS if a.split=='all' else [a.split]):run(cache,ref,a.out,a.workers,s)
    if all((a.out/f'{s}_{r}.json.xz').exists() or list(a.out.glob(f'{s}_{r}_part*.json.xz')) for s in SEEDS for r in ARMS):summarize(a.out)
