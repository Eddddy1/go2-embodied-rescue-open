# SPDX-License-Identifier: Apache-2.0
"""Native normal-origin second-gap diagnosis and bounded continuation.
Frozen v32 first prefix for matched learned-selector comparator/candidates;
original v21 baseline separately. No model training or physical reset.
"""
import argparse,json,lzma,hashlib
from pathlib import Path
from collections import deque,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public.rough_reference_v04 import fetch_reference
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_corridor_route_v27 as v27
from training_public import terrain_supported_continuation_v14 as v14
from training_public import terrain_terminal_capture_v33 as v33
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_success_selector_v32 as v32
from training_public.terrain_motion_model_v11 import yaw,rot,LO,HI
from training_public.terrain_envelope_v10 import digest
DOMAINS=v21.DOMAINS
DEV={d:list(range(37000+20*i,37000+20*i+(4 if d=='low_friction' else 2))) for i,d in enumerate(DOMAINS)}
SEEDS={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m))) for i,d in enumerate(DOMAINS)} for s,b,n,m in [('validation',37200,4,2),('test',37400,8,4)]}
ARMS=('baseline','v32_lower','terminal','adaptive','recovery')
WEIGHT=ROOT/'models/terrain_success_selector_v32.npz'
B1,B2=v21.BOXES;LOW=v27.LOW;REAR=B2[0]+B2[2]+.02
C=dict(terminal_target_x=v14.TARGET2+.035,terminal_trigger_x=v14.TARGET2-.10,terminal_vmax=.30,terminal_vmin=-.08,prediction_horizon=.16,margin_activation=.07,opposing_margin=.07,bias_max=.035,slip_ema=.20,slip_threshold=.20,slip_vx_min=.28,stall_window=20,stall_progress_m=.012,stall_loaded_feet=3,stall_margin=.04,stall_nonfoot_N=5.,stall_attempts=2,stall_duration=18,stall_cooldown=25,stall_forward=.49,recover_stall_window=24,recover_progress_m=.015,recover_nonfoot_N=12.,recover_reverse_vx=-.16,recover_reverse_controls=20,recover_reverse_distance_m=.065,recover_retry_vx=.48,recover_retry_controls=30,recover_max_attempts=2,recover_min_margin=.035,recover_inner_trigger=.035,recover_outward_cap=.10)
OBS_FIELDS=('time','x','y','z','upright','yaw','vx','vy','vz','lo_x','hi_x','lo_y','hi_y','foot_count','slip_mps','nonfoot_N','aggregate_normal_peak_N','cmd_vx','cmd_vy','cmd_yaw','phase')
def strip_xmax(e):
    i=int(e.terrain_ids[2]);R=e.data.geom_xmat[i].reshape(3,3)
    return float(e.data.geom_xpos[i,0]+np.abs(R[0])@e.model.geom_size[i])
def measured(e):
    d=e.data;lo,hi=e.envelope.bounds(d);f,sl,nf,mx=e.contact_probe.sample()
    load=f>5.;s=float(np.max(sl[load])) if np.any(load) else 0.
    # 0: body overlaps/has not fully cleared raised third strip; 1: cleared
    # strip but not rear of second tall box; 2: actual rear clearance.
    phase=0 if lo[0]<strip_xmax(e) else 1 if lo[0]<REAR else 2
    return [float(d.time),*d.qpos[:3].tolist(),float(d.xmat[e.base,8]),float(yaw(e)),*d.qvel[:3].tolist(),float(lo[0]),float(hi[0]),float(lo[1]),float(hi[1]),int(np.sum(load)),s,float(nf),float(e.sample_peak_total_force),*np.asarray(e.cmd).tolist(),phase]
class SecondController:
    def __init__(self,e,profile='adaptive'):
        if profile not in ('terminal','adaptive','recovery'):raise ValueError(profile)
        self.e=e;self.profile=profile;self.history=deque(maxlen=(C['recover_stall_window'] if profile=='recovery' else C['stall_window'])+1);self.slip=0.;self.remaining=0;self.cooldown=0;self.recover_phase=None;self.recover_count=0;self.recover_start_x=0.
        self.diag=dict(profile=profile,controls=0,terminal_controls=0,terminal_before_rear=0,margin_controls=0,slowed_controls=0,stall_starts=0,stall_controls=0,stall_aborts=0,stall_completed=0,stall_events=[],recover_starts=0,recover_reverse_controls=0,recover_retry_controls=0,recover_aborts=0,recover_completed=0,recover_events=[])
    def command(self,passed):
        e=self.e;d=e.data;lo,hi=e.envelope.bounds(d);mid=.5*(lo+hi);psi=yaw(e);x=float(d.qpos[0]);rear=lo[0]>=REAR
        self.diag['controls']+=1
        # Keep the unchanged lower-corridor command before terminal mode.
        base=v27.guarded_command(e,-1,False);world=rot(psi)@base[:2];turn=base[2]
        f,sl,nf,mx=e.contact_probe.sample();loaded=f>5.;raw=float(np.max(sl[loaded])) if np.any(loaded) else 0.
        self.slip=(1-C['slip_ema'])*self.slip+C['slip_ema']*raw
        self.history.append(x);self.cooldown=max(0,self.cooldown-1)
        if rear and x>=C['terminal_trigger_x']:
            self.diag['terminal_controls']+=1
            vx=float(np.clip(2.0*(C['terminal_target_x']-x)-.4*d.qvel[0],C['terminal_vmin'],C['terminal_vmax']))
            if lo[0]<REAR+.06:vx=max(0.,vx)
            vy=v27.project_velocity(3.1*(np.mean(LOW)-mid[1])-.65*d.qvel[1],lo,hi,LOW,horizon=.18,reserve=.025)
            return v27.local_cmd(e,[vx,vy])
        if passed and not rear:
            self.diag['terminal_before_rear']+=1;world[0]=min(.18,max(.12,world[0]))
        if self.profile=='adaptive' and not passed:
            outer=float(lo[1]-LOW[0]);inner=float(LOW[1]-hi[1]);outer_p=outer+C['prediction_horizon']*min(0.,d.qvel[1]);inner_p=inner-C['prediction_horizon']*max(0.,d.qvel[1])
            bo=float(np.clip((C['margin_activation']-outer_p)/.06,0.,1.)*np.clip((inner-C['opposing_margin'])/.08,0.,1.))
            bi=float(np.clip((C['margin_activation']-inner_p)/.06,0.,1.)*np.clip((outer-C['opposing_margin'])/.08,0.,1.))
            if max(bo,bi)>0:
                # Bias away from predicted squeezed side only when opposing
                # physical envelope has room. Retain positive forward demand.
                tar=np.mean(LOW)+C['bias_max']*(bo-bi)
                vy=v27.project_velocity(3.6*(tar-mid[1])-.75*d.qvel[1],lo,hi,LOW,horizon=.18,reserve=.03)
                w=max(bo,bi);world[1]=(1-w)*world[1]+w*vy;self.diag['margin_controls']+=1
                if self.slip>C['slip_threshold'] and (bo*max(0.,-d.qvel[1])+bi*max(0.,d.qvel[1]))>.015:
                    gain=float(np.clip((self.slip-C['slip_threshold'])/.25,0,1))
                    new=max(C['slip_vx_min'],world[0]*(1-.18*w*gain));self.diag['slowed_controls']+=int(new<world[0]-1e-7);world[0]=new
            margin=min(outer,inner);near_strip=lo[0]<strip_xmax(e) and x>=v14.TARGET1-.08
            admissible=near_strip and margin>=C['stall_margin'] and d.xmat[e.base,8]>.92 and sum(loaded)>=C['stall_loaded_feet'] and nf<C['stall_nonfoot_N'] and abs(psi)<.18
            stalled=len(self.history)==self.history.maxlen and x-self.history[0]<C['stall_progress_m'] and abs(d.qvel[0])<.08
            if self.remaining and (not near_strip or margin<.025 or d.xmat[e.base,8]<.88 or nf>10.):
                self.diag['stall_aborts']+=1;self.remaining=0;self.cooldown=C['stall_cooldown']
            if not self.remaining and not self.cooldown and self.diag['stall_starts']<C['stall_attempts'] and admissible and stalled:
                self.diag['stall_starts']+=1;self.remaining=C['stall_duration'];self.diag['stall_events'].append(dict(x=x,time=float(d.time),margin=margin,loaded=int(sum(loaded)),slip=raw))
            if self.remaining:
                # Bounded positive command pulse, not a stop/restart or
                # unloaded-foot standing command. It can fail in physics.
                world[0]=max(world[0],C['stall_forward']);self.remaining-=1;self.diag['stall_controls']+=1
                if not self.remaining:self.diag['stall_completed']+=1;self.cooldown=C['stall_cooldown']
        if self.profile=='recovery' and not passed:
            outer=float(lo[1]-LOW[0]);inner=float(LOW[1]-hi[1]);inner_pred=inner-C['prediction_horizon']*max(0.,d.qvel[1])
            # Dev contact cases drifted inward before tall-box contact. Use
            # additional outward velocity only from measured inner hazard
            # and available outer reserve; leave other commands unchanged.
            if inner_pred<C['recover_inner_trigger'] and outer>.08 and d.qpos[0]>.0:
                gain=float(np.clip((C['recover_inner_trigger']-inner_pred)/.055,0.,1.)*np.clip((outer-.08)/.06,0.,1.))
                desired=v27.project_velocity(3.8*(np.mean(LOW)-.025-mid[1])-.9*d.qvel[1],lo,hi,LOW,horizon=.18,reserve=.035)
                change=float(np.clip(desired-world[1],-C['recover_outward_cap']*gain,0.))
                world[1]+=change;self.diag['margin_controls']+=int(change<-1e-7)
            near=lo[0]<strip_xmax(e) and x>=v14.TARGET1-.08
            room=min(outer,inner)>=C['recover_min_margin'] and lo[0]>=B1[0]+B1[2]+.05 and d.xmat[e.base,8]>.88 and abs(psi)<.22
            stalled=len(self.history)==self.history.maxlen and x-self.history[0]<C['recover_progress_m'] and abs(d.qvel[0])<.08
            if self.recover_phase and (not room or d.xmat[e.base,8]<.88):
                self.diag['recover_aborts']+=1;self.recover_phase=None;self.cooldown=30
            if self.recover_phase=='retry' and not near:
                self.diag['recover_completed']+=1;self.recover_phase=None;self.cooldown=30
            if not self.recover_phase and not self.cooldown and self.diag['recover_starts']<C['recover_max_attempts'] and near and room and stalled and nf>=C['recover_nonfoot_N'] and sum(loaded)>=2:
                self.recover_phase='reverse';self.recover_count=0;self.recover_start_x=x
                self.diag['recover_starts']+=1;self.diag['recover_events'].append(dict(x=x,time=float(d.time),margin=min(outer,inner),loaded=int(sum(loaded)),nonfoot=float(nf)))
            if self.recover_phase=='reverse':
                if self.recover_count>=C['recover_reverse_controls'] or self.recover_start_x-x>=C['recover_reverse_distance_m']:
                    self.recover_phase='retry';self.recover_count=0
                else:
                    world[0]=C['recover_reverse_vx'];self.recover_count+=1;self.diag['recover_reverse_controls']+=1
            if self.recover_phase=='retry':
                if self.recover_count>=C['recover_retry_controls']:
                    self.recover_phase=None;self.cooldown=30;self.diag['recover_completed']+=1
                else:
                    world[0]=C['recover_retry_vx'];self.recover_count+=1;self.diag['recover_retry_controls']+=1
        return np.clip(np.r_[rot(psi).T@world,turn],LO,HI)
    def ready(self,row,passed):
        lo,_=self.e.envelope.bounds(self.e.data)
        return bool(passed and lo[0]>=REAR and row[1]>=v14.TARGET2-.03 and row[5]<.12 and abs(row[4])<.2 and row[3]>.92)
    def diagnostics(self):return dict(self.diag)
def second_candidate(task,first_fn,profile,callback=None):
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);e,setup=v27.make_course(cache,ref,seed,domain);e.substeps=0;e.max_edge=0.;e.peak_force=0.;origin=e.data.qpos[:2].copy()
    first,ptrace,_=first_fn(e);handoff=v14.support(e);first_steps=e.substeps;status='FIRST_'+first;rows=[];goals=[];second_ok=False;passed=False;stable=0;goal_stable=0;strip_clear=False;min_passage_margin=None;second_steps=0;goal_steps=0;controller=SecondController(e,profile)
    if first=='SUCCESS':
        e.course_arm='baseline';e.active=True;e.init_course_controller();status='SECOND_TIMEOUT'
        for _ in range(v27.MAX_SECOND):
            if e.data.qpos[0]>=v14.TARGET2:passed=True
            e.course_phase='SECOND';st,row=v21.native(e,controller.command(passed),0);rows.append(row)
            if callback:callback(e,'SECOND',st)
            lo,hi=e.envelope.bounds(e.data);strip_clear|=bool(lo[0]>=strip_xmax(e))
            if hi[0]>=B2[0]-B2[2] and lo[0]<=B2[0]+B2[2]:
                margin=v27.bounds_margin(lo,hi,LOW);min_passage_margin=margin if min_passage_margin is None else min(min_passage_margin,margin)
            if st!='RUNNING':status='SECOND_'+st;break
            stable=stable+1 if controller.ready(row,passed) else 0
            if stable>=15:second_ok=True;status='SECOND_SUCCESS';break
        second_steps=e.substeps-first_steps
        if second_ok:
            status='GOAL_TIMEOUT'
            for _ in range(v27.MAX_GOAL):
                lo,_=e.envelope.bounds(e.data);rear=bool(lo[0]>=REAR)
                e.course_phase='GOAL';st,row=v21.native(e,v27.goal_command(e,-1,rear),0);goals.append(row)
                if callback:callback(e,'GOAL',st)
                if st!='RUNNING':status='GOAL_'+st;break
                dist=float(np.linalg.norm(e.data.qpos[:2]-v21.GOAL));goal_stable=goal_stable+1 if rear and dist<v21.GOAL_RADIUS and row[5]<.12 and abs(row[4])<.2 and row[3]>.92 else 0
                if goal_stable>=15:status='SUCCESS';break
            goal_steps=e.substeps-first_steps-second_steps
    return dict(seed=seed,domain=domain,terrain='fixed' if seed%2==0 else 'irregular',arm=arm,setup=setup,initial_xy=origin.tolist(),first_status=first,first_trace_sha256=digest(np.asarray(ptrace)),first_substeps=first_steps,handoff=handoff,second_success=second_ok,status=status,success=status=='SUCCESS',final_xy=e.data.qpos[:2].tolist(),goal_distance=float(np.linalg.norm(e.data.qpos[:2]-v21.GOAL)),native_substeps=e.substeps,cross_substeps=0,second_substeps=second_steps,goal_return_substeps=goal_steps,cross_eligible=False,cross_success=None,cross_controls=0,second_controls=len(rows),goal_stable_controls=goal_stable,min_cross_x_margin_m=None,min_passage_margin_m=min_passage_margin,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,numeric_valid=not e.numeric_invalid,peak_total_normal_N=e.sample_peak_total_force,min_contact_distance_m=e.sample_min_dist,physics_force_samples=e.sample_n,strip_rear_clear=strip_clear,adjusted_controls=len(rows)+len(goals),new_controls=0,new_started=0,new_done=0,cross_trace=[],second_trace=rows,goal_trace=goals,cross_trace_sha256=digest(np.asarray([])),second_trace_sha256=digest(np.asarray(rows)),goal_trace_sha256=digest(np.asarray(goals)),second_controller=controller.diagnostics())
def worker(task,first_arm='v32_lower',detail=False):
    """Reusable candidate API; other first_arm values are diagnostic only.
    first_arm baseline, v32_lower, inward_reserve/inward_slip, or callable.
    """
    cache,ref,seed,domain,arm=task;torch.set_num_threads(1);actor=v32.load_actor(WEIGHT);old=v14.prefix;old_native=v21.native;holder=[];measure=[]
    def p(e):
        holder.append(e)
        if arm=='baseline' or first_arm=='baseline':fn=old
        elif callable(first_arm):fn=first_arm
        elif first_arm=='v32_lower':fn=lambda q:v32.first_prefix(q,actor)
        else:
            from training_public.terrain_low_friction_reserve_v36 import choose_fn
            fn=choose_fn(first_arm,actor,old)
        return v33.observed_prefix(e,fn,False)
    def n(e,c,k):
        st,row=old_native(e,c,k)
        if e.course_phase in ('SECOND','GOAL'):measure.append((e.course_phase,st,measured(e)))
        return st,row
    v14.prefix=p;v21.native=n
    try:
        if arm=='baseline':r=v21.worker((cache,ref,seed,domain,'baseline'))
        elif arm=='v32_lower':r=v27.candidate((cache,ref,seed,domain,'lower_guard'))
        else:r=second_candidate(task,p,arm)
    finally:v14.prefix=old;v21.native=old_native
    r['arm']=arm;r['first_arm']='baseline' if arm=='baseline' else (first_arm if isinstance(first_arm,str) else 'custom');r['first_measure']=holder[0].v33_measure;r['first_feedback']=getattr(holder[0],'first_v30_diag',None) or {};r['second_controller']=r.get('second_controller')
    a=[q for ph,st,q in measure if ph=='SECOND'];last=a[-1] if a else None
    r['second_measure']=dict(sample_count=len(a),phase_controls={str(i):sum(q[-1]==i for q in a) for i in range(3)},phase_at_stop=int(last[-1]) if last else None,last=dict(zip(OBS_FIELDS,last)) if last else None,peak_loaded_slip_mps=max((q[14] for q in a),default=None),peak_nonfoot_N=max((q[15] for q in a),default=None),min_outer_margin_m=min((q[11]+.8 for q in a),default=None),min_inner_margin_m=min((LOW[1]-q[12] for q in a),default=None),rear_clear=bool(last and last[9]>=REAR))
    if detail:r['second_measure']['trace']=a
    return r
def metrics(rows):
    m=v30.stats(rows);a=m['all'];a['second_fail_phases']={str(i):sum(x['first_status']=='SUCCESS' and not x['second_success'] and x['second_measure']['phase_at_stop']==i for x in rows) for i in range(3)}
    a['controls']={k:sum((x.get('second_controller') or {}).get(k,0) for x in rows) for k in ('terminal_controls','terminal_before_rear','margin_controls','slowed_controls','stall_starts','stall_controls','stall_aborts','stall_completed','recover_starts','recover_reverse_controls','recover_retry_controls','recover_aborts','recover_completed')}
    return m
def second_gate(a,b):
    # Separate scoped diagnostic: first non-regression, second AND goal
    # improvement; all existing domain/family risk gates unchanged.
    return a['all']['first_pass']>=b['all']['first_pass'] and a['all']['second_pass']>b['all']['second_pass'] and a['all']['goal_success']>b['all']['goal_success'] and all(a[k]['first_pass']>=b[k]['first_pass'] and a[k]['second_pass']>=b[k]['second_pass'] and a[k]['goal_success']>=b[k]['goal_success'] and a[k]['numeric_valid']>=b[k]['numeric_valid'] and all(a[k][m]<=b[k][m] for m in ('contacts','exits','falls','first_contacts','first_exits','first_falls','first_realign_guard','cross_margin_exits')) for k in (*DOMAINS,'fixed','irregular'))
def run(cache,ref,out,workers,split,arms=ARMS):
    out.mkdir(parents=True,exist_ok=True);by=DEV if split=='dev' else SEEDS[split];tasks=[(cache,ref,s,d,a) for d,ss in by.items() for s in ss for a in arms]
    from functools import partial
    with ProcessPoolExecutor(max_workers=workers) as p:rr=list(p.map(partial(worker,detail=split=='dev'),tasks))
    for arm in arms:
        z=[x for x in rr if x['arm']==arm];b=lzma.compress(json.dumps(z,separators=(',',':')).encode(),preset=6)
        if len(b)<870000:(out/f'{split}_{arm}.json.xz').write_bytes(b)
        else:
            for i in range(0,len(z),4):
                b=lzma.compress(json.dumps(z[i:i+4],separators=(',',':')).encode(),preset=6);assert len(b)<880000;(out/f'{split}_{arm}_part{i//4}.json.xz').write_bytes(b)
        print(split,arm,metrics(z)['all'],'low friction',metrics(z)['low_friction'],flush=True)
def read_rows(out,split,arm):
    p=out/f'{split}_{arm}.json.xz'
    if p.exists():return json.loads(lzma.decompress(p.read_bytes()))
    parts=sorted(out.glob(f'{split}_{arm}_part*.json.xz'));assert parts
    return [r for p in parts for r in json.loads(lzma.decompress(p.read_bytes()))]
def summarize(out):
    r=dict(scope=__doc__,parameters=C,dev=DEV,seeds=SEEDS,arms=ARMS,actor_sha256=hashlib.sha256(WEIGHT.read_bytes()).hexdigest(),split={},gate={},scoped_second_gate={},promoted=False,observation_fields=OBS_FIELDS)
    for s in ('dev',*SEEDS):
        rr={a:read_rows(out,s,a) for a in ARMS};assert all(v30.match_setup(rr['baseline'],rr[a]) for a in ARMS[1:])
        # exact first-prefix parity across v32 comparator and new second arms
        for a in ARMS[2:]:
            assert all(all(x[k]==y[k] for k in ('first_status','first_substeps','first_trace_sha256','handoff','first_measure','first_feedback')) for x,y in zip(rr['v32_lower'],rr[a]))
        common=[all(rr[a][i]['numeric_valid'] for a in ARMS) for i in range(len(rr['baseline']))]
        r['split'][s]=dict(all={a:metrics(z) for a,z in rr.items()},common={a:metrics([x for x,ok in zip(z,common) if ok]) for a,z in rr.items()},common_n=sum(common),native_courses=sum(len(z) for z in rr.values()),native_substeps=sum(x['native_substeps'] for z in rr.values() for x in z),numeric_invalid=[{k:x[k] for k in ('seed','arm','domain','status','peak_total_normal_N')} for z in rr.values() for x in z if not x['numeric_valid']])
    for a in ARMS[2:]:
        r['gate'][a]=all(v30.gate(r['split'][s][q][a],r['split'][s][q][b]) for s in SEEDS for q in ('all','common') for b in ARMS[:2])
        r['scoped_second_gate'][a]=all(second_gate(r['split'][s][q][a],r['split'][s][q][b]) for s in SEEDS for q in ('all','common') for b in ARMS[:2])
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=('all','dev',*SEEDS),default='all');p.add_argument('--dev-recovery-only',action='store_true');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    if a.dev_recovery_only:
        assert a.split=='dev';run(cache,ref,a.out,a.workers,'dev',('recovery',))
    else:
        for s in (('dev',*SEEDS) if a.split=='all' else (a.split,)):run(cache,ref,a.out,a.workers,s)
    if all((a.out/f'{s}_{r}.json.xz').exists() or list(a.out.glob(f'{s}_{r}_part*.json.xz')) for s in ('dev',*SEEDS) for r in ARMS):summarize(a.out)
