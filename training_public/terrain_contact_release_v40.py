# SPDX-License-Identifier: Apache-2.0
"""Live measured second-strip support reacquisition and single-foot release.
Normal-origin v39 route, no state restoration between phases. Train-only
profile calibration, independent frozen validation/test; diagnostic only.
"""
import argparse,json,lzma,hashlib,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import numpy as np,mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public import terrain_second_handoff_v37 as v37
from training_public import terrain_goal_course_v21 as v21
from training_public import terrain_first_gap_v30 as v30
from training_public import terrain_cartesian_step_v19 as v19
from training_public.terrain_snag_release_v17 import strip_snag
from training_public.terrain_gap_probe_v12 import ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import yaw
from training_public.terrain_residual_world_v25 import STATE
DOMAINS=v21.DOMAINS
SEEDS={s:{d:list(range(b+20*i,b+20*i+(n if d=='low_friction' else m))) for i,d in enumerate(DOMAINS)} for s,b,n,m in [('train',40000,4,2),('validation',40200,4,2),('test',40400,8,4)]}
P=[dict(rise=.026,shift=.045,lift=.065,stride=.060,prepare=42,lift_n=22,reach_n=24,lower_n=27,dwell_n=35,kp=42.,kd=1.1),
   dict(rise=.046,shift=.060,lift=.090,stride=.080,prepare=52,lift_n=28,reach_n=30,lower_n=32,dwell_n=40,kp=48.,kd=1.3)]
C=dict(stall_window=24,stall_progress_m=.015,snag_N=8.,nonfoot_N=12.,min_margin=.04,min_other_support=3,prepare_support_dwell=6,unload_dwell=5,unload_N=3.,min_lift_m=.025,min_reach_m=.04,stable_dwell=10,abort_support_dwell=3,attempts=1,force_cap_N=10000.)
ARM_OLD='old_reverse'
class NumericStop(Exception):pass
def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def measurements(e):
    f,sl,nf,_=e.contact_probe.sample()
    return np.asarray(f),np.asarray(sl),float(nf)
def allowed(e):
    d=e.data;lo,hi=e.envelope.bounds(d)
    margin=min(lo[1]-v37.LOW[0],v37.LOW[1]-hi[1])
    return d.xmat[e.base,8]>.86 and d.qpos[2]>.20 and margin>=C['min_margin'] and lo[0]>=v37.B1[0]+v37.B1[2]+.05 and abs(yaw(e))<.24
def barycentric(point,tri):
    A=np.vstack((np.asarray(tri).T,np.ones(3)));b=np.r_[point,1.]
    try:return np.linalg.solve(A,b)
    except np.linalg.LinAlgError:return np.full(3,-1.)
class Release:
    """Absolute joint-target phase skill. Caller owns all MuJoCo stepping."""
    def __init__(self,e,profile):
        self.e=e;self.profile=int(profile);self.p=P[self.profile];self.active=False
        self.attempted=0;self.events=[];self.trace=[];self.commands=[];self.status='IDLE';self.phase='IDLE';self.trigger_reject=0;self.support_streak=0
        self.max_lift=0.;self.max_reach=0.;self.unloaded=False;self.reached=False;self.dwell=0;self.min_other_after_unload=3;self.low_support=0
        self.onset=None;self.unload_streak=0;self.phase_tick=0;self.total=0;self.max_nonfoot=0.
    @property
    def kp(self):return self.p['kp']
    @property
    def kd(self):return self.p['kd']
    def start(self,leg):
        e=self.e;d=e.data;f,sl,nf=measurements(e)
        if not allowed(e) or np.count_nonzero(np.delete(f,leg)>5.)<2:
            self.trigger_reject+=1;return False
        self.attempted+=1;self.leg=int(leg);self.status='ACTIVE';self.phase='PREPARE';self.active=True;self.phase_tick=0
        self.R=v19.heading(d,e.base);self.anchors=d.geom_xpos[e.foot_ids].copy();self.root=d.qpos[:3].copy();self.com=d.subtree_com[e.base,:2].copy()
        self.initial=self.anchors[self.leg].copy();self.destination=self.initial.copy();self.destination[:2]+=self.R[:2,0]*self.p['stride']
        radius=e.model.geom_size[e.foot_ids[self.leg],0]
        self.destination[2]=float(e.ground(self.destination[:2])+radius+.005)
        self.peak=min(self.initial[2]+.13,max(self.initial[2]+self.p['lift'],self.destination[2]+.045))
        centroid=np.delete(self.anchors[:,:2],self.leg,axis=0).mean(0)
        shift=centroid-self.com;norm=np.linalg.norm(shift);shift*=min(1.,self.p['shift']/max(norm,1e-8))
        self.body_goal=self.root.copy();self.body_goal[:2]+=shift;self.body_goal[2]+=self.p['rise']
        integ=np.empty(mujoco.mj_stateSize(e.model,STATE));mujoco.mj_getState(e.model,d,integ,STATE)
        self.onset=dict(integration=integ.tolist(),integration_sha256=sha(integ),reference_last=e.reference_last.tolist(),last=e.last.tolist(),cmd=e.cmd.tolist(),root=self.root.tolist(),q=d.qpos[e.qa].tolist(),selected_leg=self.leg,normal_load_N=f.tolist(),strip_snag_N=strip_snag(e).tolist(),nonfoot_N=nf,profile=self.profile,time=float(d.time),substeps=e.substeps)
        self.events.append(dict(event='start',phase=self.phase,time=float(d.time),loaded=int(np.sum(f>5.)),leg=self.leg))
        return True
    def next_phase(self,name):
        self.events.append(dict(event='phase',from_phase=self.phase,to_phase=name,time=float(self.e.data.time),control=self.total));self.phase=name;self.phase_tick=0
    def finish(self,why):
        if not self.active:return
        self.status=why;self.active=False;self.events.append(dict(event='finish',status=why,time=float(self.e.data.time),control=self.total))
    def target(self):
        e=self.e;d=e.data;m=e.model;p=self.p
        feet=self.anchors.copy();body=self.body_goal.copy();t=self.phase_tick+1;phase=self.phase
        if phase=='PREPARE':
            body=self.root+(self.body_goal-self.root)*v19.smooth(t/max(1,p['prepare']//2))
            # Place currently unloaded support feet gently toward measured
            # terrain, not a copied ideal stance; preserve xy anchors.
            for i in range(4):
                ground=float(e.ground(feet[i,:2])+m.geom_size[e.foot_ids[i],0]+.005)
                feet[i,2]+=np.clip(ground-feet[i,2],-.035,.025)*v19.smooth(t/max(1,p['prepare']//2))
        elif phase=='LIFT':feet[self.leg,2]=self.initial[2]+(self.peak-self.initial[2])*v19.smooth(t/p['lift_n'])
        elif phase=='REACH':
            feet[self.leg,:2]=self.initial[:2]+(self.destination[:2]-self.initial[:2])*v19.smooth(t/p['reach_n']);feet[self.leg,2]=self.peak
        elif phase=='LOWER':
            feet[self.leg]=self.destination;feet[self.leg,2]+=(self.peak-self.destination[2])*(1-v19.smooth(t/p['lower_n']))
        else:feet[self.leg]=self.destination
        R=d.xmat[e.base].reshape(3,3);out=d.qpos[e.qa].copy()
        for i,gid in enumerate(e.foot_ids):
            ix=slice(3*i,3*i+3)
            swing=(i==self.leg and phase in ('LIFT','REACH','LOWER'))
            goal=R.T@(feet[i]-d.qpos[:3]) if swing else self.R.T@(feet[i]-body)
            cur=R.T@(d.geom_xpos[gid]-d.qpos[:3]);err=np.clip(goal-cur,-.12,.12)
            J=np.zeros((3,m.nv));mujoco.mj_jacGeom(m,d,J,None,int(gid));J=R.T@J[:,e.va[ix]]
            delta=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(3),err)
            out[ix]+=np.clip(delta,-.23,.23)
            if not swing:out[ix]+=np.clip(J.T@(R.T@np.array([0.,0.,-40.]))/self.kp,-.12,.12)
        return np.clip(out,e.lo_lim,e.hi_lim)
    def observe(self):
        e=self.e;d=e.data;f,sl,nf=measurements(e);self.total+=1;self.phase_tick+=1;p=self.p
        foot=d.geom_xpos[e.foot_ids[self.leg]];lift=float(foot[2]-self.initial[2]);reach=float((foot[:2]-self.initial[:2])@self.R[:2,0])
        other=int(np.sum(np.delete(f,self.leg)>5.));bar=barycentric(d.subtree_com[e.base,:2],np.delete(d.geom_xpos[e.foot_ids,:2],self.leg,axis=0))
        self.max_lift=max(self.max_lift,lift);self.max_reach=max(self.max_reach,reach);self.max_nonfoot=max(self.max_nonfoot,nf)
        self.trace.append([self.total,self.phase,float(d.time),*d.qpos[:3].tolist(),*foot.tolist(),*f.tolist(),float(nf),float(lift),float(reach),other,float(min(bar)),float(d.xmat[e.base,8])])
        if not allowed(e):return self.finish('ABORT_ENVELOPE_OR_POSTURE')
        if self.phase=='PREPARE':
            stable=(other==3 and min(bar)>=.015 and np.linalg.norm(d.qvel[:3])<.14 and nf<12.)
            self.support_streak=self.support_streak+1 if stable else 0
            if self.support_streak>=C['prepare_support_dwell']:return self.next_phase('LIFT')
            if self.phase_tick>=p['prepare']:return self.finish('NO_STABLE_THREE_SUPPORT')
            return
        self.low_support=self.low_support+1 if other<3 else 0
        if self.low_support>=C['abort_support_dwell']:return self.finish('LOST_OTHER_SUPPORT')
        if self.phase in ('LIFT','REACH'):
            self.unload_streak=self.unload_streak+1 if f[self.leg]<C['unload_N'] and lift>=C['min_lift_m'] else 0
            if self.unload_streak>=C['unload_dwell']:self.unloaded=True
        if self.unloaded:
            self.min_other_after_unload=min(self.min_other_after_unload,other)
            self.reached|=reach>=C['min_reach_m']
        if self.phase=='LIFT' and self.phase_tick>=p['lift_n']:
            return self.next_phase('REACH') if self.unloaded else self.finish('NO_MEASURED_UNLOAD')
        if self.phase=='REACH' and self.phase_tick>=p['reach_n']:
            return self.next_phase('LOWER') if self.reached else self.finish('NO_MEASURED_REACH')
        if self.phase=='LOWER' and self.phase_tick>=p['lower_n']:return self.next_phase('DWELL')
        if self.phase=='DWELL':
            dwell=(f[self.leg]>5. and other==3 and reach>=C['min_reach_m'] and d.xmat[e.base,8]>.92 and np.linalg.norm(d.qvel[:3])<.12 and nf<5.)
            self.dwell=self.dwell+1 if dwell else 0
            if self.dwell>=C['stable_dwell']:return self.finish('STRICT_STEP_SUCCESS')
            if self.phase_tick>=p['dwell_n']:return self.finish('NO_LOADED_DWELL')
    def receipt(self):
        return dict(profile=self.profile,attempted=self.attempted,trigger_reject=self.trigger_reject,status=self.status,active=self.active,total=self.total,unloaded=self.unloaded,reached=self.reached,dwell=self.dwell,max_lift_m=self.max_lift,max_reach_m=self.max_reach,min_other_after_unload=self.min_other_after_unload,max_nonfoot_N=self.max_nonfoot,onset=self.onset,events=self.events,trace=self.trace,commands=self.commands,trace_fields=['control','phase','time','body_x','body_y','body_z','foot_x','foot_y','foot_z','load0','load1','load2','load3','nonfoot_N','lift_m','reach_m','other_loaded','support_barycentric_min','upright'])
class ContactController(v37.SecondController):
    PROFILE=0
    def __init__(self,e,profile='recovery'):
        super().__init__(e,'recovery');self.skill=Release(e,self.PROFILE);e.v40_skill=self.skill;self.hist=deque(maxlen=C['stall_window']+1)
    def command(self,passed):
        e=self.e;d=e.data;self.hist.append(float(d.qpos[0]));f,sl,nf=measurements(e)
        if self.skill.active:self.diag['controls']+=1;return np.zeros(3)
        # Same physical stuck-state trigger as old reverse, now one guarded
        # low-layer attempt. After failure, return exact original controller.
        stalled=len(self.hist)==self.hist.maxlen and d.qpos[0]-self.hist[0]<C['stall_progress_m'] and abs(d.qvel[0])<.08
        lo,hi=e.envelope.bounds(d);near=lo[0]<v37.strip_xmax(e) and d.qpos[0]>=v37.v14.TARGET1-.08
        if not passed and self.skill.attempted<C['attempts'] and near and stalled and nf>=C['nonfoot_N'] and self.recover_phase is None:
            snag=strip_snag(e);eligible=[i for i in range(4) if np.count_nonzero(np.delete(f,i)>5.)>=2]
            if eligible:
                leg=max(eligible,key=lambda i:(snag[i],-f[i]))
                if snag[leg]>=C['snag_N'] and self.skill.start(leg):
                    self.diag['controls']+=1;return np.zeros(3)
        return super().command(passed)
    def ready(self,row,passed):return not self.skill.active and super().ready(row,passed)
    def diagnostics(self):return super().diagnostics()|{'foot_skill':self.skill.receipt()}
class ContactProbe(v21.CourseProbe):
    def advance(self):
        s=getattr(self,'v40_skill',None)
        if s is None or not s.active or self.course_phase!='SECOND':return super().advance()
        m,d=self.model,self.data;target=s.target()
        if target.shape!=(12,) or not np.isfinite(target).all():self.numeric_invalid=True;s.finish('NUMERIC_INVALID');raise NumericStop
        # Actual applied absolute target histories for frozen gait handback.
        self.last=(target-DEFAULT)/RC['action_scale_rad'];self.reference_last=self.last[self.perm].astype(np.float32)
        self.last_delta=np.zeros(12)
        record=dict(control=s.total+1,phase=s.phase,target=target.tolist(),native_substeps=0);s.commands.append(record)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];tau=s.kp*(target-d.qpos[self.qa])-s.kd*v
            eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
            applied=np.clip(np.clip(tau,np.clip(-eff*(1+v/lim),-eff,0.),np.clip(eff*(1-v/lim),0.,eff)),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            self.saturations+=int(np.sum(abs(tau-applied)>1e-8));self.motor_samples+=12;d.ctrl[self.aids]=applied
            mujoco.mj_step(m,d);mujoco.mj_kinematics(m,d);self.substeps+=1;self.sample_n+=1;record['native_substeps']+=1
            lo,hi=self.envelope.bounds(d);edge=max(abs(lo[1]),abs(hi[1]));self.max_edge=max(self.max_edge,float(edge));total=0.;hit=False;md=0.
            for i,c in enumerate(d.contact[:d.ncon]):
                f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);total+=max(0.,float(f[0]));md=min(md,float(c.dist));a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    g=b if a in self.obs_ids else a
                    if m.geom_bodyid[g]!=0:self.peak_force=max(self.peak_force,float(f[0]));hit|=f[0]>1.
            self.sample_peak_total_force=max(self.sample_peak_total_force,total);self.sample_min_dist=min(self.sample_min_dist,md)
            if total>C['force_cap_N'] or any(w.number for w in d.warning) or not np.isfinite(np.r_[d.qpos,d.qvel,total]).all():
                self.numeric_invalid=True;s.finish('NUMERIC_INVALID');raise NumericStop
            if hit:s.finish('TALL_CONTACT');raise CollisionStop
            if edge>.8:s.finish('BODY_CLEARANCE_EXIT');raise ClearanceStop
        self.t+=1
        s.observe()
def worker(task):
    cache,ref,seed,domain,arm,profile=task;torch.set_num_threads(1)
    oldP=v21.CourseProbe;oldC=v37.SecondController;oldN=v21.native
    class Controller(ContactController):PROFILE=profile
    def native(e,cmd,k):
        try:return oldN(e,cmd,k)
        except NumericStop:
            d=e.data;return 'NUMERIC_INVALID',[float(d.time),float(d.qpos[0]),float(d.qpos[1]),float(d.xmat[e.base,8]),float(yaw(e)),float(np.linalg.norm(d.qvel[:2])),e.max_edge]
    if arm.startswith('contact'):
        v21.CourseProbe=ContactProbe;v37.SecondController=Controller;v21.native=native
    try:
        r=v37.worker((cache,ref,seed,domain,'baseline' if arm=='baseline' else 'recovery'),first_arm='baseline' if arm=='baseline' else 'inward_slip')
    finally:v21.CourseProbe=oldP;v37.SecondController=oldC;v21.native=oldN
    r['arm']=arm
    # Foot skill can remain live when second budget exhausted or fall guard.
    fs=(r.get('second_controller') or {}).get('foot_skill')
    if fs and fs['active']:
        fs['status']='COURSE_'+r['status']
    return r
def metrics(rows):
    a=v37.metrics(rows);f=[(x.get('second_controller') or {}).get('foot_skill') for x in rows];f=[q for q in f if q]
    a['all']['contact_skill']=dict(attempts=sum(q['attempted'] for q in f),controls=sum(q['total'] for q in f),unloaded=sum(q['unloaded'] for q in f),reached=sum(q['reached'] for q in f),strict_step_success=sum(q['status']=='STRICT_STEP_SUCCESS' for q in f),statuses={k:sum(q['status']==k for q in f) for k in sorted({q['status'] for q in f})})
    return a
def read(out,split,arm):
    return json.loads(lzma.decompress((out/f'{split}_{arm}.json.xz').read_bytes()))
def save(out,split,arm,rows):
    b=lzma.compress(json.dumps(rows,separators=(',',':')).encode(),preset=6);assert len(b)<880000
    (out/f'{split}_{arm}.json.xz').write_bytes(b)
def run(cache,ref,out,split,workers,profile=None):
    out.mkdir(parents=True,exist_ok=True);by=SEEDS[split]
    specs=[(ARM_OLD,0),('contact0',0),('contact1',1)] if split=='train' else [('baseline',0),(ARM_OLD,0),('contact_selected',profile)]
    tasks=[(cache,ref,n,d,a,p) for d,ss in by.items() for n in ss for a,p in specs]
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(worker,tasks))
    for a,p in specs:
        z=[x for x in rows if x['arm']==a];save(out,split,a,z);print(split,a,metrics(z)['all'],flush=True)
    if split=='train':
        mm={a:metrics([x for x in rows if x['arm']==a])['all'] for a in ('contact0','contact1')}
        # Conservative ordered calibration: numeric-valid, fewer overall
        # illegal stops, more full goals, verified local step, lower profile.
        def key(a):
            z=mm[a];return (z['numeric_valid'],-z['falls']-z['contacts']-z['exits'],z['goal_success'],z['contact_skill']['strict_step_success'],-int(a[-1]))
        selected=max(mm,key=key);r=dict(selected=int(selected[-1]),ordered_rule='numeric_valid, fewer falls+contacts+exits, goal success, strict local step, conservative profile tie',train_metrics=mm)
        (out/'selection.json').write_text(json.dumps(r,indent=2));print('frozen',r['selected'],flush=True)
def gate(a,b):
    # Original full-goal, numeric and every-domain/family safety gate;
    # first-stage nonregression vs exact matched continuation.
    return v21.gate(a,b) and a['all']['first_pass']>=b['all']['first_pass'] and all(a[k]['first_pass']>=b[k]['first_pass'] and a[k]['second_pass']>=b[k]['second_pass'] for k in (*DOMAINS,'fixed','irregular'))
def summarize(out):
    choice=json.loads((out/'selection.json').read_text())
    rep=dict(scope=__doc__,seeds=SEEDS,profiles=P,config=C,selection=choice,split={},gate=False,promoted=False)
    for s in SEEDS:
        arms=(ARM_OLD,'contact0','contact1') if s=='train' else ('baseline',ARM_OLD,'contact_selected')
        rr={a:read(out,s,a) for a in arms}
        for a,z in rr.items():
            assert v30.match_setup(z,rr[ARM_OLD])
            if a!='baseline':
                for x,y in zip(z,rr[ARM_OLD]):
                    assert all(x[k]==y[k] for k in ('first_status','first_trace_sha256','first_substeps','handoff','first_measure','first_feedback'))
        common=[all(z[i]['numeric_valid'] for z in rr.values()) for i in range(len(rr[ARM_OLD]))]
        rep['split'][s]=dict(all={a:metrics(z) for a,z in rr.items()},common={a:metrics([x for x,ok in zip(z,common) if ok]) for a,z in rr.items()},common_n=sum(common),native_courses=sum(len(z) for z in rr.values()),native_substeps=sum(x['native_substeps'] for z in rr.values() for x in z),numeric_invalid=[{k:x[k] for k in ('seed','arm','domain','status','peak_total_normal_N')} for z in rr.values() for x in z if not x['numeric_valid']])
    rep['gate']=all(gate(rep['split'][s][q]['contact_selected'],rep['split'][s][q][b]) for s in ('validation','test') for q in ('all','common') for b in ('baseline',ARM_OLD))
    (out/'summary.json').write_text(json.dumps(rep,indent=2,allow_nan=False));return rep
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--workers',type=int,default=3);p.add_argument('--split',choices=('train','validation','test','all'),default='all');a=p.parse_args();cache=ensure_assets(a.cache);ref=fetch_reference(cache/'rough_reference_v04')
    for s in SEEDS if a.split=='all' else (a.split,):
        profile=None if s=='train' else json.loads((a.out/'selection.json').read_text())['selected']
        run(cache,ref,a.out,s,a.workers,profile)
    if all((a.out/f'{s}_contact_selected.json.xz').exists() for s in ('validation','test')):summarize(a.out)
