# SPDX-License-Identifier: Apache-2.0
"""Train a native support-state phase step from physical branch rollouts.
Isolated entry placement before time zero; settled/captured native stance;
no state assignment during live trial. Training branches only restore exact
native snapshots. The reusable controller never resets MuJoCo.
"""
import argparse,fcntl,gzip,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco,torch
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_gap_probe_v12 import ClearanceStop
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_foot_branch_v15 import FootProbe as Base
from training_public.terrain_second_gap_v13 import snapshot,restore,min_ground_dist
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public.terrain_contact_v04 import LEGS
from training_public import terrain_supported_continuation_v14 as v14
from training_public.terrain_envelope_v10 import digest
SPLITS={'train':list(range(17000,17036)), 'validation':list(range(17050,17060)), 'test':list(range(17070,17084))}
# Two bounded swing profiles per leg. Phase lengths in 50 Hz controls.
PROFILES=((.07,.065,12,14,16),(.105,.10,15,17,18))
CLASSES=tuple((i,p) for i in range(4) for p in range(2))
LIMIT=np.array([.18,.35,.40]);STEP_LIMIT=np.array([.10,.22,.25])
HOLD=12;AFTER=30;DIM=96
RISK=('FALL','CONTACT','BODY_CLEARANCE_EXIT')
def solve(J,err):
    return np.clip(J.T@np.linalg.solve(J@J.T+.055**2*np.eye(3),err),-STEP_LIMIT,STEP_LIMIT)
def support_ok(e,info=None):
    f,_=e.foot_info() if info is None else info;lo,hi=e.envelope.bounds(e.data)
    return bool(np.sum(f[:,0]>5)==4 and np.linalg.norm(e.data.qvel[:2])<.12 and e.data.xmat[e.base,8]>.92 and max(abs(lo[1]),abs(hi[1]))<.76)
def feature(e,info=None):
    f,_=e.foot_info() if info is None else info;d=e.data;o,_,_=e.proprio();lo,hi=e.envelope.bounds(d);psi=yaw(e)
    feet=d.geom_xpos[e.foot_ids]-d.qpos[:3]
    x=np.r_[o,d.qvel[:2],np.sin(psi),np.cos(psi),d.qpos[2],lo[1],hi[1],f.ravel()/np.tile([60,1,50,.13,.13,1,1,.35],4),feet.ravel()/ .35]
    assert x.shape==(DIM,) and np.isfinite(x).all()
    return np.clip(x,-10,10).astype(np.float32)
def analytic(e,info=None):
    f,_=e.foot_info() if info is None else info
    score=np.clip(f[:,4]/.10,0.,2.)-.18*np.clip(f[:,0]/40.,0.,3.)+.10*np.maximum(f[:,5],0.)
    leg=int(np.argmax(score));return 2*leg+int(f[leg,4]>.035)
class PhaseStepController:
    def __init__(self,e,actor=None):
        self.e=e;self.actor=actor;self.active=False;self.done=False;self.failed=False;self.k=0;self.phase='IDLE';self.leg=None
    def start(self,index=None):
        e=self.e;info=e.foot_info()
        if not support_ok(e,info):return False
        self.index=int(index if index is not None else analytic(e,info) if self.actor is None else self.actor(feature(e,info)))
        if not 0<=self.index<len(CLASSES):return False
        self.leg,p=CLASSES[self.index];self.stride,self.height,self.lift_n,self.reach_n,self.lower_n=PROFILES[p]
        self.frames=self.lift_n+self.reach_n+self.lower_n+HOLD
        self.anchors=e.data.geom_xpos[e.foot_ids].copy();self.heading=rot(yaw(e))[:,0];self.initial=self.anchors[self.leg].copy()
        self.destination=self.initial.copy();self.destination[:2]+=self.heading*self.stride
        self.destination[2]=e.ground(self.destination[:2])+e.model.geom_size[e.foot_ids[self.leg],0]-.002
        obstacle=max(e.ground(self.initial[:2]+a*self.heading) for a in np.linspace(0,self.stride,5))
        self.peak=max(self.initial[2]+self.height,obstacle+e.model.geom_size[e.foot_ids[self.leg],0]+.038)
        # A cap prevents tall/cliff commands outside the local experimental domain.
        self.peak=min(self.initial[2]+.135,self.peak)
        self.k=0;self.active=True;self.done=False;self.failed=False;self.phase='LIFT';self.unloaded=False;self.reached=False;self.recontact=0;self.max_lift=0.;self.max_forward=0.;self.min_other=3;self.three_support=0;self.samples=0
        return True
    def targets(self):
        k=self.k+1;t=self.anchors.copy();a=self.initial.copy()
        if k<=self.lift_n:
            self.phase='LIFT';q=k/self.lift_n;a[2]+=(self.peak-a[2])*q
        elif k<=self.lift_n+self.reach_n:
            self.phase='REACH';q=(k-self.lift_n)/self.reach_n;a[:2]+=(self.destination[:2]-a[:2])*q;a[2]=self.peak
        elif k<=self.lift_n+self.reach_n+self.lower_n:
            self.phase='LOWER';q=(k-self.lift_n-self.reach_n)/self.lower_n;a=self.destination.copy();a[2]+=(self.peak-a[2])*(1-q)
        else:self.phase='RECONTACT';a=self.destination.copy()
        t[self.leg]=a;return t
    def delta(self,nominal_target):
        if not self.active:return np.zeros(12)
        e=self.e;d,m=e.data,e.model;targets=self.targets();out=np.zeros(12)
        for i,gid in enumerate(e.foot_ids):
            ix=slice(3*i,3*i+3);mujoco.mj_jacGeom(m,d,e.jac,None,int(gid))
            error=targets[i]-d.geom_xpos[gid];error=np.clip(error,-.10,.10)
            q=d.qpos[e.qa[ix]]+solve(e.jac[:,e.va[ix]],error)
            # Three stance feet remain anchored; the swing target is absolute in
            # live world coordinates. Bound all correction relative to frozen gait.
            out[ix]=np.clip(q-nominal_target[ix],-LIMIT,LIMIT)
        return out
    def observe(self):
        if not self.active:return
        e=self.e;f,_=e.foot_info();pos=e.data.geom_xpos[e.foot_ids[self.leg]]
        forward=float((pos[:2]-self.initial[:2])@self.heading);lift=float(pos[2]-self.initial[2])
        self.max_lift=max(self.max_lift,lift);self.max_forward=max(self.max_forward,forward)
        other=int(np.sum(np.delete(f[:,0],self.leg)>5.));self.min_other=min(self.min_other,other);self.three_support+=other==3;self.samples+=1
        self.unloaded|=bool(f[self.leg,0]<3. and lift>=.025)
        self.reached|=bool(self.unloaded and forward>=.045)
        good=self.reached and f[self.leg,0]>5. and forward>=.035 and other>=2 and e.data.xmat[e.base,8]>.90
        self.recontact=self.recontact+1 if good else 0;self.k+=1
        if self.recontact>=5 and self.k>=self.lift_n+self.reach_n:
            self.done=True;self.active=False
        elif self.k>=self.frames:
            self.failed=True;self.active=False
class PhaseProbe(Base):
    def __init__(self,cache,mode,path):
        super().__init__(cache,mode,path);self.phase_ctrl=None
    def advance(self):
        if self.phase_ctrl is None or not self.phase_ctrl.active:return super().advance()
        m,d=self.model,self.data;raw=self.reference_action(self.reference_observation())
        self.reference_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy()
        nominal=np.clip(DEFAULT+RC['action_scale_rad']*mapped,self.lo_lim,self.hi_lim)
        self.last_delta=self.phase_ctrl.delta(nominal)
        target=np.clip(nominal+self.last_delta,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            vv=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*vv;eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
            lo=np.clip(-eff*(1+vv/lim),-eff,0.);hi=np.clip(eff*(1-vv/lim),0.,eff)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d)
            lb,ub=self.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));self.max_edge=max(self.max_edge,float(edge))
            for i,c in enumerate(d.contact[:d.ncon]):
                a,b=int(c.geom1),int(c.geom2)
                if (a in self.obs_ids)^(b in self.obs_ids):
                    q=b if a in self.obs_ids else a
                    if m.geom_bodyid[q]!=0:
                        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);self.peak_force=max(self.peak_force,float(f[0]))
                        if f[0]>1.:raise CollisionStop
            if edge>.8:raise ClearanceStop
        self.t+=1;self.phase_ctrl.observe()
def native(e,cmd):
    e.cmd=np.asarray(cmd).copy()
    try:e.advance()
    except CollisionStop:return 'CONTACT'
    except ClearanceStop:return 'BODY_CLEARANCE_EXIT'
    if e.data.xmat[e.base,8]<.55 or e.data.qpos[2]<.19:return 'FALL'
    return 'RUNNING'
def prepare(e,seed,stage):
    e.reset(seed=seed);e.substeps=0;e.max_edge=0.;e.peak_force=0.;e.phase_ctrl=None;e.active=False
    d=e.data;m=e.model;rng=np.random.default_rng(seed+160000)
    # Explicit isolated initial condition, corrected before any native step.
    # Stage0 flat open, stage1 first low strip, stage2 original third strip.
    x=(.20,.60,2.04)[stage]+rng.uniform(-.035,.035);y=(0.,-.47,v14.CENTER2)[stage]+rng.uniform(-.025,.025)
    d.qpos[:3]=[x,y,.34];d.qpos[3:7]=[1.,0.,0.,0.];d.qpos[e.qa]=DEFAULT;d.qvel[:]=0;d.ctrl[:]=0
    mujoco.mj_forward(m,d);raised=0.
    for _ in range(30):
        pen=min_ground_dist(e)
        if pen>=-.001:break
        dz=max(.002,min(.025,-pen+.002));d.qpos[2]+=dz;raised+=dz;mujoco.mj_forward(m,d)
    if min_ground_dist(e)<-.001:return 'INITIAL_PENETRATION',None
    e.reference_last[:]=0;e.last[:]=0;e.cmd=np.zeros(3);e.t=0
    initial=dict(xy=d.qpos[:2].tolist(),z=float(d.qpos[2]),raised_m=raised,min_contact_dist_m=min_ground_dist(e))
    # Native zero-command settlement; no pose assignment after this point.
    stable=0
    for _ in range(120):
        st=native(e,[0,0,0])
        if st!='RUNNING':return st,initial
        stable=stable+1 if support_ok(e) else 0
        if stable>=5:break
    else:return 'NO_SETTLED_SUPPORT',initial
    # Stage2 intentionally seek all-loaded slow support under positive gait
    # demand (not assume this is a stalled locomotion episode).
    if stage==2:
        stable=0
        for k in range(65):
            st=native(e,[.42,0,0])
            if st!='RUNNING':return st,initial
            stable=stable+1 if support_ok(e) and abs(d.qvel[0])<.08 and k>=15 else 0
            if stable>=4:break
        else:return 'NO_LOADED_STAGNATION',initial
    return 'SUPPORT',initial
def skill(e,index,arm,trace=True):
    ctrl=PhaseStepController(e);assert ctrl.start(index);e.phase_ctrl=ctrl if arm!='frozen' else None
    d=e.data;origin=d.qpos[:2].copy();start=e.substeps;rows=[];status='RUNNING';slip=[];nonfoot=[]
    # Frozen uses same chosen leg and same phase criterion without intervention.
    for _ in range(ctrl.frames):
        st=native(e,[.12,0,0])
        if arm=='frozen' and st=='RUNNING':ctrl.targets();ctrl.observe()
        f,nf=e.foot_info();slip.append(float(np.mean(f[:,1])));nonfoot.append(float(nf))
        if trace:rows.append([float(d.time),*d.qpos[:3].tolist(),float(d.xmat[e.base,8]),e.max_edge,ctrl.phase,*d.geom_xpos[e.foot_ids].ravel().tolist(),*f[:,0].tolist()])
        if st!='RUNNING':status=st;break
        if ctrl.done or ctrl.failed:break
    e.phase_ctrl=None
    completed=bool(ctrl.done and ctrl.min_other>=2 and status=='RUNNING')
    phase_progress=float(d.qpos[0]-origin[0]);phase_end=d.qpos[:2].tolist()
    if status=='RUNNING':
        for _ in range(AFTER):
            st=native(e,[.42,0,0]);f,nf=e.foot_info();slip.append(float(np.mean(f[:,1])));nonfoot.append(float(nf))
            if trace:rows.append([float(d.time),*d.qpos[:3].tolist(),float(d.xmat[e.base,8]),e.max_edge,'AFTER',*d.geom_xpos[e.foot_ids].ravel().tolist(),*f[:,0].tolist()])
            if st!='RUNNING':status=st;break
    if status=='RUNNING':status='SUCCESS' if completed else 'STEP_FAIL'
    return dict(status=status,success=status=='SUCCESS',phase_completed=completed,phase_done=bool(ctrl.done),leg=LEGS[ctrl.leg],index=index,max_lift_m=ctrl.max_lift,max_forward_m=ctrl.max_forward,unloaded=ctrl.unloaded,reached=ctrl.reached,recontact_controls=ctrl.recontact,min_other_support=ctrl.min_other,three_support_fraction=ctrl.three_support/max(1,ctrl.samples),phase_progress_m=phase_progress,phase_end_xy=phase_end,progress_m=float(d.qpos[0]-origin[0]),final_xy=d.qpos[:2].tolist(),native_substeps=e.substeps-start,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,mean_slip_m_s=float(np.mean(slip)),mean_nonfoot_N=float(np.mean(nonfoot)),trace=rows)
def branch(e):
    s=snapshot(e);scores=[];counts=[];details=[]
    for k in range(len(CLASSES)):
        restore(e,s);r=skill(e,k,'teacher',False)
        risk=r['status'] in RISK
        score=8.*r['success']+3.*r['phase_completed']+2.*r['unloaded']+1.*r['reached']+4.*min(.12,r['progress_m'])+1.2*min(.1,r['max_lift_m'])+1.2*min(.12,r['max_forward_m'])-10.*risk-2.*max(0,2-r['min_other_support'])-.25*r['mean_slip_m_s']
        scores.append(float(score));counts.append(r['native_substeps']);details.append({k1:r[k1] for k1 in ('status','success','phase_completed','leg','max_lift_m','max_forward_m','min_other_support','progress_m','native_substeps')})
    restore(e,s)
    return int(np.argmax(scores)),scores,sum(counts),details
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(DIM,64),torch.nn.Tanh(),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,len(CLASSES)))
    def forward(self,x):return self.net(x)
def fit(a):
    torch.set_num_threads(1);torch.manual_seed(16016);rng=np.random.default_rng(16016)
    mu=a['x'].mean(0);sd=np.maximum(a['x'].std(0),.025);x=torch.from_numpy(((a['x']-mu)/sd).astype(np.float32));y=torch.from_numpy(a['class'])
    n=Net();op=torch.optim.AdamW(n.parameters(),lr=.0015,weight_decay=.0001);curve=[]
    for i in range(1000):
        ix=rng.integers(len(x),size=32);loss=torch.nn.functional.cross_entropy(n(x[ix]),y[ix]);op.zero_grad();loss.backward();op.step()
        if i%100==0 or i==999:curve.append([i+1,float(loss.detach())])
    return {'mu':mu,'sd':sd,**{k:v.detach().numpy().copy() for k,v in n.state_dict().items()}},curve
def load_actor(path):
    with np.load(path,allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    return predictor(w)
def predictor(w):
    n=Net();n.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in n.state_dict()});n.eval()
    if len(w['mu'])!=DIM or not all(np.isfinite(a).all() for a in w.values()):raise ValueError('invalid v16 actor')
    def f(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(DIM,) or not np.isfinite(x).all():raise ValueError('bad native phase input')
        with torch.no_grad():return int(n(torch.from_numpy(((x-w['mu'])/w['sd']).astype(np.float32))[None]).argmax())
    return f
def worker(item):
    cache,path,seed,stage,arm,w=item;torch.set_num_threads(1)
    with (Path(cache)/'.v13_gap_build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);e=PhaseProbe(cache,'fixed' if seed%2==0 else 'irregular',path)
    st,initial=prepare(e,seed,stage);r=dict(seed=seed,stage=stage,terrain='fixed' if seed%2==0 else 'irregular',arm=arm,onset=st=='SUPPORT',onset_status=st,initial=initial,prefix_substeps=e.substeps,prefix_peak_body_edge=e.max_edge,prefix_peak_force=e.peak_force,status=st,success=False,phase_completed=False)
    label=None
    if st=='SUPPORT':
        f,_=e.foot_info();r['onset_xy']=e.data.qpos[:2].tolist();r['onset_load_N']=f[:,0].tolist();r['onset_vx']=float(e.data.qvel[0]);r['onset_sha256']=digest(np.r_[e.data.qpos,e.data.qvel,e.reference_last,e.last,e.cmd]);x=feature(e)
        if arm=='teacher':
            k,s,c,details=branch(e);label=(x,k,s);r['branch_substeps']=c;r['branches']=details
        elif arm=='learned':k=predictor(w)(x)
        else:k=analytic(e)
        r.update(skill(e,k,arm))
    return r,label
def metrics(rows):
    def f(r):return dict(n=len(r),onsets=sum(x['onset'] for x in r),success=sum(x['success'] for x in r),phase_completed=sum(x['phase_completed'] for x in r),statuses={k:sum(x['status']==k for x in r) for k in sorted({x['status'] for x in r})})
    return {'all':f(rows),**{m:f([x for x in rows if x['terrain']==m]) for m in ('fixed','irregular')}}
def gate(a,b):
    return a['all']['success']>b['all']['success'] and all(a[m]['success']>=b[m]['success'] and all(a[m]['statuses'].get(k,0)<=b[m]['statuses'].get(k,0) for k in RISK) for m in ('fixed','irregular'))
def run(cache,path,out,workers):
    out.mkdir(parents=True,exist_ok=False);rep=dict(scope='isolated initial native support capture curriculum then single-foot phase skill; original raised strip heldout, no normal route claim; training branches only restored',seeds=SPLITS,profiles=PROFILES,classes=CLASSES)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def execute(split,arm,w=None):
            rs=list(pool.map(worker,[(cache,path,s,i//12 if split=='train' else 2,arm,w) for i,s in enumerate(SPLITS[split])]))
            rows=[r for r,l in rs];q=dict(summary=metrics(rows),trials=rows);print(split,arm,q['summary'],flush=True);return q,rs
        q,rs=execute('train','teacher');rep['train']=q
        labels=[(r['seed'],*l) for r,l in rs if l is not None]
        if len(labels)<8:raise RuntimeError('insufficient genuine support labels')
        a={k:np.asarray([v[i] for v in labels]) for i,k in enumerate(('seed','x','class','scores'))}
        np.savez_compressed(out/'labels.npz',**a);w,curve=fit(a);np.savez_compressed(out/'actor.npz',**w)
        rep['training']=dict(labels=len(labels),updates=1000,class_counts=np.bincount(a['class'],minlength=len(CLASSES)).tolist(),branch_native_substeps=sum(r.get('branch_substeps',0) for r,l in rs),loss_curve=curve)
        for split in ('validation','test'):
            rep[split]={}
            for arm in ('frozen','analytic','learned'):
                q,_=execute(split,arm,w);rep[split][arm]=q
                with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
            rep[split+'_gate']=all(gate(rep[split]['learned']['summary'],rep[split][k]['summary']) for k in ('frozen','analytic'))
        rep['qualified']=rep['validation_gate'] and rep['test_gate'];rep['route_promotion']=False
        with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,a.workers)
