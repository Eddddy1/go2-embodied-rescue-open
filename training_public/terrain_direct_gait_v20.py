# SPDX-License-Identifier: Apache-2.0
"""Structured direct low-layer gait + PPO joint-target policy; native curriculum.
No frozen ONNX locomotion action used after initial setup. Isolated skill trials,
not complete route. Direct target corrections learned from actual contacts.
"""
import argparse,fcntl,gzip,json,math
from pathlib import Path
import numpy as np
import mujoco,gymnasium as gym
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_foot_branch_v15 import FootProbe as Base
from training_public.terrain_second_gap_v13 import min_ground_dist
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public.terrain_supported_continuation_v14 import CENTER1,CENTER2
SEEDS={'train':[list(range(200000+i*100,200060+i*100)) for i in range(3)],
       'development':[list(range(201000+i*100,201006+i*100)) for i in range(3)],
       'validation':[list(range(202000+i*100,202008+i*100)) for i in range(3)],
       'test':[list(range(203000+i*100,203012+i*100)) for i in range(3)]}
DIM=81;ACT=12;PERIOD=.48;DUTY=.62;STRIDE=.13;LIFT=.075
CORR=np.array([.35,.60,.75]*4)
NEUTRAL=np.array([.10,.85,-1.60,-.10,.85,-1.60,.10,.85,-1.60,-.10,.85,-1.60])
OFF=np.array([0.,.5,.5,0.]);RISK=('FALL','CONTACT','BODY_CLEARANCE_EXIT','NUMERICAL')
HORIZON=220
def phases(p):return (p+OFF)%1.
def path(p):
    if p<DUTY:return np.array([STRIDE*(.5-p/DUTY),0.,0.])
    u=(p-DUTY)/(1-DUTY);return np.array([STRIDE*(-.5+(.5-.5*math.cos(math.pi*u))),0.,LIFT*math.sin(math.pi*u)])
def make_table(e,n=96):
    """Offline IK of desired root-relative foot paths using dummy MjData only."""
    m=e.model;d=mujoco.MjData(m);d.qpos[:3]=[0,0,.34];d.qpos[3:7]=[1,0,0,0];d.qpos[e.qa]=NEUTRAL;mujoco.mj_forward(m,d)
    anchor=d.geom_xpos[e.foot_ids].copy();jac=np.zeros((3,m.nv));table=[]
    for k in range(n):
        d.qpos[e.qa]=NEUTRAL
        targets=anchor+np.stack([path(p) for p in phases(k/n)])
        for _ in range(8):
            mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
            for i,gid in enumerate(e.foot_ids):
                ix=slice(3*i,3*i+3);mujoco.mj_jacGeom(m,d,jac,None,int(gid));J=jac[:,e.va[ix]]
                err=targets[i]-d.geom_xpos[gid];dq=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(3),err)
                d.qpos[e.qa[ix]]=np.clip(d.qpos[e.qa[ix]]+np.clip(dq,-.18,.18),e.lo_lim[ix],e.hi_lim[ix])
        table.append(d.qpos[e.qa].copy())
    return np.asarray(table)
def nominal(table,phase):
    q=(phase%1)*len(table);i=int(q);r=q-i
    return (1-r)*table[i]+r*table[(i+1)%len(table)]
class DirectGaitController:
    def __init__(self,e,actor=None,table=None,center=None):
        self.e=e;self.actor=actor;self.table=make_table(e) if table is None else table;self.center=float(e.data.qpos[1] if center is None else center)
        self.phase=0.;self.prev=np.zeros(12,np.float32);self.k=0;self.active=False;self.cycles=0
    def start(self,require_support=True):
        f,_=self.e.foot_info()
        if require_support and (np.sum(f[:,0]>5)<3 or self.e.data.xmat[self.e.base,8]<.90 or np.linalg.norm(self.e.data.qvel[:2])>.18):return False
        self.phase=0.;self.prev[:]=0;self.k=0;self.active=True;self.cycles=0;self.in_air=np.zeros(4,bool);self.start_foot=self.e.data.geom_xpos[self.e.foot_ids].copy();self.air_forward=np.zeros(4);self.unloads=0;self.recontacts=0;self.step_pairs=0;self.previous_loaded=f[:,0]>5;self.start_x=float(self.e.data.qpos[0]);return True
    def state(self):
        e=self.e;d=e.data;R=d.xmat[e.base].reshape(3,3);f,_=e.foot_info();lo,hi=e.envelope.bounds(d);p=phases(self.phase);psi=yaw(e)
        x=np.r_[np.sin(2*np.pi*p),np.cos(2*np.pi*p),d.qpos[e.qa]-NEUTRAL,d.qvel[e.va]*.05,R.T@[0,0,-1],d.qvel[3:6]*.2,R.T@d.qvel[:3],
                f[:,0]/40.,f[:,1],f[:,2]/40.,f[:,3]/.13,f[:,4]/.13,.30,(self.center-d.qpos[1])*3.,np.sin(psi),np.cos(psi),lo[1],hi[1],self.prev,d.qpos[2],(d.qpos[0]-self.start_x)]
        assert x.shape==(DIM,) and np.isfinite(x).all()
        return np.clip(x,-10,10).astype(np.float32)
    def target(self,action=None):
        if not self.active:raise RuntimeError('start direct controller first')
        if action is None:action=np.zeros(12,np.float32) if self.actor is None else self.actor(self.state())
        self.prev=.55*self.prev+.45*np.clip(np.asarray(action,np.float32),-1,1)
        # Ease phase gait from neutral over first 0.3 s without resetting physics.
        r=min(1.,(self.k+1)/15.)
        target=NEUTRAL+r*(nominal(self.table,self.phase)-NEUTRAL)+self.prev*CORR*r
        return np.clip(target,self.e.lo_lim,self.e.hi_lim)
    def observe(self):
        e=self.e;f,_=e.foot_info();p=phases(self.phase);loaded=f[:,0]>5;pos=e.data.geom_xpos[e.foot_ids];fw=rot(yaw(e))[:,0]
        for i in range(4):
            if self.previous_loaded[i] and not loaded[i]:
                self.start_foot[i]=pos[i];self.in_air[i]=True;self.air_forward[i]=0.;self.unloads+=1
            if self.in_air[i]:
                self.air_forward[i]=max(self.air_forward[i],float((pos[i,:2]-self.start_foot[i,:2])@fw))
            if loaded[i] and self.in_air[i]:
                self.recontacts+=1;self.step_pairs+=int(self.air_forward[i]>=.025);self.in_air[i]=False
        self.previous_loaded=loaded.copy();self.phase=(self.phase+STEP/PERIOD)%1.;self.k+=1;self.cycles=self.k*STEP/PERIOD
class DirectProbe(Base):
    def __init__(self,cache,mode,path):
        super().__init__(cache,mode,path);self.base_mass=self.model.body_mass.copy();self.base_inertia=self.model.body_inertia.copy();self.base_friction=self.model.geom_friction.copy();self.table=make_table(self)
    def motor(self,target):
        m,d=self.model,self.data
        for _ in range(DECIMATION):
            vv=d.qvel[self.va];tau=32.*(target-d.qpos[self.qa])-.8*vv
            eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
            lo=np.clip(-eff*(1+vv/lim),-eff,0.);hi=np.clip(eff*(1-vv/lim),0.,eff)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():return 'NUMERICAL'
            a,b=self.envelope.bounds(d);edge=max(abs(a[1]),abs(b[1]));self.max_edge=max(self.max_edge,float(edge))
            for i,c in enumerate(d.contact[:d.ncon]):
                a1,b1=int(c.geom1),int(c.geom2)
                if (a1 in self.obs_ids)^(b1 in self.obs_ids):
                    q=b1 if a1 in self.obs_ids else a1
                    if m.geom_bodyid[q]!=0:
                        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);self.peak_force=max(self.peak_force,float(f[0]))
                        if f[0]>1.:return 'CONTACT'
            if edge>.8:return 'BODY_CLEARANCE_EXIT'
        self.t+=1
        if d.qpos[2]<.16 or d.xmat[self.base,8]<.55:return 'FALL'
        return 'RUNNING'
    def prepare(self,seed,stage):
        self.mode='irregular' if stage==2 and seed%2 else 'fixed';self.randomize=self.mode!='fixed'
        m,d=self.model,self.data;m.body_mass[:]=self.base_mass;m.body_inertia[:]=self.base_inertia;m.geom_friction[:]=self.base_friction
        self.reset(seed=seed);self.substeps=0;self.max_edge=0.;self.peak_force=0.;self.active=False
        rng=np.random.default_rng(seed+202020)
        if stage==0:m.geom_pos[self.terrain_ids,2]=-1.
        if stage==2:
            mass=float(rng.uniform(.88,1.12));friction=float(rng.uniform(.65,1.25));m.body_mass[1:]*=mass;m.body_inertia[1:]*=mass;m.geom_friction[self.ground_ids,0]*=friction
        else:mass=friction=1.
        mujoco.mj_setConst(m,d)
        x=(.02,.48,1.73)[stage]+rng.uniform(-.025,.025);center=(0.,CENTER1,CENTER2)[stage]
        d.qpos[:3]=[x,center+rng.uniform(-.025,.025),.34];d.qpos[3:7]=[1.,0.,0.,0.];d.qpos[self.qa]=NEUTRAL;d.qvel[:]=0;d.ctrl[:]=0;mujoco.mj_forward(m,d)
        raised=0.
        for _ in range(30):
            pen=min_ground_dist(self)
            if pen>=-.001:break
            dz=max(.002,min(.025,-pen+.002));d.qpos[2]+=dz;raised+=dz;mujoco.mj_forward(m,d)
        if min_ground_dist(self)<-.001:return 'INITIAL_PENETRATION',center,mass,friction,raised
        self.t=0;stable=0
        for _ in range(60):
            st=self.motor(NEUTRAL)
            if st!='RUNNING':return st,center,mass,friction,raised
            f,_=self.foot_info()
            good=np.sum(f[:,0]>5)>=3 and np.linalg.norm(d.qvel[:2])<.18 and d.xmat[self.base,8]>.90
            stable=stable+1 if good else 0
            if stable>=4:return 'SUPPORT',center,mass,friction,raised
        return 'NO_SUPPORT',center,mass,friction,raised
class Env(gym.Env):
    def __init__(self,cache,path,rank=0,workers=1):
        super().__init__();self.rank=rank;self.workers=workers;self.stage=0;self.rng=np.random.default_rng(200020+rank);self.prefix_failures=[]
        with (Path(cache)/'.v13_gap_build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);self.e=DirectProbe(cache,'fixed',path)
        self.action_space=spaces.Box(-1,1,(ACT,),np.float32);self.observation_space=spaces.Box(-10,10,(DIM,),np.float32)
    def begin(self,seed,stage):
        e=self.e;st,center,mass,friction,raised=e.prepare(seed,stage)
        self.seed=seed;self.stage=stage;self.center=center;self.mass=mass;self.friction=friction;self.raised=raised;self.onset=st;self.start_sub=e.substeps
        self.ctrl=DirectGaitController(e,table=e.table,center=center)
        if st!='SUPPORT':return None
        assert self.ctrl.start();self.start_xy=e.data.qpos[:2].copy();self.steps=0;self.ret=0.;self.best=0.;self.sums=np.zeros(5);self.previous_pairs=0
        return self.ctrl.state()
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        for _ in range(100):
            s=int(self.rng.choice(SEEDS['train'][self.stage][self.rank::self.workers]));o=self.begin(s,self.stage)
            if o is not None:return o,{}
            self.prefix_failures.append([self.stage,s,self.onset])
        raise RuntimeError('no native support onset')
    def step(self,a):
        e=self.e;d=e.data;x0=float(d.qpos[0]);tar=self.ctrl.target(a);st=e.motor(tar);self.steps+=1
        if st=='NUMERICAL':o=np.zeros(DIM,np.float32)
        else:self.ctrl.observe();o=self.ctrl.state()
        f,nf=e.foot_info();p=phases(self.ctrl.phase);up=float(d.xmat[e.base,8]);lv=d.qvel[:2];progress=float(d.qpos[0]-self.start_xy[0]);self.best=max(progress,self.best)
        # Physically measured swing load release/recontact and pair advance,
        # not phase alone. Track steady forward velocity without lateral drift.
        swing=p>=DUTY;load=f[:,0]>5
        match=np.mean(swing!=load);pairs=self.ctrl.step_pairs-self.previous_pairs;self.previous_pairs=self.ctrl.step_pairs
        reward=2.5*(float(d.qpos[0])-x0)/STEP+.20*up+.14*match+.35*pairs
        reward-=.4*abs(lv[0]-.30)+.7*abs(lv[1])+1.3*abs(d.qpos[1]-self.center)+.35*abs(yaw(e))+.14*min(nf/40,3)+.05*np.mean(f[:,1])+.03*np.mean(self.ctrl.prev**2)
        lb,ub=e.envelope.bounds(d);edge=max(abs(lb[1]),abs(ub[1]));reward-=3.*max(0.,edge-.72)**2/.08**2
        goal=(.55,.85,.90)[self.stage];reached=progress>=goal and self.ctrl.step_pairs>=4 and abs(d.qpos[1]-self.center)<.18 and up>.90
        # stage2 additionally entire rear body clears original rotated third strip.
        if self.stage==2:
            gid=int(e.terrain_ids[2]);R=d.geom_xmat[gid].reshape(3,3);xmax=float(d.geom_xpos[gid,0]+abs(R[0])@e.model.geom_size[gid]);reached &= lb[0]>=xmax
        if st=='RUNNING':
            if reached:st='SUCCESS'
            elif self.steps>=HORIZON:st='TIMEOUT'
        reward+=25 if st=='SUCCESS' else -40 if st in RISK else 0.
        self.ret+=reward;self.sums+=np.array([np.mean(f[:,1]),nf,np.mean(f[:,3]),match,abs(d.qpos[1]-self.center)])
        info=dict(seed=self.seed,stage=self.stage,terrain=e.mode,onset=True,status=st,success=st=='SUCCESS',steps=self.steps,native_substeps=e.substeps-self.start_sub,total_native_substeps=e.substeps,progress_m=progress,max_progress_m=self.best,final_xy=d.qpos[:2].tolist(),initial_xy=self.start_xy.tolist(),unloads=self.ctrl.unloads,recontacts=self.ctrl.recontacts,step_pairs=self.ctrl.step_pairs,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,mass_scale=self.mass,friction_scale=self.friction,return_=float(self.ret),mean_slip_m_s=float(self.sums[0]/self.steps),mean_nonfoot_N=float(self.sums[1]/self.steps),mean_clearance_m=float(self.sums[2]/self.steps),phase_contact_match=float(self.sums[3]/self.steps),mean_lateral_error_m=float(self.sums[4]/self.steps))
        return o,float(reward),st not in ('RUNNING','TIMEOUT'),st=='TIMEOUT',info
def export(model,p):
    import torch
    ls=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    np.savez_compressed(p,**{f'{k}{i}':getattr(l,a).detach().cpu().numpy() for i,l in enumerate(ls) for k,a in [('w','weight'),('b','bias')]})
def load_actor(p):
    with np.load(p,allow_pickle=False) as z:ls=[(z[f'w{i}'].copy(),z[f'b{i}'].copy()) for i in range(3)]
    if [(w.shape,b.shape) for w,b in ls]!=[((64,DIM),(64,)),((64,64),(64,)),((12,64),(12,))] or any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in ls):raise ValueError('invalid v20 actor')
    def f(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(DIM,) or not np.isfinite(x).all():raise ValueError('invalid direct gait input')
        for i,(w,b) in enumerate(ls):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1,1)
    return f
def evaluate(cache,path,seeds,stage,actor=None,trace=True):
    env=Env(cache,path);rows=[]
    for s in seeds:
        o=env.begin(s,stage)
        if o is None:
            e=env.e;rows.append(dict(seed=s,stage=stage,terrain=e.mode,onset=False,status=env.onset,success=False,progress_m=0.,step_pairs=0,mass_scale=env.mass,friction_scale=env.friction,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,total_native_substeps=e.substeps));continue
        tr=[]
        while True:
            a=np.zeros(12,np.float32) if actor is None else actor(o);o,r,t,u,info=env.step(a)
            if trace and (env.steps%5==0 or t or u):
                e=env.e;f,_=e.foot_info();tr.append([env.steps,*e.data.qpos[:3].tolist(),*e.data.qvel[:2].tolist(),yaw(e),float(e.data.xmat[e.base,8]),e.max_edge,*e.data.geom_xpos[e.foot_ids].ravel().tolist(),*f[:,0].tolist()])
            if t or u:break
        rows.append({**info,'trace_10Hz':tr})
    env.close();return rows
def metric(rows):
    return dict(n=len(rows),onset=sum(r['onset'] for r in rows),success=sum(r['success'] for r in rows),risk=sum(r['status'] in RISK for r in rows),pairs=sum(r['step_pairs'] for r in rows),mean_progress_m=float(np.mean([r['progress_m'] for r in rows])),statuses={k:sum(r['status']==k for r in rows) for k in sorted({r['status'] for r in rows})})
def advancement(rows,stage):
    # Independent development only: successful locomotion or repeatable
    # meaningful progression and at least four true unload/recontact advances.
    # Not a safety qualification or route gate.
    m=metric(rows);return m['risk']<=2 and (m['success']>=2 or sum(r['progress_m']>=(.25 if stage==0 else .40) and r['step_pairs']>=4 and r['status'] not in RISK for r in rows)>=3)
def run(cache,path,out,workers,stage_steps):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    rep=dict(scope='direct low-layer joint targets around analytic Cartesian phase IK, isolated supported stage tasks; not normal route. Native contact and terrain-ray only, no gait actor action',seeds=SEEDS,stage_steps=stage_steps,stages=[],episodes=[],curve=[])
    def save():
        with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
    vec=SubprocVecEnv([lambda rank=i:Env(cache,path,rank,workers) for i in range(workers)],start_method='fork')
    model=PPO('MlpPolicy',vec,n_steps=512,batch_size=128,n_epochs=4,learning_rate=.0003,gamma=.99,gae_lambda=.95,policy_kwargs=dict(net_arch=[64,64],log_std_init=-1.25),seed=202020,device='cpu',verbose=0)
    with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
    class Log(BaseCallback):
        stage=0
        def _on_step(self):
            for d,i in zip(self.locals['dones'],self.locals['infos']):
                if d:rep['episodes'].append({k:v for k,v in i.items() if k not in ('terminal_observation','TimeLimit.truncated')})
            return True
        def _on_rollout_end(self):
            q=dict(stage=self.stage,steps=self.num_timesteps,mean_reward=float(np.mean(self.model.rollout_buffer.rewards)),episodes=len(rep['episodes']));rep['curve'].append(q);print(q,flush=True)
    cb=Log()
    for stage in range(3):
        base=evaluate(cache,path,SEEDS['development'][stage],stage,None,False);print('dev baseline',stage,metric(base),flush=True)
        vec.set_attr('stage',stage);cb.stage=stage;model._last_obs=None
        model.learn(total_timesteps=stage_steps,reset_num_timesteps=stage==0,callback=cb)
        p=out/f'actor_stage{stage}.npz';export(model,p);actor=load_actor(p);o=model._last_obs[0];np.testing.assert_allclose(actor(o),model.predict(o,deterministic=True)[0],rtol=1e-4,atol=1e-5)
        rows=evaluate(cache,path,SEEDS['development'][stage],stage,actor,False);passed=advancement(rows,stage)
        q=dict(stage=stage,steps=int(model.num_timesteps),development_baseline=base,development_learned=rows,development_gate=passed);rep['stages'].append(q);save();print('dev learned',stage,metric(rows),'advance',passed,flush=True)
        if not passed and stage<2:break
    rep['prefix_failures']=vec.get_attr('prefix_failures');vec.close();rep['steps']=int(model.num_timesteps)
    # Frozen final learned checkpoint tested on all difficulty domains even if
    # curriculum stopped (untrained-domain generalization explicitly labeled).
    actor=load_actor(out/f"actor_stage{rep['stages'][-1]['stage']}.npz")
    for split in ('validation','test'):
        rep[split]={}
        for stage in range(3):
            q={}
            for arm,pred in [('analytic',None),('learned',actor)]:
                rows=evaluate(cache,path,SEEDS[split][stage],stage,pred);q[arm]=dict(summary=metric(rows),trials=rows);print(split,stage,arm,q[arm]['summary'],flush=True)
            q['gate']=q['learned']['summary']['success']>q['analytic']['summary']['success'] and all(sum(r['status']==k and r['terrain']==m for r in q['learned']['trials'])<=sum(r['status']==k and r['terrain']==m for r in q['analytic']['trials']) for k in RISK for m in ('fixed','irregular'))
            rep[split][str(stage)]=q;save()
    rep['qualified']=len(rep['stages'])==3 and all(rep[s]['2']['gate'] for s in ('validation','test'));rep['route_promotion']=False;save()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--stage-steps',type=int,default=9216);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,a.workers,a.stage_steps)
