# SPDX-License-Identifier: Apache-2.0
"""Separate direct joint-target BC initialization + native PPO curriculum.
Actual frozen reference labels only during BC; learned actor has no ONNX
inference path. Every 2ms numeric/force/warning audit in all native trials.
"""
import argparse,fcntl,gzip,json
from pathlib import Path
import numpy as np
import mujoco,gymnasium as gym,torch
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_motion_model_v11 import yaw,rot
from training_public import terrain_direct_gait_v20 as v
DIM=256;ACT=12;SCALE=np.array([.55,.9,1.2]*4)
SEEDS={'train':[list(range(205000+i*100,205060+i*100)) for i in range(3)],
       'bc':list(range(204000,204020)),
       'development':[list(range(206000+i*100,206006+i*100)) for i in range(3)],
       'validation':[list(range(207000+i*100,207008+i*100)) for i in range(3)],
       'test':[list(range(208000+i*100,208012+i*100)) for i in range(3)]}
class AuditProbe(v.DirectProbe):
    kp=25.;kd=.5
    def prepare(self,seed,stage):
        self.max_normal=0.;self.warning_count=0;self.audited_substeps=0
        return super().prepare(seed,stage)
    def motor(self,target):
        m,d=self.model,self.data
        for _ in range(DECIMATION):
            before=np.asarray(d.warning.number).copy()
            vv=d.qvel[self.va];tau=self.kp*(target-d.qpos[self.qa])-self.kd*vv;eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
            lo=np.clip(-eff*(1+vv/lim),-eff,0.);hi=np.clip(eff*(1-vv/lim),0.,eff)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            if not np.isfinite(d.ctrl).all():return 'NUMERICAL'
            mujoco.mj_step(m,d);self.substeps+=1;self.audited_substeps+=1;mujoco.mj_kinematics(m,d)
            after=np.asarray(d.warning.number);self.warning_count+=int(np.maximum(after-before,0).sum())
            if self.warning_count or not np.isfinite(np.r_[d.qpos,d.qvel,d.qacc]).all():return 'NUMERICAL'
            a,b=self.envelope.bounds(d);edge=max(abs(a[1]),abs(b[1]));self.max_edge=max(self.max_edge,float(edge))
            total=0.;contact=False
            for i,c in enumerate(d.contact[:d.ncon]):
                f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
                if not np.isfinite(f).all():return 'NUMERICAL'
                total+=abs(float(f[0]));a1,b1=int(c.geom1),int(c.geom2)
                if (a1 in self.obs_ids)^(b1 in self.obs_ids):
                    q=b1 if a1 in self.obs_ids else a1
                    if m.geom_bodyid[q]!=0:
                        self.peak_force=max(self.peak_force,float(f[0]));contact|=f[0]>1.
            self.max_normal=max(self.max_normal,total)
            if total>10000.:return 'NUMERICAL'
            if contact:return 'CONTACT'
            if edge>.8:return 'BODY_CLEARANCE_EXIT'
        self.t+=1
        if d.qpos[2]<.16 or d.xmat[self.base,8]<.55:return 'FALL'
        return 'RUNNING'
class DistilledController(v.DirectGaitController):
    def state(self):
        e=self.e;d=e.data;psi=yaw(e);w=np.array([.30,np.clip(2.2*(self.center-d.qpos[1])-.20*d.qvel[1],-.18,.18)])
        e.cmd=np.r_[rot(psi).T@w,np.clip(-2*psi,-.6,.6)]
        o=e.reference_observation();f,_=e.foot_info();p=v.phases(self.phase)
        x=np.r_[o,f[:,0]/40.,f[:,1],f[:,3]/.13,np.sin(2*np.pi*p),np.cos(2*np.pi*p),(self.center-d.qpos[1])*3.]
        assert x.shape==(DIM,) and np.isfinite(x).all()
        return np.clip(x,-10,10).astype(np.float32)
    def target(self,action=None):
        if not self.active:raise RuntimeError('start first')
        if action is None:action=np.zeros(12,np.float32) if self.actor is None else self.actor(self.state())
        self.prev=np.clip(np.asarray(action,np.float32),-1,1)
        q=np.clip(DEFAULT+SCALE*self.prev,self.e.lo_lim,self.e.hi_lim)
        effective=(q-DEFAULT)/RC['action_scale_rad'];self.e.last=effective.copy();self.e.reference_last=effective[self.e.perm].astype(np.float32)
        return q
def teacher_action(e):
    raw=e.reference_action(e.reference_observation());mapped=np.zeros(12);mapped[e.perm]=raw
    q=np.clip(DEFAULT+RC['action_scale_rad']*mapped,e.lo_lim,e.hi_lim)
    return np.clip((q-DEFAULT)/SCALE,-1,1).astype(np.float32)
class Env(v.Env):
    def __init__(self,cache,path,rank=0,workers=1):
        gym.Env.__init__(self);self.rank=rank;self.workers=workers;self.stage=0;self.rng=np.random.default_rng(205020+rank);self.prefix_failures=[]
        with (Path(cache)/'.v13_gap_build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);self.e=AuditProbe(cache,'fixed',path)
        self.action_space=spaces.Box(-1,1,(ACT,),np.float32);self.observation_space=spaces.Box(-10,10,(DIM,),np.float32)
    def begin(self,seed,stage):
        e=self.e;st,center,mass,friction,raised=e.prepare(seed,stage);self.seed=seed;self.stage=stage;self.center=center;self.mass=mass;self.friction=friction;self.raised=raised;self.onset=st;self.start_sub=e.substeps
        self.ctrl=DistilledController(e,table=e.table,center=center)
        if st!='SUPPORT':return None
        assert self.ctrl.start();self.start_xy=e.data.qpos[:2].copy();self.steps=0;self.ret=0.;self.best=0.;self.sums=np.zeros(5);self.previous_pairs=0
        return self.ctrl.state()
    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        for _ in range(100):
            s=int(self.rng.choice(SEEDS['train'][self.stage][self.rank::self.workers]));o=self.begin(s,self.stage)
            if o is not None:return o,{}
            self.prefix_failures.append([self.stage,s,self.onset])
        raise RuntimeError('no support onset')
    def step(self,a):
        o,r,t,u,i=super().step(a)
        if i['status']=='NUMERICAL':o=np.zeros(DIM,np.float32)
        i.update(max_normal_force_N=self.e.max_normal,warning_count=self.e.warning_count,audited_native_substeps=self.e.audited_substeps)
        return o,r,t,u,i
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(DIM,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,ACT))
    def forward(self,x):return self.net(x)
def export_net(n,path):
    ls=[l for l in n.net if isinstance(l,torch.nn.Linear)];np.savez_compressed(path,**{f'{k}{i}':getattr(l,a).detach().cpu().numpy() for i,l in enumerate(ls) for k,a in [('w','weight'),('b','bias')]})
def export(model,p):
    ls=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    np.savez_compressed(p,**{f'{k}{i}':getattr(l,a).detach().cpu().numpy() for i,l in enumerate(ls) for k,a in [('w','weight'),('b','bias')]})
def load_actor(p):
    with np.load(p,allow_pickle=False) as z:ls=[(z[f'w{i}'].copy(),z[f'b{i}'].copy()) for i in range(3)]
    if [(w.shape,b.shape) for w,b in ls]!=[((128,DIM),(128,)),((128,128),(128,)),((12,128),(12,))] or any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in ls):raise ValueError('invalid distilled actor')
    def f(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(DIM,) or not np.isfinite(x).all():raise ValueError('invalid live state')
        for i,(w,b) in enumerate(ls):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1,1)
    return f
def evaluate(cache,path,seeds,stage,actor,teach=False,collect=False,trace=True):
    env=Env(cache,path);rows=[];labels=[]
    for s in seeds:
        o=env.begin(s,stage)
        if o is None:
            e=env.e;rows.append(dict(seed=s,stage=stage,terrain=e.mode,onset=False,status=env.onset,success=False,progress_m=0.,step_pairs=0,mass_scale=env.mass,friction_scale=env.friction,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,total_native_substeps=e.substeps,max_normal_force_N=e.max_normal,warning_count=e.warning_count,audited_native_substeps=e.audited_substeps));continue
        tr=[]
        while True:
            a=teacher_action(env.e) if teach else actor(o)
            if collect:labels.append((s,o.copy(),a.copy()))
            o,r,t,u,info=env.step(a)
            if trace and (env.steps%5==0 or t or u):
                e=env.e;f,_=e.foot_info();tr.append([env.steps,*e.data.qpos[:3].tolist(),*e.data.qvel[:2].tolist(),yaw(e),float(e.data.xmat[e.base,8]),e.max_edge,e.max_normal,*e.data.geom_xpos[e.foot_ids].ravel().tolist(),*f[:,0].tolist()])
            if t or u:break
        rows.append({**info,'trace_10Hz':tr})
    env.close();return rows,labels
def fit(labels,out):
    torch.manual_seed(202021);torch.set_num_threads(1);rng=np.random.default_rng(202021)
    x=np.asarray([r[1] for r in labels],np.float32);y=np.asarray([r[2] for r in labels],np.float32)
    X=torch.from_numpy(x);Y=torch.from_numpy(y);n=Net();op=torch.optim.AdamW(n.parameters(),lr=.001,weight_decay=.0001);curve=[]
    for i in range(1800):
        ix=rng.integers(len(x),size=128);loss=torch.nn.functional.smooth_l1_loss(n(X[ix]),Y[ix],beta=.10);op.zero_grad();loss.backward();op.step()
        if i%100==0 or i==1799:curve.append([i+1,float(loss.detach())])
    export_net(n,out/'bc_actor.npz')
    # Labels are measured teacher native trajectories; compressed potentially
    # large, preserve per-seed SHA instead of publishing entire tensor.
    import hashlib
    hashes={str(s):hashlib.sha256(x[np.array([r[0] for r in labels])==s].tobytes()+y[np.array([r[0] for r in labels])==s].tobytes()).hexdigest() for s in sorted({r[0] for r in labels})}
    return n,curve,hashes
def run(cache,path,out,workers,stage_steps):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    teacher,labels=evaluate(cache,path,SEEDS['bc'],0,None,teach=True,collect=True,trace=False);print('BC teacher',v.metric(teacher),len(labels),flush=True)
    if len(labels)<500:raise RuntimeError('insufficient measured teacher labels')
    n,bc_curve,hashes=fit(labels,out);rep=dict(scope='direct absolute joint target BC from actual reference rollouts then native PPO phase/contact curriculum; no ONNX action at learned inference; exact 2ms force/warning audit; isolated not routes',seeds=SEEDS,BC=dict(labels=len(labels),teacher=teacher,updates=1800,curve=bc_curve,per_seed_hashes=hashes),stages=[],curve=[],episodes=[])
    def save():
        with gzip.open(out/'report.json.gz','wt') as f:json.dump(rep,f)
    vec=SubprocVecEnv([lambda rank=i:Env(cache,path,rank,workers) for i in range(workers)],start_method='fork')
    model=PPO('MlpPolicy',vec,n_steps=512,batch_size=128,n_epochs=3,learning_rate=.00015,gamma=.99,gae_lambda=.95,policy_kwargs=dict(net_arch=[128,128],log_std_init=-2.1),seed=202021,device='cpu',verbose=0)
    src=[l for l in n.net if isinstance(l,torch.nn.Linear)];dst=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    with torch.no_grad():
        for a,b in zip(src,dst):b.weight.copy_(a.weight);b.bias.copy_(a.bias)
    class Log(BaseCallback):
        stage=0
        def _on_step(self):
            for d,i in zip(self.locals['dones'],self.locals['infos']):
                if d:rep['episodes'].append({k:v for k,v in i.items() if k not in ('terminal_observation','TimeLimit.truncated')})
            return True
        def _on_rollout_end(self):
            q=dict(stage=self.stage,steps=self.num_timesteps,mean_reward=float(np.mean(self.model.rollout_buffer.rewards)),episodes=len(rep['episodes']));rep['curve'].append(q);print(q,flush=True)
    cb=Log();selected=out/'bc_actor.npz'
    for stage in range(3):
        before,_=evaluate(cache,path,SEEDS['development'][stage],stage,load_actor(selected),trace=False);print('before',stage,v.metric(before),flush=True)
        vec.set_attr('stage',stage);cb.stage=stage;model._last_obs=None
        model.learn(total_timesteps=stage_steps,reset_num_timesteps=stage==0,callback=cb)
        p=out/f'actor_stage{stage}.npz';export(model,p);pred=load_actor(p);o=model._last_obs[0];np.testing.assert_allclose(pred(o),model.predict(o,deterministic=True)[0],atol=1e-5,rtol=1e-4)
        after,_=evaluate(cache,path,SEEDS['development'][stage],stage,pred,trace=False)
        def score(r):
            m=v.metric(r);return(m['success'],-m['risk'],m['pairs'],m['mean_progress_m'])
        choose=score(after)>score(before);selected=p if choose else selected
        rows=after if choose else before;passed=v.advancement(rows,stage)
        rep['stages'].append(dict(stage=stage,steps=int(model.num_timesteps),before=before,after=after,selected=selected.name,development_gate=passed));save();print('after',stage,v.metric(after),'selected',selected.name,'advance',passed,flush=True)
        # Train next stage from selected prior, not a known degraded policy mean.
        if not choose:
            with np.load(selected,allow_pickle=False) as z:
                with torch.no_grad():
                    for i,b in enumerate(dst):b.weight.copy_(torch.from_numpy(z[f'w{i}']));b.bias.copy_(torch.from_numpy(z[f'b{i}']))
        if not passed and stage<2:break
    rep['prefix_failures']=vec.get_attr('prefix_failures');vec.close();rep['steps']=int(model.num_timesteps);rep['selected']=selected.name
    (out/'selected.npz').write_bytes(selected.read_bytes())
    actor=load_actor(selected)
    for split in ('validation','test'):
        rep[split]={}
        for stage in range(3):
            q={}
            for arm,pred,teach in [('teacher',None,True),('BC',load_actor(out/'bc_actor.npz'),False),('learned',actor,False)]:
                rows,_=evaluate(cache,path,SEEDS[split][stage],stage,pred,teach=teach,trace=True);q[arm]=dict(summary=v.metric(rows),trials=rows);print(split,stage,arm,q[arm]['summary'],flush=True)
            q['gate']=all(q['learned']['summary']['success']>q[arm]['summary']['success'] and all(sum(r['status']==k and r['terrain']==m for r in q['learned']['trials'])<=sum(r['status']==k and r['terrain']==m for r in q[arm]['trials']) for k in v.RISK for m in ('fixed','irregular')) for arm in ('teacher','BC'))
            rep[split][str(stage)]=q;save()
    rep['qualified']=len(rep['stages'])==3 and all(rep[s]['2']['gate'] for s in ('validation','test'));rep['route_promotion']=False;save()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--stage-steps',type=int,default=9216);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,a.workers,a.stage_steps)
