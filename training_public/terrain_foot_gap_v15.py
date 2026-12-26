# SPDX-License-Identifier: Apache-2.0
"""Native first-gap contact-conditioned Cartesian foot residual around frozen gait."""
import argparse,fcntl,json,math
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from benchmark.fetch_assets import ROOT,ensure_assets
from benchmark.physics_benchmark import DEFAULT,DECIMATION,STEP
from training_public.rough_reference_v04 import fetch_reference,C as RC
from training_public.terrain_contact_v04 import ContactProbe,LEGS
from training_public.terrain_footspace_v04 import damped_map
from training_public.terrain_v02 import RAY_DOWN,RAY_GROUP
from training_public.terrain_turn_route_v11 import CollisionStop
from training_public.terrain_motion_model_v11 import advance,load_model,yaw,rot,wrap
from training_public import terrain_origin_gap_v13 as v13
from training_public import terrain_lateral_entry_v14 as v14
PARAM=dict(v14.CANDIDATES[2]);DIM=89
LIMIT=np.array([.035,.020,.055])
SEEDS={'train':list(range(16000,16030)), 'validation':list(range(16040,16048)), 'test':list(range(16060,16072))}
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
MAX_STEPS=320
class FootProbe(v13.StrictProbe):
    def __init__(self,cache,mode,path):
        super().__init__(cache,mode,path);self.probe=ContactProbe(self);self.feet=list(self.probe.foot_ids);self.jac=np.zeros((3,self.model.nv));self.hit=np.array([-1],np.int32)
        self.res=np.zeros(12,np.float32);self.active=False;self.last_delta=np.zeros(12)
    def reset_episode(self,seed):
        self.mode='fixed' if seed%2==0 else 'irregular';self.randomize=self.mode!='fixed'
        self.reset(seed=seed);self.substeps=0;self.max_edge=0.;self.peak_force=0.;self.crossed=False;self.cross_stable=0;self.res[:]=0;self.active=False;self.last_delta[:]=0
    def rays(self):
        d,m=self.data,self.model;psi=yaw(self);ahead=np.array([math.cos(psi),math.sin(psi),0.])*.075
        clear=[];rise=[]
        for gid in self.feet:
            q=d.geom_xpos[gid].copy();origin=q.copy();origin[2]+=.35
            a=mujoco.mj_ray(m,d,origin,RAY_DOWN,RAY_GROUP,True,-1,self.hit);b=mujoco.mj_ray(m,d,origin+ahead,RAY_DOWN,RAY_GROUP,True,-1,self.hit)
            clear.append(-.20 if a<0 else q[2]-m.geom_size[gid,0]-(origin[2]-a))
            rise.append(0. if min(a,b)<0 else a-b)
        return np.asarray(clear),np.asarray(rise)
    def sense(self):
        self.load,self.slip,self.nonfoot,_=self.probe.sample();self.snag=self.probe.leg_nonfoot.copy();self.clear,self.rise=self.rays()
    def state(self):
        self.sense();o,R,v=self.proprio();d=self.data;a,b=self.envelope.bounds(d);psi=yaw(self)
        # local 45D proprio + velocity, pose, measured collision-envelope,
        # per-foot load/slip/nonfoot/clearance/ahead rise and previous action.
        q=np.r_[o,v[3:6],d.qvel[:2],d.qpos[2],np.sin(psi),np.cos(psi),(v14.CENTER-d.qpos[1])*4.,a[1],b[1],
                self.load/30.,self.slip,self.snag/30.,self.clear/.13,self.rise/.13,self.res,d.qpos[0]/2.]
        assert q.shape==(DIM,) and np.isfinite(q).all()
        return np.clip(q,-10,10).astype(np.float32)
    def joint_delta(self):
        d,m=self.data,self.model;psi=yaw(self);R=np.eye(3);R[:2,:2]=rot(psi);out=np.zeros(12)
        for i,gid in enumerate(self.feet):
            body=int(m.geom_bodyid[gid]);mujoco.mj_jac(m,d,self.jac,None,d.geom_xpos[gid],body)
            gate=.30 if self.load[i]>5 else 1.
            if self.snag[i]>5:gate=max(gate,.6)
            delta=R@(self.res[3*i:3*i+3]*LIMIT*gate)
            out[3*i:3*i+3]=damped_map(self.jac[:,self.va[3*i:3*i+3]],delta)
        return out
    def advance(self):
        if not self.active:return super().advance()
        m,d=self.model,self.data;raw=self.reference_action(self.reference_observation())
        self.reference_last=raw.astype(np.float32).copy();mapped=np.zeros(12);mapped[self.perm]=raw;self.last=mapped.copy()
        self.last_delta=self.joint_delta()
        target=np.clip(DEFAULT+RC['action_scale_rad']*mapped+self.last_delta,self.lo_lim,self.hi_lim)
        for _ in range(DECIMATION):
            v=d.qvel[self.va];tau=25*(target-d.qpos[self.qa])-.5*v;eff=RC['actuator_effort_limit_Nm'];lim=RC['actuator_velocity_limit_rad_s']
            lo=np.clip(-eff*(1+v/lim),-eff,0.);hi=np.clip(eff*(1-v/lim),0.,eff)
            d.ctrl[self.aids]=np.clip(np.clip(tau,lo,hi),m.actuator_ctrlrange[self.aids,0],m.actuator_ctrlrange[self.aids,1])
            mujoco.mj_step(m,d);self.substeps+=1;mujoco.mj_kinematics(m,d)
            a,b=self.envelope.bounds(d);edge=max(abs(a[1]),abs(b[1]));self.max_edge=max(self.max_edge,float(edge))
            for i,c in enumerate(d.contact[:d.ncon]):
                a1,b1=int(c.geom1),int(c.geom2)
                if (a1 in self.obs_ids)^(b1 in self.obs_ids):
                    q=b1 if a1 in self.obs_ids else a1
                    if m.geom_bodyid[q]!=0:
                        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);self.peak_force=max(self.peak_force,float(f[0]))
                        if f[0]>1.:raise CollisionStop
            if edge>.8:raise v13.old.Stop('BODY_CLEARANCE_EXIT')
        self.t+=1;up=float(d.xmat[self.base,8])
        if up<.55 or d.qpos[2]<.19:raise v13.old.Stop('FALL')
        if d.qpos[0]>=v13.TARGET_X:self.crossed=True
        good=self.crossed and d.qpos[0]>=v13.TARGET_X and np.linalg.norm(d.qvel[:2])<.12 and abs(wrap(yaw(self)))<.20 and up>.92
        self.cross_stable=self.cross_stable+1 if good else 0
        if self.cross_stable>=15:raise v13.Crossed
def prefix(e,predict,seed):
    e.reset_episode(seed)
    try:
        advance(e,[.15,0,0],30);last=np.array([.15,0.,0.])
        for _ in range(90):
            if v14.entrance(e):return 'HANDOFF',last
            if e.data.qpos[0]>.81:return 'ENTRANCE_MISS',last
            wanted=v14.desired(e,PARAM,False);last=v14.command(e,wanted,PARAM,predict,last);advance(e,last,10)
        return 'ENTRANCE_TIMEOUT',last
    except CollisionStop:return 'CONTACT',e.cmd.copy()
    except v13.old.Stop as ex:return str(ex),e.cmd.copy()
def snapshot(e,last):
    s=np.empty(mujoco.mj_stateSize(e.model,STATE));mujoco.mj_getState(e.model,e.data,s,STATE)
    return (s,e.reference_last.copy(),e.last.copy(),e.t,e.substeps,e.max_edge,e.peak_force,last.copy())
def restore(e,seed,snap):
    e.reset_episode(seed);s,ref,last,t,sub,edge,peak,cmd=snap
    mujoco.mj_setState(e.model,e.data,s,STATE);mujoco.mj_forward(e.model,e.data)
    e.reference_last=ref.copy();e.last=last.copy();e.t=t;e.substeps=sub;e.max_edge=edge;e.peak_force=peak;e.cmd=cmd.copy();return cmd.copy()
def heuristic(e):
    a=np.zeros((4,3),np.float32)
    # Swing foot lift ahead of a measured rise/low clearance, plus inward lateral step.
    for i in range(4):
        if e.load[i]<5:
            a[i,2]=np.clip(1.4*e.rise[i]/.055+.5*max(0.,.022-e.clear[i])/.055,0.,.8)
            a[i,1]=np.clip(6.*(v14.CENTER-e.data.qpos[1])-1.2*e.data.qvel[1],-.6,.6)
        if e.snag[i]>5:a[i,2]=max(a[i,2],.7)
    return a.ravel()
class Env(gym.Env):
    def __init__(self,cache,path,w,rank=0,workers=1):
        super().__init__();self.predict=load_model(w);self.rng=np.random.default_rng(160000+rank);self.pool=SEEDS['train'][rank::workers];self.snaps={};self.bad={}
        with (Path(cache)/'.origin_gap_v13_model.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);self.e=FootProbe(cache,'fixed',path)
        self.action_space=spaces.Box(-1.,1.,(12,),np.float32);self.observation_space=spaces.Box(-10.,10.,(DIM,),np.float32)
    def begin(self,seed,last):
        e=self.e;e.active=True;e.res[:]=0;self.seed=seed;self.last=last;self.steps=0;self.best=float(e.data.qpos[0]);self.stuck=0;self.ret=0.;self.sums=np.zeros(5);self.start_x=self.best;self.start_sub=e.substeps;self.start_xy=e.data.qpos[:2].tolist();self.start_yaw=yaw(e)
        return e.state()
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        # Train only: regenerate or restore genuine native handoff snapshot from
        # exact layout seed and integration state. Never called like this in eval.
        for _ in range(100):
            valid=[s for s in self.pool if s not in self.bad];s=int(self.rng.choice(valid))
            if s in self.snaps:last=restore(self.e,s,self.snaps[s])
            else:
                status,last=prefix(self.e,self.predict,s)
                if status!='HANDOFF':self.bad[s]=status;continue
                self.snaps[s]=snapshot(self.e,last)
            return self.begin(s,last),{}
        raise RuntimeError('no supported training handoff')
    def step(self,a):
        e=self.e;d=e.data;x0=float(d.qpos[0]);previous=e.res.copy();e.res=.65*e.res+.35*np.clip(a,-1,1)
        if self.steps%10==0:self.last=v14.command(e,v14.desired(e,PARAM,True),PARAM,self.predict,self.last)
        e.cmd=self.last.copy();status='RUNNING';self.steps+=1
        try:e.advance()
        except v13.Crossed:status='SUCCESS'
        except CollisionStop:status='CONTACT'
        except v13.old.Stop as ex:status=str(ex)
        if d.qpos[0]>self.best+.015:self.best=float(d.qpos[0]);self.stuck=0
        else:self.stuck+=1
        if status=='RUNNING':
            if self.stuck>=250 and not e.crossed:status='STALL'
            elif self.steps>=MAX_STEPS:status='TIMEOUT'
        o=e.state();lo,hi=e.envelope.bounds(d);edge=max(abs(lo[1]),abs(hi[1]));up=float(d.xmat[e.base,8]);lat=abs(float(d.qpos[1])-v14.CENTER)
        reward=2.5*(float(d.qpos[0])-x0)/STEP+.10*up-.8*lat-2.5*max(0.,edge-.70)**2/.10**2
        reward-=.18*abs(d.qvel[1])+.08*float(np.mean(e.slip))+.15*min(e.nonfoot/40,3)+.08*np.mean(e.res**2)+.04*np.mean((e.res-previous)**2)
        reward+=40 if status=='SUCCESS' else -50 if status in v14.RISK else -10 if status in ('STALL','TIMEOUT') else 0
        self.ret+=reward;self.sums+=np.array([np.mean(e.slip),e.nonfoot,np.mean(e.clear),np.mean(np.abs(e.last_delta)),lat])
        info=dict(seed=self.seed,terrain=e.mode,status=status,success=status=='SUCCESS',passed_x=bool(e.crossed),handoff=True,start_xy=self.start_xy,start_yaw_rad=self.start_yaw,final_xy=d.qpos[:2].tolist(),steps=self.steps,native_substeps=e.substeps-self.start_sub,total_native_substeps=e.substeps,peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force,return_=float(self.ret),mean_slip_m_s=float(self.sums[0]/self.steps),mean_nonfoot_N=float(self.sums[1]/self.steps),mean_clearance_m=float(self.sums[2]/self.steps),mean_joint_delta_rad=float(self.sums[3]/self.steps),mean_lateral_error_m=float(self.sums[4]/self.steps))
        return o,float(reward),status not in ('RUNNING','TIMEOUT'),status=='TIMEOUT',info
def export(model,path):
    import torch
    layers=[l for l in model.policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[model.policy.action_net]
    np.savez_compressed(path,**{f'{k}{i}':getattr(l,a).detach().cpu().numpy() for i,l in enumerate(layers) for k,a in [('w','weight'),('b','bias')]})
def load(path):
    with np.load(path,allow_pickle=False) as z:layers=[(z[f'w{i}'].copy(),z[f'b{i}'].copy()) for i in range(3)]
    if [(w.shape,b.shape) for w,b in layers]!=[((64,DIM),(64,)),((64,64),(64,)),((12,64),(12,))] or any(not(np.isfinite(w).all() and np.isfinite(b).all()) for w,b in layers):raise ValueError('invalid actor')
    def pred(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(DIM,) or not np.isfinite(x).all():return np.zeros(12,np.float32)
        for i,(w,b) in enumerate(layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return np.clip(x,-1.,1.)
    return pred
def evaluate(cache,path,w,seeds,actor,arm):
    env=Env(cache,path,w);rows=[]
    for s in seeds:
        st,last=prefix(env.e,env.predict,s)
        if st!='HANDOFF':
            e=env.e;rows.append(dict(seed=s,terrain=e.mode,status=st,success=False,passed_x=False,handoff=False,total_native_substeps=e.substeps,final_xy=e.data.qpos[:2].tolist(),peak_body_edge_m=e.max_edge,peak_obstacle_force_N=e.peak_force));continue
        o=env.begin(s,last);trace=[]
        while True:
            a=np.zeros(12,np.float32) if arm=='frozen' else heuristic(env.e) if arm=='heuristic' else actor(o)
            o,r,t,u,info=env.step(a)
            if env.steps%5==0 or t or u:trace.append([env.steps,*env.e.data.qpos[:3].tolist(),*env.e.data.qvel[:2].tolist(),yaw(env.e),float(env.e.data.xmat[env.e.base,8]),env.e.max_edge,float(env.e.nonfoot)])
            if t or u:break
        rows.append({**info,'trace_10Hz':trace})
    env.close();return rows
def metrics(rows):
    def f(r):return dict(n=len(r),handoff=sum(q['handoff'] for q in r),success=sum(q['success'] for q in r),passed_x=sum(q['passed_x'] for q in r),statuses={k:sum(q['status']==k for q in r) for k in sorted({q['status'] for q in r})})
    return {'all':f(rows),**{m:f([r for r in rows if r['terrain']==m]) for m in ('fixed','irregular')}}
def gate(a,b):
    return a['all']['success']>b['all']['success'] and all(a[m]['success']>=b[m]['success'] and all(a[m]['statuses'].get(k,0)<=b[m]['statuses'].get(k,0) for k in v14.RISK) for m in ('fixed','irregular'))
def run(cache,path,out,workers,steps):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    with np.load(ROOT/'models/terrain_motion_model_v11.npz',allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    curve=[];episodes=[]
    class Log(BaseCallback):
        def _on_step(self):
            for d,i in zip(self.locals['dones'],self.locals['infos']):
                if d:episodes.append({k:v for k,v in i.items() if k not in ('terminal_observation','TimeLimit.truncated')})
            return True
        def _on_rollout_end(self):
            q=dict(steps=self.num_timesteps,mean_reward=float(np.mean(self.model.rollout_buffer.rewards)),episodes=len(episodes),successes=sum(i['success'] for i in episodes));curve.append(q);print(q,flush=True)
            export(self.model,out/'interim.npz')
            (out/'training.json').write_text(json.dumps(dict(curve=curve,episodes=episodes)))
    vec=SubprocVecEnv([lambda rank=i:Env(cache,path,w,rank,workers) for i in range(workers)],start_method='fork')
    model=PPO('MlpPolicy',vec,n_steps=512,batch_size=128,n_epochs=4,learning_rate=.00025,gamma=.995,gae_lambda=.95,policy_kwargs=dict(net_arch=[64,64],log_std_init=-1.5),seed=16015,device='cpu',verbose=0)
    with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
    model.learn(total_timesteps=steps,callback=Log());export(model,out/'actor.npz');actor=load(out/'actor.npz')
    o=model._last_obs[0];np.testing.assert_allclose(actor(o),model.predict(o,deterministic=True)[0],rtol=1e-4,atol=1e-5)
    snapshots=vec.get_attr('snaps');bad=vec.get_attr('bad');vec.close()
    rep=dict(scope='native normal-start accepted v14 handoff then low-layer residual; frozen reference and same high-level commands; training snapshot resets only, evaluation continuous; no full route',seeds=SEEDS,steps=int(model.num_timesteps),curve=curve,episodes=episodes,train_snapshot_seeds=[list(x) for x in snapshots],train_failed_prefixes=bad,params=PARAM,foot_limits_m=LIMIT.tolist(),obs_dim=DIM)
    for split in ('validation','test'):
        rep[split]={}
        for arm in ('frozen','heuristic','learned'):
            rows=evaluate(cache,path,w,SEEDS[split],actor,arm);q=dict(summary=metrics(rows),trials=rows);rep[split][arm]=q;print(split,arm,q['summary'],flush=True)
            (out/'report.json').write_text(json.dumps(rep))
        rep[split+'_gate']=all(gate(rep[split]['learned']['summary'],rep[split][arm]['summary']) for arm in ('frozen','heuristic'))
        (out/'report.json').write_text(json.dumps(rep))
    rep['qualified']=rep['validation_gate'] and rep['test_gate'];rep['route_promotion']=False;(out/'report.json').write_text(json.dumps(rep))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'.asset_cache');p.add_argument('--reference-cache',type=Path,default=ROOT/'.asset_cache/rough_reference_v04');p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--steps',type=int,default=18432);a=p.parse_args();run(ensure_assets(a.cache),fetch_reference(a.reference_cache),a.output,a.workers,a.steps)
