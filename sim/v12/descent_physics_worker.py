# SPDX-License-Identifier: Apache-2.0
"""CPU MuJoCo 3.17 training worker; true state is reward/critic/reset data only."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

from sim.v9.runtime import V9Runtime
from sim.v9.task import load_task
from sim.v9.support_estimator import SupportEstimator
from sim.v12.motion_feasibility import pursuit,legal


ORDER=np.array([3,4,5,0,1,2,9,10,11,6,7,8])
HOME_SHIFT=np.array([-.1,0,0,.1,0,0]*2,np.float32)


class Worker:
    def reset(self):pass


class BatchPhysics:
    def __init__(self,args):
        self.args=args;self.task=load_task(args.task);self.rng=np.random.default_rng(args.seed)
        self.template=V9Runtime(self.task,Worker());self.template.reset()
        report=json.loads(args.pool.read_text())
        if report['scene_sha256']!=hashlib.sha256(self.task.scene.read_bytes()).hexdigest():
            raise ValueError('snapshot scene mismatch')
        with np.load(args.pool.with_suffix('.inputs.npz'),allow_pickle=False) as f:
            self.snapshots=f['physics_state'].copy();self.ticks=f['physics_ticks'].copy()
            self.memories=f['state'][self.ticks].copy();self.previous=f['observations'][self.ticks,33:45].copy()
        self.spec=mujoco.mjtState.mjSTATE_INTEGRATION
        valid=[]
        for i,vector in enumerate(self.snapshots):
            mujoco.mj_resetData(self.template.model,self.template.data)
            mujoco.mj_setState(self.template.model,self.template.data,vector,self.spec)
            mujoco.mj_forward(self.template.model,self.template.data)
            truth=self.template.truth();x,y,z=truth['xyz']
            if 2.2<x<3.1 and 8.7<y<9.45 and truth['upright']>.96:valid.append(i)
        if len(valid)<6:raise ValueError(f'too few stable descent reset snapshots: {len(valid)}')
        self.train_ids=[v for j,v in enumerate(valid) if j%5!=0]
        self.eval_ids=[v for j,v in enumerate(valid) if j%5==0]
        self.ids=self.eval_ids if args.evaluate else self.train_ids
        self.runtimes=[]
        for _ in range(args.num_envs):
            r=copy.copy(self.template);r.data=mujoco.MjData(r.model);r.previous_action=np.zeros(12,np.float32);r.last_target=r.last_target.copy()
            self.runtimes.append(r)
        self.phase=np.zeros((args.num_envs,2),np.float32);self.enabled=np.ones(args.num_envs,np.float32)
        angle=2*math.pi*.02/.6
        self.rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]],np.float32)
        self.initial=np.array([math.sin(angle),math.cos(angle)],np.float32)
        self.steps=np.zeros(args.num_envs,int);self.returns=np.zeros(args.num_envs)
        self.minimum=np.ones(args.num_envs);self.start_distance=np.zeros(args.num_envs)
        self.goal=np.asarray(self.task.route[6][:2]);self.commands=np.zeros((args.num_envs,3),np.float32)
        self.support=SupportEstimator(args.support)
        params=json.loads(args.slope_parameters.read_text())['best']['params']
        self.swing=np.zeros(12,np.float32);self.support_delta=np.zeros((4,12),np.float32)
        for leg,(push,flex,extend) in enumerate(zip(params['stance_push'],params['swing_flex'],params['stance_extend'])):
            self.support_delta[leg,3*leg+1]=1.35*push;self.support_delta[leg,3*leg+2]=extend+flex
            self.swing[3*leg+1]=-.35*push;self.swing[3*leg+2]=-flex
        self.total_steps=0
        for i in range(args.num_envs):self.reset_one(i)

    def reset_one(self,i):
        j=self.ids[i%len(self.ids)] if self.args.evaluate else int(self.rng.choice(self.ids))
        r=self.runtimes[i];mujoco.mj_resetData(r.model,r.data)
        mujoco.mj_setState(r.model,r.data,self.snapshots[j],self.spec)
        if not self.args.evaluate:r.data.qpos[r.base_qadr:r.base_qadr+2]+=self.rng.uniform(-.015,.015,2)
        mujoco.mj_forward(r.model,r.data);r.previous_action[:]=self.previous[j]
        self.phase[i]=self.memories[j,:2];self.enabled[i]=self.memories[j,3]
        self.steps[i]=0;self.returns[i]=0;self.minimum[i]=r.truth()['upright']
        self.start_distance[i]=np.linalg.norm(r.truth()['xyz'][:2]-self.goal)

    def observe(self):
        actor=[];critic=[]
        for i,r in enumerate(self.runtimes):
            truth=r.truth();p=r.proprioception()
            command,_,_=pursuit(truth,self.goal,.40)
            self.commands[i]=command
            moving=float(np.clip((np.abs(command).sum()-.09)/.01,0,1))
            phase=self.phase[i]*moving
            obs=np.concatenate((p['gyro'],p['gravity'],command,phase,
                                p['q_delta'][ORDER]-HOME_SHIFT,p['qd'][ORDER],
                                p['previous_action'][ORDER]-HOME_SHIFT/.35)).astype(np.float32)
            actor.append(obs);critic.append(np.r_[obs,truth['linear_velocity_world'],truth['xyz']].astype(np.float32))
        return np.asarray(actor),np.asarray(critic)

    def step(self,native_actions):
        rewards=[];dones=[];timeouts=[];episodes=[]
        for i,(r,native) in enumerate(zip(self.runtimes,native_actions)):
            old=r.truth();old_distance=float(np.linalg.norm(old['xyz'][:2]-self.goal));p=r.proprioception()
            official=(native+HOME_SHIFT/.35)[ORDER]
            public=np.r_[p['gyro']*.25,p['gravity'],np.zeros(3),p['q_delta'],p['qd']*.05,p['previous_action']]
            features=np.r_[public,self.phase[i]]
            stance=np.clip(.5+(np.maximum(0,(features[self.support_features()]-self.support.mean)/self.support.std
                                  @self.support.first_weight+self.support.first_bias)@self.support.last_weight+self.support.last_bias)/2,0,1)
            assistance=self.swing+stance@self.support_delta
            slope=float(np.clip((-p['gravity'][0]-.07)/.11,0,1));official=np.clip(official+slope*assistance,-1,1)
            last_action=r.previous_action.copy();warnings=sum(w.number for w in r.data.warning)
            r.step_action(official);truth=r.truth();warnings=sum(w.number for w in r.data.warning)-warnings
            moving=float(np.clip((np.abs(self.commands[i]).sum()-.09)/.01,0,1))
            phase=self.phase[i]*moving
            self.phase[i]=(phase@self.rotation+(1-self.enabled[i])*self.initial)*moving;self.enabled[i]=moving
            distance=float(np.linalg.norm(truth['xyz'][:2]-self.goal));velocity=r.base_linear_velocity_body()
            tracking=float(np.exp(-np.sum((velocity[:2]-self.commands[i,:2])**2)/.15))
            upright=float(truth['upright']);self.minimum[i]=min(self.minimum[i],upright);self.steps[i]+=1
            reward=6*(old_distance-distance)+.02*(tracking+.3*upright-8*max(0.,.96-upright)**2)
            reward-=.0001*float(np.sum((official-last_action)**2))
            failed=bool(upright<.70 or truth['fallen'] or not legal(self.task,truth['xyz']) or warnings)
            success=bool(distance<.3 and not failed);timeout=self.steps[i]>=self.args.episode_steps
            if failed:reward-=20.
            elif success:reward+=25.
            elif timeout:reward-=10.
            self.returns[i]+=reward;done=failed or success or timeout
            if done:
                episodes.append({'env':i,'return':float(self.returns[i]),'steps':int(self.steps[i]),'success':success,
                                 'failed':failed,'timeout':bool(timeout),'min_upright':float(self.minimum[i]),
                                 'final_distance':distance,'start_distance':float(self.start_distance[i])})
                self.reset_one(i)
            rewards.append(float(reward));dones.append(bool(done));timeouts.append(bool(timeout and not failed and not success))
        self.total_steps+=len(self.runtimes)
        a,c=self.observe()
        return {'actor':a.tolist(),'critic':c.tolist(),'rewards':rewards,'dones':dones,'timeouts':timeouts,
                'episodes':episodes,'physics_steps':self.total_steps}

    @staticmethod
    def support_features():return np.r_[0:6,9:47]


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True);p.add_argument('--pool',type=Path,required=True)
    p.add_argument('--support',type=Path,required=True);p.add_argument('--slope-parameters',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=32);p.add_argument('--seed',type=int,default=27112817)
    p.add_argument('--episode-steps',type=int,default=600);p.add_argument('--evaluate',action='store_true')
    args=p.parse_args();env=BatchPhysics(args);a,c=env.observe()
    print(json.dumps({'actor':a.tolist(),'critic':c.tolist(),'mujoco':mujoco.__version__,
                      'train_pool':env.train_ids,'eval_pool':env.eval_ids}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('close'):break
        print(json.dumps(env.step(np.asarray(request['actions'],dtype=np.float32))),flush=True)


if __name__=='__main__':main()
