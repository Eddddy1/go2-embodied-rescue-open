# SPDX-License-Identifier: Apache-2.0
"""Small residual-only PPO using the existing RSL-RL algorithm and CPU MuJoCo.

Torch remains in the existing Python3.11 environment. A separate existing
Python3.12 worker supplies the exact MuJoCo3.17 control dynamics. No simulator
upgrade, external robot operation, or full actor retraining is performed.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO

from sim.v12.descent_residual import DescentResidual


ROOT=Path(__file__).resolve().parents[2]


class RemotePhysics:
    def __init__(self,args,*,evaluate=False,num_envs=None):
        self.num_envs=num_envs or args.num_envs;self.num_actions=12;self.device='cpu'
        self.cfg={'physics':'MuJoCo3.17 official MJB, exact external PD40/2, actions clipped to +/-1',
                  'pool':str(args.pool.resolve()),'critic_privilege':'world velocity and position, training only'}
        self.max_episode_length=600;self.episode_length_buf=torch.zeros(self.num_envs,dtype=torch.long)
        error_path=args.output/('eval_worker.stderr.log' if evaluate else 'worker.stderr.log')
        self.error_path=error_path;self.error_file=error_path.open('a')
        command=[os.environ.get('GO2_PHYSICS_PYTHON',sys.executable),'-m','sim.v12.descent_physics_worker',
                 '--task',str(args.task),'--pool',str(args.pool),'--support',str(args.support),
                 '--slope-parameters',str(args.slope_parameters),'--num-envs',str(self.num_envs),'--seed',str(args.seed)]
        if evaluate:command.append('--evaluate')
        environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MUJOCO_GL='osmesa')
        self.process=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=self.error_file,text=True,bufsize=1)
        self.last=self.read()
        if self.last.get('mujoco')!='3.17.0':raise ValueError('MuJoCo3.17.0 required')
        self.metadata={k:self.last[k] for k in ('mujoco','train_pool','eval_pool')}

    def read(self):
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('Physics worker stopped: '+self.error_path.read_text()[-2000:])
        return json.loads(line)

    def get_observations(self):
        return TensorDict({k:torch.tensor(self.last[k],dtype=torch.float32) for k in ('actor','critic')},
                          batch_size=[self.num_envs])

    def step(self,actions):
        self.process.stdin.write(json.dumps({'actions':actions.detach().cpu().numpy().tolist()})+'\n');self.process.stdin.flush()
        self.last=self.read();done=torch.tensor(self.last['dones'],dtype=torch.long)
        self.episode_length_buf=(self.episode_length_buf+1)*(1-done)
        info={'time_outs':torch.tensor(self.last['timeouts'],dtype=torch.float32)}
        return self.get_observations(),torch.tensor(self.last['rewards'],dtype=torch.float32),done,info

    def close(self):
        if self.process.poll() is None:
            try:self.process.stdin.write('{"close":true}\n');self.process.stdin.flush();self.process.wait(timeout=10)
            except (BrokenPipeError,subprocess.TimeoutExpired):self.process.terminate();self.process.wait(timeout=5)
        self.error_file.close()


def evaluate(args,actor):
    env=RemotePhysics(args,evaluate=True,num_envs=3);results={};obs=env.get_observations()
    try:
        actor.eval()
        with torch.no_grad():
            for _ in range(620):
                obs,_,_,_=env.step(actor(obs))
                for e in env.last['episodes']:
                    if e['env'] not in results:results[e['env']]=e
                if len(results)==3:break
        return list(results.values())
    finally:env.close();actor.train()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',type=Path,required=True);p.add_argument('--pool',type=Path,required=True)
    p.add_argument('--actor',type=Path,required=True);p.add_argument('--support',type=Path,required=True)
    p.add_argument('--slope-parameters',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=4);p.add_argument('--num-envs',type=int,default=32)
    p.add_argument('--seed',type=int,default=27112817);p.add_argument('--resume',type=Path)
    p.add_argument('--evaluate',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    configuration={'seed':a.seed,'num_envs':a.num_envs,'num_steps_per_env':32,
        'obs_groups':{'actor':['actor'],'critic':['critic']},'multi_gpu':None,
        'actor':{'class_name':'rsl_rl.models.MLPModel','hidden_dims':[512,256,128],'activation':'elu',
                 'obs_normalization':False,'distribution_cfg':{'class_name':'rsl_rl.modules.distribution.GaussianDistribution',
                                                             'init_std':.10,'std_type':'log'}},
        'critic':{'class_name':'rsl_rl.models.MLPModel','hidden_dims':[64,64],'activation':'elu','obs_normalization':True},
        'algorithm':{'class_name':'rsl_rl.algorithms.PPO','num_learning_epochs':3,'num_mini_batches':4,
           'learning_rate':3e-4,'schedule':'adaptive','gamma':.99,'lam':.95,'entropy_coef':.001,
           'desired_kl':.01,'max_grad_norm':.5,'value_loss_coef':1.,'use_clipped_value_loss':True,
           'clip_param':.2,'normalize_advantage_per_mini_batch':False,'optimizer':'adam','rnd_cfg':None,'symmetry_cfg':None}}
    meta={'status':'LOCAL_DESCENT_RESIDUAL_TRAINING_NOT_TASK_ACCEPTANCE',
          'started':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          'configuration':configuration,'iterations_requested':a.iterations,'run':str(a.output.resolve()),
          'inputs':{name:{'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                    for name,path in (('actor',a.actor),('pool_report',a.pool),('support',a.support),('slope_parameters',a.slope_parameters))},
          'actor_runtime_observations':'47 legal proprioception, internal velocity command and phase; no position/critic privilege',
          'residual_gate':'projected gravity x .04 to .12; amplitude .4 official action units',
          'resume':str(a.resume) if a.resume else None,'device':'cpu','torch':torch.__version__}
    (a.output/'configuration.json').write_text(json.dumps(meta,indent=2)+'\n')
    env=RemotePhysics(a);history=[];all_episodes=[];start=time.monotonic()
    try:
        obs=env.get_observations();alg=PPO.construct_algorithm(obs,env,copy.deepcopy(configuration),'cpu')
        alg.actor.mlp=DescentResidual(a.actor)
        trainable=list(filter(lambda x:x.requires_grad,alg.actor.parameters()))+list(alg.critic.parameters())
        alg.optimizer=torch.optim.Adam(trainable,lr=3e-4)
        start_iteration=0
        if a.resume:
            saved=torch.load(a.resume,map_location='cpu',weights_only=False)
            alg.load(saved,None,True);start_iteration=saved['iteration']+1
            alg.learning_rate=float(saved.get('learning_rate',saved['optimizer_state_dict']['param_groups'][0]['lr']))
        meta['actor_trainable_parameters']=sum(p.numel() for p in alg.actor.parameters() if p.requires_grad)
        meta['critic_trainable_parameters']=sum(p.numel() for p in alg.critic.parameters() if p.requires_grad)
        meta['physics_pool']={k:env.last[k] for k in ('mujoco','train_pool','eval_pool')}
        (a.output/'configuration.json').write_text(json.dumps(meta,indent=2)+'\n')
        base_before={k:v.clone() for k,v in alg.actor.mlp.base.state_dict().items()}
        alg.train_mode()
        for iteration in range(start_iteration,start_iteration+a.iterations):
            t0=time.monotonic();rewards=[];episodes=[]
            with torch.inference_mode():
                for _ in range(32):
                    actions=alg.act(obs);obs,reward,done,info=env.step(actions)
                    if not all(torch.isfinite(x).all() for x in (obs['actor'],obs['critic'],reward)):
                        raise FloatingPointError('nonfinite rollout')
                    alg.process_env_step(obs,reward,done,info);rewards.append(float(reward.mean()))
                    episodes.extend(env.last['episodes'])
                alg.compute_returns(obs)
            loss=alg.update()
            with torch.no_grad():
                for parameter in alg.actor.distribution.parameters():parameter.clamp_(math.log(.025),math.log(.20))
            grad=float(torch.sqrt(sum((p.grad.detach()**2).sum() for p in trainable if p.grad is not None)))
            elapsed=time.monotonic()-t0
            row={'iteration':iteration,'environment_steps_this_run':(iteration-start_iteration+1)*32*a.num_envs,
                 'mean_step_reward':float(np.mean(rewards)),'episodes':len(episodes),
                 'successes':sum(e['success'] for e in episodes),'failures':sum(e['failed'] for e in episodes),
                 'mean_episode_return':float(np.mean([e['return'] for e in episodes])) if episodes else None,
                 'mean_episode_min_upright':float(np.mean([e['min_upright'] for e in episodes])) if episodes else None,
                 'loss':{k:float(v) for k,v in loss.items()},'learning_rate':alg.learning_rate,
                 'std_mean':float(alg.actor.output_std.mean().detach()),'last_minibatch_postclip_grad_norm':grad,
                 'wall_s':elapsed,'environment_steps_per_wall_s':32*a.num_envs/elapsed}
            history.append(row);all_episodes.extend(episodes)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            with (a.output/'episodes.jsonl').open('a') as f:
                for e in episodes:f.write(json.dumps({'iteration':iteration,**e})+'\n')
            print(json.dumps(row),flush=True)
            if iteration%16==0 or iteration==start_iteration+a.iterations-1:
                torch.save({**alg.save(),'iteration':iteration,'learning_rate':alg.learning_rate,
                            'source_actor':str(a.actor.resolve())},a.output/f'model_{iteration}.pt')
        frozen=all(torch.equal(value,base_before[key]) for key,value in alg.actor.mlp.base.state_dict().items())
        if not frozen:raise AssertionError('frozen base actor changed')
        validation=evaluate(a,alg.actor) if a.evaluate else None
        result={'status':'COMPLETED_RESIDUAL_TRAINING_NOT_FULL_TASK','iterations':len(history),
                'environment_steps':len(history)*32*a.num_envs,'wall_s':time.monotonic()-start,
                'frozen_actor_unchanged':frozen,'episodes':len(all_episodes),'successes':sum(e['success'] for e in all_episodes),
                'validation':validation,'checkpoint':str((a.output/f'model_{history[-1]["iteration"]}.pt').resolve())}
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally:env.close()


if __name__=='__main__':main()
