# SPDX-License-Identifier: Apache-2.0
"""Train only a small navigation module from successful offline teachers.

Inputs are real RGB64, gyro/gravity and reduced LiDAR/validity. Teacher stage,
terminal position and body velocity are supervised targets only, not inputs.
The frozen gait and frozen RGB encoder are never trained here.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.nn import functional as F

from sim.v12.navigation_gru import FrozenNavFeatures,NavSequence


def read_episode(path,encoder,*,augment=False):
    report=json.loads(path.read_text())
    if not report['motion_feasible'] or report['checkpoints']!=report['route_length']:
        raise ValueError(f'failed teacher excluded: {path}')
    f=np.load(path.with_suffix('.inputs.npz'),allow_pickle=False)
    ticks=f['rgb_ticks'];obs=f['observations'][ticks];rgb=f['rgb_frames'].astype(np.float32)/255
    commands=np.array([f['command'][k:min(k+5,len(f['command']))].mean(0) for k in ticks],np.float32)
    if 'terminal' not in f or f['terminal'][ticks].sum()<3:raise ValueError('measured terminal examples required')
    terminal=f['terminal'][ticks]
    trace=[json.loads(x) for x in path.with_suffix('.jsonl').read_text().splitlines()]
    positions=np.array([r['truth_xyz'][:2] for r in trace]);yaw=np.array([r['truth_yaw'] for r in trace])
    left=np.maximum(ticks-5,0);right=np.minimum(ticks+5,len(trace)-1)
    world=(positions[right]-positions[left])/np.maximum((right-left)*.02,1e-6)[:,None]
    c,s=np.cos(yaw[ticks]),np.sin(yaw[ticks]);velocity=np.stack((c*world[:,0]+s*world[:,1],-s*world[:,0]+c*world[:,1]),axis=1).astype(np.float32)
    stages=np.array([min(trace[k]['teacher_waypoint'],11) for k in ticks],np.int64);stages[terminal>.5]=12
    result=[];conditions=[(False,1.)] if not augment else [(False,.85),(False,1.),(False,1.15),(True,.85),(True,1.),(True,1.15)]
    for mirror,brightness in conditions:
        o=obs.copy();im=np.clip(rgb*brightness,0,1);cmd=commands.copy();vel=velocity.copy()
        if mirror:
            im=im[:,:,:,::-1].copy();o[:,[0,2,4]]*=-1
            ids=(-np.arange(72))%72;o[:,45:117]=o[:,45:117][:,ids];o[:,117:189]=o[:,117:189][:,ids]
            cmd[:,1:]*=-1;vel[:,1]*=-1
        features=[]
        with torch.no_grad():
            for i in range(0,len(o),64):features.append(encoder(torch.from_numpy(o[i:i+64]),torch.from_numpy(im[i:i+64])).cpu())
        result.append({'features':torch.cat(features),'commands':torch.from_numpy(cmd),'terminal':torch.from_numpy(terminal.copy()),
                       'stage':torch.from_numpy(stages.copy()),'velocity':torch.from_numpy(vel),
                       'source':str(path.resolve()),'mirror':mirror,'brightness':brightness})
    return result


def augment_sequence(e,rng):
    rate=float(rng.uniform(.70,1.30));ids=np.minimum(np.floor(np.arange(0,len(e['features']),rate)).astype(int),len(e['features'])-1)
    f=e['features'][ids].clone();cmd=e['commands'][ids];terminal=e['terminal'][ids];stage=e['stage'][ids];velocity=e['velocity'][ids].clone()
    factors=np.r_[1,np.diff(ids)].astype(np.float32)
    f[:,:3]*=torch.from_numpy(factors[:,None]);velocity*=torch.from_numpy(factors[:,None])
    return f,cmd,terminal,stage,velocity


def validation(model,e):
    with torch.no_grad():
        pred,stop,stage,velocity=model(e['features'][None]);p=torch.sigmoid(stop[0]);truth=e['terminal']
        scale=torch.tensor([.4,.2,.6]);mse=float((((pred[0]-e['commands'])/scale)**2).mean())
        high=(p>.90).numpy();label=truth.numpy();confirmed=np.convolve(high.astype(int),np.ones(3,int),'valid')==3
        false=int(np.sum(confirmed & (label[2:]<.5)));true=int(np.sum(confirmed & (label[2:]>.5)))
        return {'normalized_command_mse':mse,'command_mae':(pred[0]-e['commands']).abs().mean(0).tolist(),
                'false_goal_confirmations':false,'true_goal_confirmations':true,
                'stage_accuracy':float((stage[0].argmax(-1)==e['stage']).float().mean()),
                'velocity_mae':(velocity[0]-e['velocity']).abs().mean(0).tolist(),
                'scope':'expert-trajectory input validation, not closed-loop success'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,action='append',required=True);p.add_argument('--validation-report',type=Path,required=True)
    p.add_argument('--encoder',type=Path,required=True);p.add_argument('--motion-model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--updates',type=int,default=800)
    p.add_argument('--seed',type=int,default=27113001);p.add_argument('--resume',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    encoder=FrozenNavFeatures(a.encoder).eval();train=[];start=time.monotonic()
    for path in a.report:train.extend(read_episode(path,encoder,augment=True))
    val=read_episode(a.validation_report,encoder,augment=False)[0]
    features=torch.cat([e['features'] for e in train]);mean=features.mean(0);scale=features.std(0).clamp_min(.03)
    model=NavSequence(mean,scale)
    if a.resume:
        previous=torch.load(a.resume,map_location='cpu',weights_only=True);model.load_state_dict(previous['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-5)
    counts=torch.bincount(torch.cat([e['stage'] for e in train]),minlength=13).float()
    stage_weight=(counts.sum()/counts.clamp_min(1)).sqrt().clamp_max(6);stage_weight/=stage_weight.mean()
    config={'status':'SUPERVISED_NAVIGATION_DEVELOPMENT_NOT_ACCEPTED','seed':a.seed,'updates_limit':a.updates,
            'train_real_episodes':len(a.report),'derived_variants':len(train),'validation_real_episodes':1,
            'train_sources':[{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in a.report],
            'validation_source':str(a.validation_report.resolve()),'encoder':str(a.encoder.resolve()),
            'encoder_sha256':hashlib.sha256(a.encoder.read_bytes()).hexdigest(),'motion_model':str(a.motion_model.resolve()),
            'motion_sha256':hashlib.sha256(a.motion_model.read_bytes()).hexdigest(),
            'inputs':'6 gyro/gravity +144 reduced LiDAR/validity +64 frozen RGB features; no coordinates/stage input',
            'memory':24,'optimizer':'AdamW','learning_rate':1e-3,'batch_episodes':2,'normalization_clip':5,
            'augmentation':'mirror, brightness .85/1/1.15, derived temporal resampling .7..1.3, feature noise, episode image dropout .2',
            'started':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    (a.output/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    torch.save({'train':train,'validation':val},a.output/'feature_cache.pt')
    best=float('inf');scale_cmd=torch.tensor([.4,.2,.6]);history=[]
    for update in range(a.updates):
        examples=[augment_sequence(train[int(rng.integers(len(train)))],rng) for _ in range(2)]
        length=max(len(e[0]) for e in examples);x=torch.zeros(2,length,214);y=torch.zeros(2,length,3)
        stop=torch.zeros(2,length);stage=torch.zeros(2,length,dtype=torch.long);vel=torch.zeros(2,length,2);mask=torch.zeros(2,length)
        for i,(f,c,t,s,v) in enumerate(examples):
            if rng.random()<.2:f[:,150:]=model.feature_mean[150:]
            f+=torch.randn_like(f)*model.feature_scale*.015
            n=len(f);x[i,:n]=f;y[i,:n]=c;stop[i,:n]=t;stage[i,:n]=s;vel[i,:n]=v;mask[i,:n]=1
        pred,p_stop,p_stage,p_vel=model(x);weight=stage_weight[stage]*mask
        command_loss=((((pred-y)/scale_cmd)**2).mean(-1)*weight).sum()/weight.sum()
        stop_loss=(F.binary_cross_entropy_with_logits(p_stop,stop,reduction='none',pos_weight=torch.tensor(50.))*mask).sum()/mask.sum()
        stage_loss=(F.cross_entropy(p_stage.reshape(-1,13),stage.reshape(-1),reduction='none').reshape_as(mask)*mask).sum()/mask.sum()
        velocity_loss=(((p_vel-vel)**2).mean(-1)*mask).sum()/mask.sum()
        loss=command_loss+.10*stop_loss+.10*stage_loss+.05*velocity_loss
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite navigation loss')
        optimizer.zero_grad();loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        optimizer.step();lr=1e-4+9e-4*.5*(1+math.cos(math.pi*(update+1)/a.updates))
        for group in optimizer.param_groups:group['lr']=lr
        if update%25==0 or update==a.updates-1:
            model.eval();v=validation(model,val);model.train()
            row={'update':update,'loss':float(loss.detach()),'command_loss':float(command_loss.detach()),
                 'stop_loss':float(stop_loss.detach()),'stage_loss':float(stage_loss.detach()),'velocity_loss':float(velocity_loss.detach()),
                 'gradient_norm_before_clip':grad,'learning_rate':lr,'validation':v,'wall_s':time.monotonic()-start}
            history.append(row)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            score=v['normalized_command_mse']+min(5,v['false_goal_confirmations'])*.5+(0 if v['true_goal_confirmations'] else .2)
            saved={'model':model.state_dict(),'update':update,'validation':v,'configuration':config}
            if score<best:best=score;torch.save(saved,a.output/'best.pt')
            torch.save(saved,a.output/'last.pt')
    result={'status':'COMPLETED_SUPERVISED_FIT_REQUIRES_CLOSED_LOOP','updates':a.updates,'wall_s':time.monotonic()-start,
            'best_score':best,'parameters_trained':sum(p.numel() for p in model.parameters()),'best_checkpoint':str((a.output/'best.pt').resolve())}
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
