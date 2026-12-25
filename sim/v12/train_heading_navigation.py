# SPDX-License-Identifier: Apache-2.0
"""Small legal-observation navigation repair with offline DAgger labels.

Coordinates, judge cursor and contact paths are training labels only. The
student inputs are the existing sensor encoder and a legal IMU observer.
"""
from __future__ import annotations

import argparse
import os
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
from sim.v12.heading_navigation import HeadingNavSequence
from sim.v12.train_navigation_gru import read_episode


def headings(observations,meta):
    h=np.array([1.,0.],np.float32);out=[]
    for obs,m in zip(observations,meta):
        valid=np.clip(m[6]+m[7]-1,0,1)*np.clip((.12-m[4])*10,0,1)*np.clip((.12-m[5])*10,0,1)
        rate=-4*np.dot(obs[:3],obs[3:6]);d=np.clip(rate*.02,-.1,.1)*valid
        h=h+d*np.array([-h[1],h[0]],np.float32)
        h=np.clip(h*(1.5-.5*np.dot(h,h)),-1,1);out.append(h.copy())
    return np.array(out,np.float32)


def pursuit(pose,target,speed):
    delta=np.asarray(target[:2])-pose[:2];distance=float(np.linalg.norm(delta))
    error=(math.atan2(delta[1],delta[0])-pose[2]+math.pi)%(2*math.pi)-math.pi
    side=(-math.sin(pose[2])*delta[0]+math.cos(pose[2])*delta[1])
    vf=min(speed,max(.18,.65*distance))*max(0.,math.cos(error))
    if abs(error)>.65:vf=0.
    vy=np.clip(.70*side,-.2,.2)*np.clip((.65-abs(error))/.3,0,1)
    return np.array([vf,vy,np.clip(1.5*error,-.6,.6)],np.float32),error


def labelled_trajectory(path,encoder,*,correction=False):
    report=json.loads(path.read_text());f=np.load(path.with_suffix('.inputs.npz'),allow_pickle=False)
    trace=[json.loads(s) for s in path.with_suffix('.jsonl').read_text().splitlines()]
    config=report.get('configuration',{});task=Path(config.get('task',report.get('task_directory','')))
    if not (task/'manifest.json').is_file():
        # The independent evaluator stores task identity, not a source path.
        task=Path(os.environ.get('GO2_COMPETITION_TASK','data/competition-task'))
    manifest=json.loads((task/'manifest.json').read_text());route=manifest['route']
    offset=config.get('start_offset',report.get('start_offset_xy_yaw',[0,0,0]))
    initial=np.r_[np.asarray(manifest['initial_position'][:2])+offset[:2],manifest['initial_yaw']+offset[2]]
    positions=np.array([row['truth_xyz'][:2] for row in trace]);yaw=np.array([row['truth_yaw'] for row in trace])
    poses=np.c_[positions,yaw];before=np.vstack((initial,poses[:-1]))
    observed_heading=headings(f['observations'],f['sensor_meta']);ticks=f['rgb_ticks'].astype(int)
    if correction:
        # Keep states still on the upper platform; later returning through a
        # wall would be an invalid geometric teacher target.
        bad=next((i for i,row in enumerate(trace) if row['checkpoint']>=4 and
                  (row['truth_xyz'][2]<.68 or row['truth_xyz'][0]>2.05)),len(trace))
        ticks=ticks[ticks<bad]
    commands=[];references=[];stages=[];terminals=[];errors=[];local_errors=[]
    plans=report.get('contact_plans',[])
    supervision_start=(report.get('prefix_replay_audit') or {}).get('supervision_start_tick',0)
    for k in ticks:
        pose=before[k];terminal=0. if correction else float(f['terminal'][k])
        stage=(0 if k==0 else trace[k-1]['checkpoint']) if correction else trace[k]['teacher_waypoint']
        stage=min(stage,11)
        cmd,error=pursuit(pose,route[stage],config.get('speed',.4))
        if not correction:
            matching=[p for p in plans if p['waypoint']==stage and p['t']<=k*.02+1e-6]
            cursor=trace[k]['teacher_local_path_cursor']
            if matching and cursor<len(matching[-1]['path'])-1:
                path_points=matching[-1]['path'][1:];best=None
                for carrot in range(min(cursor+config.get('path_lookahead',3),len(path_points)-1),cursor-1,-1):
                    candidate,e=pursuit(pose,path_points[carrot],min(config.get('speed',.4),.28));candidate[1]=0.
                    if abs(e)>.25:candidate[0]=0.
                    diff=float(np.max(np.abs(candidate-f['command'][k])))
                    if best is None or diff<best[0]-1e-8:best=(diff,e)
                local_errors.append(best[0]);error=best[1]
            cmd=f['command'][k].copy()
            if 'teacher_heading_error' in trace[k]:error=trace[k]['teacher_heading_error']
            if terminal<.5 and k>=supervision_start:errors.append(abs(float(np.clip(1.5*error,-.6,.6)-cmd[2])))
        if terminal>.5:cmd=np.zeros(3,np.float32);error=0.;stage=12
        h=observed_heading[k];ce,se=math.cos(error),math.sin(error)
        references.append([h[0]*ce-h[1]*se,h[1]*ce+h[0]*se]);commands.append(cmd);stages.append(stage);terminals.append(terminal)
    commands=np.asarray(commands,np.float32);references=np.asarray(references,np.float32)
    left=np.maximum(ticks-5,0);right=np.minimum(ticks+5,len(trace)-1)
    world=(positions[right]-positions[left])/np.maximum((right-left)*.02,1e-6)[:,None]
    c,s=np.cos(yaw[ticks]),np.sin(yaw[ticks]);vel=np.stack((c*world[:,0]+s*world[:,1],-s*world[:,0]+c*world[:,1]),axis=1).astype(np.float32)
    if correction:
        obs=f['observations'][ticks];frames=f['rgb_frames'][:len(ticks)].astype(np.float32)/255;variants=[]
        for mirror,brightness in [(False,.85),(False,1.),(False,1.15),(True,.85),(True,1.),(True,1.15)]:
            o=obs.copy();rgb=np.clip(frames*brightness,0,1)
            if mirror:
                o[:,[0,2,4]]*=-1;ids=(-np.arange(72))%72
                o[:,45:117]=o[:,45:117][:,ids];o[:,117:189]=o[:,117:189][:,ids];rgb=rgb[:,:,:,::-1].copy()
            with torch.no_grad():parts=[encoder(torch.from_numpy(o[i:i+64]),torch.from_numpy(rgb[i:i+64])).cpu() for i in range(0,len(o),64)]
            variants.append({'features':torch.cat(parts),'mirror':mirror,'brightness':brightness,'source':str(path.resolve())})
    else:variants=read_episode(path,encoder,augment=True)
    for e in variants:
        h=observed_heading[ticks].copy();ref=references.copy();cmd=commands.copy();velocity=vel.copy()
        if e['mirror']:h[:,1]*=-1;ref[:,1]*=-1;cmd[:,1:]*=-1;velocity[:,1]*=-1
        e.update(features=torch.cat((e['features'],torch.from_numpy(h)),dim=-1),reference=torch.from_numpy(ref),
                 commands=torch.from_numpy(cmd),terminal=torch.tensor(terminals,dtype=torch.float32),stage=torch.tensor(stages),
                 velocity=torch.from_numpy(velocity),correction=correction,
                 supervision=torch.from_numpy((ticks>=supervision_start).astype(np.float32)))
    audit={'source':str(path.resolve()),'correction':correction,'frames':len(ticks),'last_time_s':float(ticks[-1]*.02),
           'local_target_reconstruction_max_abs':max(local_errors,default=0.),'yaw_command_reconstruction_max_abs':max(errors,default=0.),
           'supervision_start_tick':supervision_start,'supervised_frames':int(np.sum(ticks>=supervision_start))}
    if not correction and (audit['local_target_reconstruction_max_abs']>1e-4 or audit['yaw_command_reconstruction_max_abs']>1e-4):
        raise ValueError(f'teacher labels not reconstructed: {audit}')
    return variants,audit


def validation(model,e):
    with torch.no_grad():
        cmd,stop,stage,vel,ref=model(e['features'][None]);cmd=cmd[0];p=torch.sigmoid(stop[0]);scale=torch.tensor([.4,.2,.6])
        weight=e.get('supervision',torch.ones(len(cmd)));denominator=weight.sum().clamp_min(1)
        high=(p>.9).numpy();label=e['terminal'].numpy();confirmed=np.convolve(high.astype(int),np.ones(3,int),'valid')==3
        cosine=(F.normalize(ref[0],dim=-1)*F.normalize(e['reference'],dim=-1)).sum(-1).clamp(-1,1)
        result={'normalized_command_mse':float(((((cmd-e['commands'])/scale)**2).mean(-1)*weight).sum()/denominator),
                'command_mae':((cmd-e['commands']).abs()*weight[:,None]).sum(0).div(denominator).tolist(),
                'reference_angle_mae_deg':float((torch.acos(cosine)*weight).sum()/denominator*180/math.pi),
                'reference_mse':float((((ref[0]-e['reference'])**2).mean(-1)*weight).sum()/denominator),
                'false_goal_confirmations':int(np.sum(confirmed&(label[2:]<.5))),
                'true_goal_confirmations':int(np.sum(confirmed&(label[2:]>.5))),
                'stage_accuracy':float(((stage[0].argmax(-1)==e['stage']).float()*weight).sum()/denominator),
                'supervised_frames':int(denominator),
                'scope':'expert trajectory only, not autonomous success'}
        if getattr(model,'position_head',None) is not None and 'position' in e:
            error=(model.position_prediction[0]-e['position'])*e['position_scale_m']
            result['position_rmse_m']=float((error.square().sum(-1).mean()).sqrt())
            result['position_mae_xy_m']=error.abs().mean(0).tolist()
        return result


def validate_all(model,episodes):
    values=[validation(model,e) for e in episodes];result=values[0].copy()
    for name in ('normalized_command_mse','reference_angle_mae_deg','reference_mse','stage_accuracy'):
        result[name]=float(np.mean([v[name] for v in values]))
    result['command_mae']=np.mean([v['command_mae'] for v in values],axis=0).tolist()
    for name in ('false_goal_confirmations','true_goal_confirmations','supervised_frames'):
        result[name]=sum(v[name] for v in values)
    result['missing_goal_sources']=sum(v['true_goal_confirmations']==0 for v in values)
    result['by_source']=[{'path':e['source'],'metrics':v} for e,v in zip(episodes,values)]
    if 'position_rmse_m' in values[0]:
        result['position_rmse_m']=float(np.mean([v['position_rmse_m'] for v in values]))
    return result


def attach_position_targets(episodes,scale=6.):
    """Initial-body-frame XY is an offline auxiliary target, never an input."""
    cached={}
    for e in episodes:
        source=e['source']
        if source not in cached:
            path=Path(source);report=json.loads(path.read_text());config=report.get('configuration',{})
            task=Path(config.get('task',os.environ.get('GO2_COMPETITION_TASK','data/competition-task')))
            manifest=json.loads((task/'manifest.json').read_text());offset=config.get('start_offset',report.get('start_offset_xy_yaw',[0,0,0]))
            initial=np.array(manifest['initial_position'][:2])+offset[:2];yaw=manifest['initial_yaw']+offset[2]
            trace=[json.loads(s) for s in path.with_suffix('.jsonl').read_text().splitlines()]
            position=np.array([r['truth_xyz'][:2] for r in trace]);before=np.vstack((initial,position[:-1]))
            rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
            ticks=np.load(path.with_suffix('.inputs.npz'),allow_pickle=False)['rgb_ticks']
            cached[source]=((before-initial)@rotation)[ticks].astype(np.float32)/scale
        target=cached[source][:len(e['features'])].copy()
        if e['mirror']:target[:,1]*=-1
        e['position']=torch.from_numpy(target);e['position_scale_m']=scale


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,action='append',default=[]);p.add_argument('--validation-report',type=Path,action='append',required=True)
    p.add_argument('--correction-report',type=Path,action='append',default=[]);p.add_argument('--encoder',type=Path,required=True)
    resume=p.add_mutually_exclusive_group(required=True)
    resume.add_argument('--resume-v1',type=Path);resume.add_argument('--resume-heading',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=700);p.add_argument('--warmup',type=int,default=100);p.add_argument('--seed',type=int,default=27113201)
    p.add_argument('--allow-reverse',action='store_true',help='declare trained backward recovery commands for export')
    p.add_argument('--relative-reference',action='store_true',help='predict local direction, compensate measured rotation between sensor frames')
    p.add_argument('--alignment-cos',type=float,default=.94)
    p.add_argument('--lidar-drop-max',type=float,default=0.)
    p.add_argument('--lidar-noise-max-m',type=float,default=0.)
    p.add_argument('--turn-weight',type=float,default=1.)
    p.add_argument('--feature-cache',type=Path,help='reuse frozen-encoder examples and append new real recovery trajectories')
    p.add_argument('--dense-velocity-supervision',action='store_true',help='use actual motion labels during student burn-in, while command loss stays masked')
    p.add_argument('--velocity-weight',type=float,default=.05)
    p.add_argument('--initial-lr',type=float,default=.0006)
    p.add_argument('--stable-direction',action='store_true');p.add_argument('--cyclic-end',action='store_true')
    p.add_argument('--raw-reference-norm-weight',type=float,default=0.)
    p.add_argument('--auxiliary-position',action='store_true');p.add_argument('--position-weight',type=float,default=5.)
    p.add_argument('--position-head-warmup',type=int,default=50);p.add_argument('--position-score-weight',type=float,default=.05)
    a=p.parse_args()
    if not a.report and not a.feature_cache:p.error('teacher reports or an existing feature cache required')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);started=time.monotonic()
    encoder=FrozenNavFeatures(a.encoder).eval();train=[];audits=[]
    cached_validation={}
    if a.feature_cache:
        cached=torch.load(a.feature_cache,map_location='cpu',weights_only=True)
        train=list(cached['train']);audits=list(cached.get('label_audits',[]))
        if any(e['features'].shape[1]!=216 for e in train):raise ValueError('global feature cache required before optional local conversion')
        cached_validation={e['source']:e for e in cached.get('validation_episodes',[cached['validation']])}
    for path,correction in [(path,False) for path in a.report]+[(path,True) for path in a.correction_report]:
        examples,audit=labelled_trajectory(path,encoder,correction=correction);train+=examples;audits.append(audit)
    validation_episodes=[]
    for path in a.validation_report:
        if str(path.resolve()) in cached_validation:validation_episodes.append(cached_validation[str(path.resolve())])
        else:
            val_variants,audit=labelled_trajectory(path,encoder);audits.append(audit);validation_episodes.append(val_variants[1])
    source=a.resume_v1 or a.resume_heading
    previous=torch.load(source,map_location='cpu',weights_only=True)
    stable=a.stable_direction or previous.get('configuration',{}).get('stable_direction',False)
    position_aux=a.auxiliary_position or previous.get('configuration',{}).get('auxiliary_position',False)
    if position_aux:
        if a.relative_reference:raise ValueError('position auxiliary is currently a global-reference experiment')
        attach_position_targets(train+validation_episodes)
    if a.relative_reference:
        if not a.resume_heading:raise ValueError('relative comparison reuses a global heading checkpoint')
        from sim.v12.relative_navigation import RelativeNavSequence
        old=HeadingNavSequence();old.load_state_dict(previous['model'])
        model=RelativeNavSequence(alignment_cos=a.alignment_cos);model.initialize_from_global(old)
        for e in train+validation_episodes:
            h=e['features'][:,214:216];ref=e['reference'];norm=(h*h).sum(-1).clamp_min(.5)
            e['reference']=torch.stack(((ref*h).sum(-1)/norm,(ref[:,1]*h[:,0]-ref[:,0]*h[:,1])/norm),dim=-1)
            e['features']=e['features'][:,:214].contiguous();e['reference_frame']='body'
    elif a.resume_v1:
        model=HeadingNavSequence(stable_direction=stable,auxiliary_position=position_aux)
        old=NavSequence();old.load_state_dict(previous['model']);model.initialize_from_v1(old)
    else:
        model=HeadingNavSequence(stable_direction=stable,auxiliary_position=position_aux)
        missing,unexpected=model.load_state_dict(previous['model'],strict=False)
        if unexpected or set(missing)-{'position_head.weight','position_head.bias'}:raise ValueError((missing,unexpected))
    torch.save({'train':train,'validation':validation_episodes[0],'validation_episodes':validation_episodes,'label_audits':audits},a.output/'feature_cache.pt')
    (a.output/'label_audits.json').write_text(json.dumps(audits,indent=2)+'\n')
    counts=torch.bincount(torch.cat([e['stage'][e['supervision']>.5] for e in train]),minlength=13).float();sw=(counts.sum()/counts.clamp_min(1)).sqrt().clamp_max(6);sw/=sw.mean()
    config={'status':'DEVELOPMENT_SMALL_NAVIGATION_REPAIR','seed':a.seed,'updates':a.updates,'heading_only_warmup':a.warmup,
            'model_kind':'local_direction_imu_hold_v8' if a.relative_reference else 'global_heading_with_sensor_augmentation',
            'alignment_cos':a.alignment_cos if a.relative_reference else .73,
            'lidar_drop_max':a.lidar_drop_max,'lidar_noise_max_m':a.lidar_noise_max_m,'turn_weight':a.turn_weight,
            'allow_reverse':a.allow_reverse,
            'stable_direction':stable,'cyclic_end':a.cyclic_end or previous.get('configuration',{}).get('cyclic_end',False),
            'raw_reference_norm_weight':a.raw_reference_norm_weight,
            'auxiliary_position':position_aux,'position_weight':a.position_weight if position_aux else 0.,
            'position_head_warmup':a.position_head_warmup if position_aux else 0,
            'position_supervision':'initial-body-frame XY/6, training target only; decoder not exported' if position_aux else None,
            'resume_source':str(source.resolve()),'resume_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'encoder':str(a.encoder.resolve()),'encoder_sha256':hashlib.sha256(a.encoder.read_bytes()).hexdigest(),
            'real_teachers':len({e['source'] for e in train if not e['correction']}),
            'real_counterfactual_failure_prefixes':len({e['source'] for e in train if e['correction']}),'derived_variants':len(train),
            'source_feature_cache':str(a.feature_cache.resolve()) if a.feature_cache else None,
            'dense_velocity_supervision':a.dense_velocity_supervision,'velocity_weight':a.velocity_weight,
            'input_features':('214 legal sensor features; relative target is internal control memory only' if a.relative_reference else
                              '214 legal sensor features plus gyro/gravity integrated heading; world state only labels'),
            'optimizer':'AdamW','initial_lr':a.initial_lr,'batch_episodes':2,'gradient_clip':1.,'started':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'train_sources':list(dict.fromkeys(e['source'] for e in train)),'validation_sources':[str(p.resolve()) for p in a.validation_report],
            'negative_translation_weight':10. if a.allow_reverse else 1.}
    (a.output/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    if position_aux:
        groups=[{'params':[p for name,p in model.named_parameters() if not name.startswith('position_head.')],'lr_multiplier':1.},
                {'params':model.position_head.parameters(),'lr_multiplier':15.}]
    else:groups=[{'params':model.parameters(),'lr_multiplier':1.}]
    optimizer=torch.optim.AdamW(groups,lr=a.initial_lr,weight_decay=1e-5);best=float('inf');scale_cmd=torch.tensor([.4,.2,.6])
    for group in optimizer.param_groups:group['lr']=a.initial_lr*group['lr_multiplier']
    raw_reference={}
    model.heading_head.register_forward_hook(lambda module,inputs,output:raw_reference.update(value=output))
    for update in range(a.updates):
        if position_aux and update<a.position_head_warmup:
            model.requires_grad_(False);model.position_head.requires_grad_(True)
        elif update in (0,a.warmup,a.position_head_warmup if position_aux else -1):
            model.requires_grad_(update>=a.warmup);model.heading_head.requires_grad_(True)
        examples=[]
        for _ in range(2):
            e=train[int(rng.integers(len(train)))];rate=float(rng.uniform(.7,1.3));ids=np.minimum(np.floor(np.arange(0,len(e['features']),rate)).astype(int),len(e['features'])-1)
            f=e['features'][ids].clone();f[:,:3]*=torch.tensor(np.r_[1,np.diff(ids)],dtype=torch.float32)[:,None]
            if rng.random()<.2:f[:,150:214]=model.feature_mean[150:214]
            if a.lidar_drop_max or a.lidar_noise_max_m:
                valid=f[:,78:150]>.5;drop=(torch.rand_like(f[:,78:150])<float(rng.uniform(0,a.lidar_drop_max)))&valid
                noise=torch.randn_like(f[:,6:78])*float(rng.uniform(0,a.lidar_noise_max_m))/12.
                f[:,6:78]=torch.where(drop,torch.ones_like(f[:,6:78]),(f[:,6:78]+noise*valid).clamp(0,1))
                f[:,78:150]=torch.where(drop,torch.zeros_like(f[:,78:150]),f[:,78:150])
            f[:,:214]+=torch.randn_like(f[:,:214])*model.feature_scale[:214]*.01
            examples.append((f,*[e[name][ids] for name in ('commands','terminal','stage','velocity','reference','supervision')],
                             e['position'][ids] if position_aux else torch.zeros(len(ids),2)))
        length=max(len(e[0]) for e in examples);x=torch.zeros(2,length,len(model.feature_mean));y=torch.zeros(2,length,3);stop=torch.zeros(2,length)
        stage=torch.zeros(2,length,dtype=torch.long);vel=torch.zeros(2,length,2);ref=torch.zeros(2,length,2);mask=torch.zeros(2,length);frame_mask=torch.zeros(2,length);position=torch.zeros(2,length,2)
        for i,(f,c,t,s,v,r,w,p) in enumerate(examples):
            n=len(f);x[i,:n]=f;y[i,:n]=c;stop[i,:n]=t;stage[i,:n]=s;vel[i,:n]=v;ref[i,:n]=r;mask[i,:n]=w;frame_mask[i,:n]=1;position[i,:n]=p
        cmd,ps,pg,pv,pr=model(x);weight=sw[stage]*mask
        weight=weight*(1+(a.turn_weight-1)*(y[...,2].abs()/.6).clamp(0,1))
        if a.allow_reverse:weight=weight*(1+9*(y[...,0]<-.02).float())
        command_loss=((((cmd-y)/scale_cmd)**2).mean(-1)*weight).sum()/weight.sum()
        reference_loss=(((pr-ref)**2).sum(-1)*weight).sum()/weight.sum()
        stop_loss=(F.binary_cross_entropy_with_logits(ps.squeeze(-1),stop,reduction='none',pos_weight=torch.tensor(50.))*mask).sum()/mask.sum()
        stage_loss=(F.cross_entropy(pg.reshape(-1,13),stage.reshape(-1),reduction='none').reshape_as(mask)*mask).sum()/mask.sum()
        velocity_mask=frame_mask if a.dense_velocity_supervision else mask
        velocity_loss=(((pv-vel)**2).mean(-1)*velocity_mask).sum()/velocity_mask.sum()
        raw_norm_loss=((((raw_reference['value']**2).sum(-1)-1)**2)*mask).sum()/mask.sum()
        position_loss=((((model.position_prediction-position)**2).mean(-1)*frame_mask).sum()/frame_mask.sum()
                       if position_aux else torch.tensor(0.))
        loss=command_loss+.4*reference_loss+.1*stop_loss+.1*stage_loss+a.velocity_weight*velocity_loss+a.raw_reference_norm_weight*raw_norm_loss+a.position_weight*position_loss
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite heading navigation loss')
        optimizer.zero_grad();loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));optimizer.step()
        lr=.0001+(a.initial_lr-.0001)*.5*(1+math.cos(math.pi*(update+1)/a.updates))
        for i,group in enumerate(optimizer.param_groups):
            if position_aux and i==1:group['lr_multiplier']=15. if update+1<a.position_head_warmup else 5.
            group['lr']=lr*group['lr_multiplier']
        if update%25==0 or update==a.updates-1:
            model.eval();v=validate_all(model,validation_episodes);model.train()
            row={'update':update,'loss':float(loss.detach()),'command_loss':float(command_loss.detach()),'reference_loss':float(reference_loss.detach()),
                 'stop_loss':float(stop_loss.detach()),'stage_loss':float(stage_loss.detach()),'velocity_loss':float(velocity_loss.detach()),
                 'raw_reference_norm_loss':float(raw_norm_loss.detach()),
                 'position_loss':float(position_loss.detach()),'position_learning_rate':optimizer.param_groups[-1]['lr'] if position_aux else None,
                 'gradient_norm_before_clip':grad,'lr':lr,'validation':v,'wall_s':time.monotonic()-started}
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);saved={'model':model.state_dict(),'update':update,'validation':v,'configuration':config}
            score=v['normalized_command_mse']+v['reference_mse']+.5*min(5,v['false_goal_confirmations'])+.2*v['missing_goal_sources']
            if position_aux:score+=a.position_score_weight*v['position_rmse_m']
            if score<best:best=score;torch.save(saved,a.output/'best.pt')
            torch.save(saved,a.output/'last.pt')
    result={'status':'FIT_COMPLETED_REQUIRES_AUTONOMOUS_PHYSICS','updates':a.updates,'wall_s':time.monotonic()-started,
            'parameters':sum(p.numel() for p in model.parameters()),'best_score':best}
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
