# SPDX-License-Identifier: Apache-2.0
"""Small legal-observation navigation repair with offline DAgger labels.

Coordinates, judge cursor and contact paths are training labels only. The
student inputs are the existing sensor encoder and a legal IMU observer.
"""
from __future__ import annotations

import os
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
            if terminal<.5:errors.append(abs(float(np.clip(1.5*error,-.6,.6)-cmd[2])))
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
                 velocity=torch.from_numpy(velocity),correction=correction)
    audit={'source':str(path.resolve()),'correction':correction,'frames':len(ticks),'last_time_s':float(ticks[-1]*.02),
           'local_target_reconstruction_max_abs':max(local_errors,default=0.),'yaw_command_reconstruction_max_abs':max(errors,default=0.)}
    if not correction and (audit['local_target_reconstruction_max_abs']>1e-4 or audit['yaw_command_reconstruction_max_abs']>1e-4):
        raise ValueError(f'teacher labels not reconstructed: {audit}')
    return variants,audit


def validation(model,e):
    with torch.no_grad():
        cmd,stop,stage,vel,ref=model(e['features'][None]);cmd=cmd[0];p=torch.sigmoid(stop[0]);scale=torch.tensor([.4,.2,.6])
        high=(p>.9).numpy();label=e['terminal'].numpy();confirmed=np.convolve(high.astype(int),np.ones(3,int),'valid')==3
        cosine=(F.normalize(ref[0],dim=-1)*F.normalize(e['reference'],dim=-1)).sum(-1).clamp(-1,1)
        return {'normalized_command_mse':float((((cmd-e['commands'])/scale)**2).mean()),
                'command_mae':(cmd-e['commands']).abs().mean(0).tolist(),
                'reference_angle_mae_deg':float(torch.acos(cosine).mean()*180/math.pi),
                'reference_mse':float(((ref[0]-e['reference'])**2).mean()),
                'false_goal_confirmations':int(np.sum(confirmed&(label[2:]<.5))),
                'true_goal_confirmations':int(np.sum(confirmed&(label[2:]>.5))),
                'stage_accuracy':float((stage[0].argmax(-1)==e['stage']).float().mean()),
                'scope':'expert trajectory only, not autonomous success'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,action='append',required=True);p.add_argument('--validation-report',type=Path,required=True)
    p.add_argument('--correction-report',type=Path,action='append',default=[]);p.add_argument('--encoder',type=Path,required=True)
    resume=p.add_mutually_exclusive_group(required=True)
    resume.add_argument('--resume-v1',type=Path);resume.add_argument('--resume-heading',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=700);p.add_argument('--warmup',type=int,default=100);p.add_argument('--seed',type=int,default=27113201)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);started=time.monotonic()
    encoder=FrozenNavFeatures(a.encoder).eval();train=[];audits=[]
    for path,correction in [(path,False) for path in a.report]+[(path,True) for path in a.correction_report]:
        examples,audit=labelled_trajectory(path,encoder,correction=correction);train+=examples;audits.append(audit)
    val_variants,audit=labelled_trajectory(a.validation_report,encoder);audits.append(audit);val=val_variants[1]
    model=HeadingNavSequence();source=a.resume_v1 or a.resume_heading
    previous=torch.load(source,map_location='cpu',weights_only=True)
    if a.resume_v1:
        old=NavSequence();old.load_state_dict(previous['model']);model.initialize_from_v1(old)
    else:model.load_state_dict(previous['model'])
    torch.save({'train':train,'validation':val,'label_audits':audits},a.output/'feature_cache.pt')
    (a.output/'label_audits.json').write_text(json.dumps(audits,indent=2)+'\n')
    counts=torch.bincount(torch.cat([e['stage'] for e in train]),minlength=13).float();sw=(counts.sum()/counts.clamp_min(1)).sqrt().clamp_max(6);sw/=sw.mean()
    config={'status':'DEVELOPMENT_SMALL_NAVIGATION_REPAIR','seed':a.seed,'updates':a.updates,'heading_only_warmup':a.warmup,
            'resume_source':str(source.resolve()),'resume_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'encoder':str(a.encoder.resolve()),'encoder_sha256':hashlib.sha256(a.encoder.read_bytes()).hexdigest(),
            'real_teachers':len(a.report),'real_counterfactual_failure_prefixes':len(a.correction_report),'derived_variants':len(train),
            'input_features':'214 legal sensor features plus gyro/gravity integrated heading; world state only labels',
            'optimizer':'AdamW','initial_lr':.0006,'batch_episodes':2,'gradient_clip':1.,'started':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'train_sources':[str(p.resolve()) for p in a.report+a.correction_report],'validation_source':str(a.validation_report.resolve())}
    (a.output/'configuration.json').write_text(json.dumps(config,indent=2)+'\n')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=1e-5);best=float('inf');scale_cmd=torch.tensor([.4,.2,.6])
    for update in range(a.updates):
        if update in (0,a.warmup):
            model.requires_grad_(update>=a.warmup);model.heading_head.requires_grad_(True)
        examples=[]
        for _ in range(2):
            e=train[int(rng.integers(len(train)))];rate=float(rng.uniform(.7,1.3));ids=np.minimum(np.floor(np.arange(0,len(e['features']),rate)).astype(int),len(e['features'])-1)
            f=e['features'][ids].clone();f[:,:3]*=torch.tensor(np.r_[1,np.diff(ids)],dtype=torch.float32)[:,None]
            if rng.random()<.2:f[:,150:214]=model.feature_mean[150:214]
            f[:,:214]+=torch.randn_like(f[:,:214])*model.feature_scale[:214]*.01
            examples.append((f,*[e[name][ids] for name in ('commands','terminal','stage','velocity','reference')]))
        length=max(len(e[0]) for e in examples);x=torch.zeros(2,length,216);y=torch.zeros(2,length,3);stop=torch.zeros(2,length)
        stage=torch.zeros(2,length,dtype=torch.long);vel=torch.zeros(2,length,2);ref=torch.zeros(2,length,2);mask=torch.zeros(2,length)
        for i,(f,c,t,s,v,r) in enumerate(examples):
            n=len(f);x[i,:n]=f;y[i,:n]=c;stop[i,:n]=t;stage[i,:n]=s;vel[i,:n]=v;ref[i,:n]=r;mask[i,:n]=1
        cmd,ps,pg,pv,pr=model(x);weight=sw[stage]*mask
        command_loss=((((cmd-y)/scale_cmd)**2).mean(-1)*weight).sum()/weight.sum()
        reference_loss=(((pr-ref)**2).sum(-1)*weight).sum()/weight.sum()
        stop_loss=(F.binary_cross_entropy_with_logits(ps.squeeze(-1),stop,reduction='none',pos_weight=torch.tensor(50.))*mask).sum()/mask.sum()
        stage_loss=(F.cross_entropy(pg.reshape(-1,13),stage.reshape(-1),reduction='none').reshape_as(mask)*mask).sum()/mask.sum()
        velocity_loss=(((pv-vel)**2).mean(-1)*mask).sum()/mask.sum()
        loss=command_loss+.4*reference_loss+.1*stop_loss+.1*stage_loss+.05*velocity_loss
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite heading navigation loss')
        optimizer.zero_grad();loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));optimizer.step()
        lr=.0001+.0005*.5*(1+math.cos(math.pi*(update+1)/a.updates))
        for group in optimizer.param_groups:group['lr']=lr
        if update%25==0 or update==a.updates-1:
            model.eval();v=validation(model,val);model.train()
            row={'update':update,'loss':float(loss.detach()),'command_loss':float(command_loss.detach()),'reference_loss':float(reference_loss.detach()),
                 'stop_loss':float(stop_loss.detach()),'stage_loss':float(stage_loss.detach()),'velocity_loss':float(velocity_loss.detach()),
                 'gradient_norm_before_clip':grad,'lr':lr,'validation':v,'wall_s':time.monotonic()-started}
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);saved={'model':model.state_dict(),'update':update,'validation':v,'configuration':config}
            score=v['normalized_command_mse']+v['reference_mse']+.5*min(5,v['false_goal_confirmations'])+(.2 if not v['true_goal_confirmations'] else 0)
            if score<best:best=score;torch.save(saved,a.output/'best.pt')
            torch.save(saved,a.output/'last.pt')
    result={'status':'FIT_COMPLETED_REQUIRES_AUTONOMOUS_PHYSICS','updates':a.updates,'wall_s':time.monotonic()-started,
            'parameters':sum(p.numel() for p in model.parameters()),'best_score':best}
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
