# SPDX-License-Identifier: Apache-2.0
"""Legal-observation navigation with a 24-value recurrent history summary.

Training may supervise commands/stage/velocity using a teacher. Runtime sees
only documented inputs; stage and velocity training heads are not exported.
No route, seed, world coordinate or judge progress is read by this module.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from sim.v12.support_perception import SupportPerception


class FrozenNavFeatures(nn.Module):
    def __init__(self,path:Path):
        super().__init__();network=SupportPerception()
        network.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        self.image=network.image.eval();self.image.requires_grad_(False)
        indices=list(range(6))+list(range(45,189))
        self.register_buffer('select',torch.eye(189)[:,indices].contiguous())

    def forward(self,obs,rgb):return torch.cat((obs@self.select,self.image(rgb)),dim=1)


class NavSequence(nn.Module):
    def __init__(self,mean=None,scale=None):
        super().__init__()
        self.register_buffer('feature_mean',torch.zeros(214) if mean is None else mean)
        self.register_buffer('feature_scale',torch.ones(214) if scale is None else scale)
        self.gru=nn.GRU(214,24,batch_first=True)
        for name,param in self.gru.named_parameters():
            if 'weight_ih' in name:nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                for part in param.chunk(3,0):nn.init.orthogonal_(part)
            else:nn.init.zeros_(param)
        with torch.no_grad():self.gru.bias_ih_l0[24:48]=1.
        self.command_head=nn.Sequential(nn.Linear(238,64),nn.Tanh(),nn.Linear(64,3))
        self.stop_head=nn.Sequential(nn.Linear(238,32),nn.Tanh(),nn.Linear(32,1))
        self.stage_head=nn.Linear(24,13)
        self.velocity_head=nn.Linear(238,2)
        nn.init.constant_(self.command_head[-1].bias,0.)
        with torch.no_grad():self.command_head[-1].bias[0]=.25
        nn.init.constant_(self.stop_head[-1].bias,-4.)

    def forward(self,features):
        x=torch.clamp((features-self.feature_mean)/self.feature_scale,-5,5)
        h,_=self.gru(x);context=torch.cat((x,h),dim=-1)
        return self.command_head(context),self.stop_head(context).squeeze(-1),self.stage_head(h),self.velocity_head(context)


class NavStep(nn.Module):
    """One GRU step spelled out using only the submission's allowed operators."""
    def __init__(self,features:FrozenNavFeatures,sequence:NavSequence):
        super().__init__();self.features=features
        self.register_buffer('mean',sequence.feature_mean.detach().clone())
        self.register_buffer('scale',sequence.feature_scale.detach().clone())
        w_i=sequence.gru.weight_ih_l0.detach().chunk(3,0)
        w_h=sequence.gru.weight_hh_l0.detach().chunk(3,0)
        b_i=sequence.gru.bias_ih_l0.detach().chunk(3,0)
        b_h=sequence.gru.bias_hh_l0.detach().chunk(3,0)
        for i,name in enumerate(('r','z','n')):
            for prefix,width,weight,bias in (('i',214,w_i[i],b_i[i]),('h',24,w_h[i],b_h[i])):
                linear=nn.Linear(width,24)
                with torch.no_grad():linear.weight.copy_(weight);linear.bias.copy_(bias)
                setattr(self,prefix+'_'+name,linear)
        self.command_head=copy.deepcopy(sequence.command_head)
        self.stop_head=copy.deepcopy(sequence.stop_head)
        eye=torch.eye(32)
        for name,indices in (('hidden',list(range(4,28))),('counter',[28]),('end_latch',[29]),('start',[31])):
            self.register_buffer(name+'_in',eye[:,indices].contiguous())
            self.register_buffer(name+'_out',eye[indices].contiguous())
        self.register_buffer('meta',torch.eye(8))
        self.register_buffer('command_axes',torch.eye(3))
        valid=torch.zeros(189,1);valid[117:189]=1/72
        self.register_buffer('valid_fraction',valid)

    def forward(self,obs,rgb,state,sensor_meta):
        body=torch.clamp(sensor_meta@self.meta[:,6:7]+sensor_meta@self.meta[:,7:8]-1,0,1)
        body=body*torch.clamp((.12-sensor_meta@self.meta[:,4:5])*10,0,1)*torch.clamp((.12-sensor_meta@self.meta[:,5:6])*10,0,1)
        coverage=torch.clamp((obs@self.valid_fraction)*10,0,1)
        rgb_valid=torch.clamp(sensor_meta@self.meta[:,2:3],0,1)
        fresh=(torch.clamp((.015-sensor_meta@self.meta[:,:1])*100,0,1)
               *torch.clamp((.015-sensor_meta@self.meta[:,1:2])*100,0,1)*rgb_valid*body*coverage)
        x=torch.clamp((self.features(obs,rgb)-self.mean)/self.scale,-5,5)
        old=state@self.hidden_in
        r=torch.sigmoid(self.i_r(x)+self.h_r(old));z=torch.sigmoid(self.i_z(x)+self.h_z(old))
        candidate=torch.tanh(self.i_n(x)+r*self.h_n(old))
        advanced=(1-z)*candidate+z*old
        hidden=old+fresh*(advanced-old)
        context=torch.cat((x,hidden),dim=1)
        raw=self.command_head(context)
        forward=torch.clamp(raw@self.command_axes[:,:1],0,.45)
        lateral=torch.clamp(raw@self.command_axes[:,1:2],-.20,.20)
        turn=torch.clamp(raw@self.command_axes[:,2:3],-.60,.60)
        safety=body*coverage*torch.clamp((.18-sensor_meta@self.meta[:,1:2])*10,0,1)
        command=torch.cat((forward,lateral,turn),dim=1)*safety
        probability=torch.sigmoid(self.stop_head(context))
        evidence=torch.clamp((probability-.90)*1000,0,1)
        prior=torch.clamp(state@self.counter_in,0,3)
        updated=torch.clamp(prior+evidence-3*(1-evidence),0,3)
        counter=prior+fresh*(updated-prior)
        confirmed=torch.clamp((counter-2.9)*10,0,1)
        previous_end=torch.clamp(state@self.end_latch_in,0,1)
        end=confirmed*(1-previous_end)*fresh
        end_latch=torch.clamp(previous_end+end,0,1)
        command=command*(1-confirmed)
        seen=torch.clamp(state@self.start_in,0,1)
        memory=hidden@self.hidden_out+counter@self.counter_out+end_latch@self.end_latch_out+(seen*0+1)@self.start_out
        return command,memory,1-seen,end
