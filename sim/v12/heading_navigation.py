# SPDX-License-Identifier: Apache-2.0
"""Geometric heading reference plus measured-IMU feedback, no world pose.

The 32-value memory contains gait4, recurrent24, signed goal-counter1,
relative-heading cosine/sine2 and a start latch1. A counter value -1 is the
goal-event latch; it resets when new observations reject the goal.
"""
import copy
import math

import torch
from torch import nn

from sim.v12.navigation_gru import FrozenNavFeatures


def unit_vector(value):
    n=(value*value).sum(-1,keepdim=True).clamp(.25,2.)
    inv=1.5-.5*n;inv=inv*(1.5-.5*n*inv*inv)
    return value*inv


def stable_unit_vector(value):
    """L1 preconditioning and piecewise-linear inverse length, allowed ops only.

    After preconditioning, squared L2 length lies in [.5,1], independent of
    the network output magnitude. The interpolation overestimates length
    correction by less than 0.4%; it cannot collapse a small nonzero heading.
    """
    project=torch.tensor([[1.,-1.,0.,0.],[0.,0.,1.,-1.]],dtype=value.dtype,device=value.device)
    l1=torch.relu(value@project)@torch.ones(4,1,dtype=value.dtype,device=value.device)
    u=value/l1.clamp_min(1e-6)
    n=(u*u)@torch.ones(2,1,dtype=value.dtype,device=value.device)
    knots=[.5+i/16 for i in range(9)];values=[1/math.sqrt(k) for k in knots]
    slopes=[(values[i+1]-values[i])/(knots[i+1]-knots[i]) for i in range(8)]
    delta=[slopes[0]]+[slopes[i]-slopes[i-1] for i in range(1,8)]
    basis=torch.relu(n@torch.ones(1,8,dtype=value.dtype,device=value.device)-torch.tensor(knots[:-1],dtype=value.dtype,device=value.device))
    inverse=values[0]+basis@torch.tensor(delta,dtype=value.dtype,device=value.device)[:,None]
    return u*inverse


class HeadingNavSequence(nn.Module):
    def __init__(self,mean=None,scale=None,*,stable_direction=False,auxiliary_position=False):
        super().__init__();self.stable_direction=stable_direction
        self.register_buffer('feature_mean',torch.zeros(216) if mean is None else mean)
        self.register_buffer('feature_scale',torch.ones(216) if scale is None else scale)
        self.gru=nn.GRU(216,24,batch_first=True)
        self.translation_head=nn.Sequential(nn.Linear(240,64),nn.Tanh(),nn.Linear(64,2))
        self.heading_head=nn.Sequential(nn.Linear(235,32),nn.Tanh(),nn.Linear(32,2),nn.Tanh())
        self.stop_head=nn.Sequential(nn.Linear(240,32),nn.Tanh(),nn.Linear(32,1))
        self.stage_head=nn.Linear(24,13);self.velocity_head=nn.Linear(240,2)
        self.position_head=nn.Linear(24,2) if auxiliary_position else None
        if self.position_head is not None:nn.init.zeros_(self.position_head.weight);nn.init.zeros_(self.position_head.bias)
        self.position_prediction=None

    def forward(self,features):
        x=torch.clamp((features-self.feature_mean)/self.feature_scale,-5,5)
        h,_=self.gru(x);context=torch.cat((x,h),dim=-1)
        if self.position_head is not None:self.position_prediction=self.position_head(h)
        raw=self.heading_head(torch.cat((x[...,3:214],h),dim=-1))
        reference=stable_unit_vector(raw) if self.stable_direction else unit_vector(raw)
        actual=features[...,214:216]
        cross=reference[...,1:2]*actual[...,:1]-reference[...,:1]*actual[...,1:2]
        dot=(reference*actual).sum(-1,keepdim=True)
        sign=torch.clamp(cross*50+.01,-1,1)
        yaw=torch.clamp(1.6*cross+.6*torch.clamp(-dot*5,0,1)*sign,-.6,.6)
        alignment=torch.clamp((dot-.73)*100,0,1)
        translation=self.translation_head(context)*alignment
        command=torch.cat((translation,yaw),dim=-1)
        return command,self.stop_head(context).squeeze(-1),self.stage_head(h),self.velocity_head(context),reference

    def initialize_from_v1(self,old):
        state=old.state_dict()
        with torch.no_grad():
            self.gru.weight_ih_l0[:,:214].copy_(old.gru.weight_ih_l0);self.gru.weight_ih_l0[:,214:]=0
            for name in ('weight_hh_l0','bias_ih_l0','bias_hh_l0'):
                getattr(self.gru,name).copy_(getattr(old.gru,name))
            self.feature_mean[:214].copy_(old.feature_mean);self.feature_scale[:214].copy_(old.feature_scale)
            for new,previous in ((self.translation_head[0],old.command_head[0]),(self.stop_head[0],old.stop_head[0]),
                                 (self.velocity_head,old.velocity_head)):
                new.weight[:,:214].copy_(previous.weight[:,:214]);new.weight[:,214:216]=0
                new.weight[:,216:].copy_(previous.weight[:,214:]);new.bias.copy_(previous.bias)
            self.translation_head[2].weight.copy_(old.command_head[2].weight[:2]);self.translation_head[2].bias.copy_(old.command_head[2].bias[:2])
            self.stop_head[2].load_state_dict(old.stop_head[2].state_dict());self.stage_head.load_state_dict(old.stage_head.state_dict())


class HeadingNavStep(nn.Module):
    def __init__(self,features:FrozenNavFeatures,sequence:HeadingNavSequence,*,allow_reverse=False,cyclic_end=False):
        super().__init__();self.features=features
        self.reverse_limit=-.25 if allow_reverse else 0.;self.stable_direction=sequence.stable_direction;self.cyclic_end=cyclic_end
        self.register_buffer('mean',sequence.feature_mean.detach().clone());self.register_buffer('scale',sequence.feature_scale.detach().clone())
        for i,name in enumerate(('r','z','n')):
            for prefix,width,w,b in (('i',216,sequence.gru.weight_ih_l0,sequence.gru.bias_ih_l0),
                                     ('h',24,sequence.gru.weight_hh_l0,sequence.gru.bias_hh_l0)):
                layer=nn.Linear(width,24)
                with torch.no_grad():layer.weight.copy_(w.detach()[i*24:(i+1)*24]);layer.bias.copy_(b.detach()[i*24:(i+1)*24])
                setattr(self,prefix+'_'+name,layer)
        self.translation_head=copy.deepcopy(sequence.translation_head);self.heading_head=copy.deepcopy(sequence.heading_head)
        self.stop_head=copy.deepcopy(sequence.stop_head)
        e=torch.eye(32)
        for name,ids in (('hidden',list(range(4,28))),('counter',[28]),('heading',[29,30]),('start',[31])):
            self.register_buffer(name+'_in',e[:,ids].contiguous());self.register_buffer(name+'_out',e[ids].contiguous())
        self.register_buffer('heading_initial',torch.tensor([[1.,0.]]));self.register_buffer('heading_rotate',torch.tensor([[0.,1.],[-1.,0.]]))
        self.register_buffer('sum2',torch.ones(2,1));self.register_buffer('sum3',torch.ones(3,1))
        self.register_buffer('gyro',torch.eye(189)[:,:3].contiguous());self.register_buffer('gravity',torch.eye(189)[:,3:6].contiguous())
        self.register_buffer('meta',torch.eye(8));self.register_buffer('command_axes',torch.eye(2))
        valid=torch.zeros(189,1);valid[117:189]=1/72;self.register_buffer('valid_fraction',valid)

    def forward(self,obs,rgb,state,sensor_meta):
        body=torch.clamp(sensor_meta@self.meta[:,6:7]+sensor_meta@self.meta[:,7:8]-1,0,1)
        body=body*torch.clamp((.12-sensor_meta@self.meta[:,4:5])*10,0,1)*torch.clamp((.12-sensor_meta@self.meta[:,5:6])*10,0,1)
        seen=torch.clamp(state@self.start_in,0,1)
        heading=(state@self.heading_in)*seen+(1-seen)*self.heading_initial
        rate=-4*((obs@self.gyro)*(obs@self.gravity))@self.sum3
        delta=torch.clamp(rate*.02,-.1,.1)*body
        rotated=heading+delta*(heading@self.heading_rotate)
        rotated=rotated*(1.5-.5*((rotated*rotated)@self.sum2))
        heading=torch.clamp(rotated,-1,1)
        coverage=torch.clamp((obs@self.valid_fraction)*10,0,1)
        fresh=(torch.clamp((.015-sensor_meta@self.meta[:,:1])*100,0,1)*torch.clamp((.015-sensor_meta@self.meta[:,1:2])*100,0,1)
               *torch.clamp(sensor_meta@self.meta[:,2:3],0,1)*body*coverage)
        feature=torch.cat((self.features(obs,rgb),heading),dim=1)
        x=torch.clamp((feature-self.mean)/self.scale,-5,5);old=state@self.hidden_in
        r=torch.sigmoid(self.i_r(x)+self.h_r(old));z=torch.sigmoid(self.i_z(x)+self.h_z(old))
        candidate=torch.tanh(self.i_n(x)+r*self.h_n(old));hidden=old+fresh*((1-z)*candidate+z*old-old)
        context=torch.cat((x,hidden),dim=1)
        ref=self.heading_head(torch.cat((x[:,3:214],hidden),dim=1))
        if self.stable_direction:ref=stable_unit_vector(ref)
        else:
            n=torch.clamp((ref*ref)@self.sum2,.25,2.);inv=1.5-.5*n;inv=inv*(1.5-.5*n*inv*inv);ref=ref*inv
        c=heading@self.command_axes[:,:1];s=heading@self.command_axes[:,1:2]
        rc=ref@self.command_axes[:,:1];rs=ref@self.command_axes[:,1:2]
        cross=rs*c-rc*s;dot=rc*c+rs*s
        yaw=torch.clamp(1.6*cross+.6*torch.clamp(-dot*5,0,1)*torch.clamp(cross*50+.01,-1,1),-.6,.6)
        translation=self.translation_head(context)*torch.clamp((dot-.73)*100,0,1)
        vf=torch.clamp(translation@self.command_axes[:,:1],self.reverse_limit,.45);vy=torch.clamp(translation@self.command_axes[:,1:2],-.2,.2)
        command=torch.cat((vf,vy,yaw),dim=1)*body*coverage*torch.clamp((.18-sensor_meta@self.meta[:,1:2])*10,0,1)
        if self.cyclic_end:
            evidence=torch.clamp((self.stop_head(context)-math.log(9.))*90,0,1)
            prior=state@self.counter_in;count=torch.clamp(prior+(4./3.)*evidence-1,0,1)
            pulse=torch.clamp((count-(1-1./30.))*30,0,1)*fresh
            counter=prior+fresh*(count-prior)-pulse;command=command*(1-pulse)
        else:
            evidence=torch.clamp((torch.sigmoid(self.stop_head(context))-.9)*1000,0,1)
            prior=torch.clamp(state@self.counter_in,-1,3);latched=torch.clamp(-prior*10,0,1)
            count=torch.clamp(torch.relu(prior)+evidence-3*(1-evidence),0,3)
            pulse=torch.clamp((count-2.9)*10,0,1)*(1-latched)*fresh
            proposed=(1-latched)*count-latched*evidence
            counter=prior+fresh*(proposed-prior)-4*pulse
            command=command*(1-torch.clamp(pulse+latched,0,1))
        memory=hidden@self.hidden_out+counter@self.counter_out+heading@self.heading_out+(seen*0+1)@self.start_out
        return command,memory,1-seen,pulse
