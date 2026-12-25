# SPDX-License-Identifier: Apache-2.0
"""Body-frame direction prediction with short IMU compensation between frames.

Inspired by local waypoint interfaces, not a NoMaD implementation. The
network has only legal sensor features; the stored direction is rotated by
measured angular motion between fresh camera/LiDAR frames, preventing the
need to maintain a long-horizon absolute yaw estimate.
"""
import copy
import math

import torch
from torch import nn

from sim.v12.heading_navigation import HeadingNavSequence,HeadingNavStep,unit_vector


class RelativeNavSequence(nn.Module):
    def __init__(self,alignment_cos=.94):
        super().__init__();self.alignment_cos=alignment_cos
        self.register_buffer('feature_mean',torch.zeros(214));self.register_buffer('feature_scale',torch.ones(214))
        self.gru=nn.GRU(214,24,batch_first=True)
        self.translation_head=nn.Sequential(nn.Linear(238,64),nn.Tanh(),nn.Linear(64,2))
        self.heading_head=nn.Sequential(nn.Linear(235,32),nn.Tanh(),nn.Linear(32,2),nn.Tanh())
        self.stop_head=nn.Sequential(nn.Linear(238,32),nn.Tanh(),nn.Linear(32,1))
        self.stage_head=nn.Linear(24,13);self.velocity_head=nn.Linear(238,2)

    def initialize_from_global(self,old):
        with torch.no_grad():
            self.feature_mean.copy_(old.feature_mean[:214]);self.feature_scale.copy_(old.feature_scale[:214])
            self.gru.weight_ih_l0.copy_(old.gru.weight_ih_l0[:,:214])
            for name in ('weight_hh_l0','bias_ih_l0','bias_hh_l0'):getattr(self.gru,name).copy_(getattr(old.gru,name))
            for new,previous in ((self.translation_head[0],old.translation_head[0]),(self.stop_head[0],old.stop_head[0]),
                                 (self.velocity_head,old.velocity_head)):
                new.weight[:,:214].copy_(previous.weight[:,:214]);new.weight[:,214:].copy_(previous.weight[:,216:]);new.bias.copy_(previous.bias)
            self.translation_head[2].load_state_dict(old.translation_head[2].state_dict())
            self.stop_head[2].load_state_dict(old.stop_head[2].state_dict());self.stage_head.load_state_dict(old.stage_head.state_dict())
            self.heading_head.load_state_dict(old.heading_head.state_dict())
            self.heading_head[2].weight.zero_();self.heading_head[2].bias.copy_(torch.tensor([math.atanh(.9),0.]))

    def forward(self,features):
        x=((features-self.feature_mean)/self.feature_scale).clamp(-5,5);h,_=self.gru(x)
        context=torch.cat((x,h),dim=-1);ref=unit_vector(self.heading_head(torch.cat((x[...,3:214],h),dim=-1)))
        c,s=ref[...,:1],ref[...,1:2]
        yaw=(1.6*s+.6*(-c*5).clamp(0,1)*(s*50+.01).clamp(-1,1)).clamp(-.6,.6)
        translation=self.translation_head(context)*((c-self.alignment_cos)*100).clamp(0,1)
        command=torch.cat((translation,yaw),dim=-1)
        return command,self.stop_head(context).squeeze(-1),self.stage_head(h),self.velocity_head(context),ref


class RelativeNavStep(HeadingNavStep):
    def __init__(self,features,sequence):
        # The common memory/selectors do not depend on the feature width.
        dummy=HeadingNavSequence();super().__init__(features,dummy,allow_reverse=True)
        self.alignment_cos=sequence.alignment_cos
        self.mean=sequence.feature_mean.detach().clone();self.scale=sequence.feature_scale.detach().clone()
        for i,name in enumerate(('r','z','n')):
            for prefix,width,w,b in (('i',214,sequence.gru.weight_ih_l0,sequence.gru.bias_ih_l0),
                                     ('h',24,sequence.gru.weight_hh_l0,sequence.gru.bias_hh_l0)):
                layer=nn.Linear(width,24)
                with torch.no_grad():layer.weight.copy_(w.detach()[i*24:(i+1)*24]);layer.bias.copy_(b.detach()[i*24:(i+1)*24])
                setattr(self,prefix+'_'+name,layer)
        self.translation_head=copy.deepcopy(sequence.translation_head);self.heading_head=copy.deepcopy(sequence.heading_head);self.stop_head=copy.deepcopy(sequence.stop_head)

    def forward(self,obs,rgb,state,sensor_meta):
        body=(sensor_meta@self.meta[:,6:7])*(sensor_meta@self.meta[:,7:8])
        body=body*torch.clamp((.12-sensor_meta@self.meta[:,4:5]-sensor_meta@self.meta[:,5:6])*10,0,1)
        seen=torch.clamp(state@self.start_in,0,1)
        target=(state@self.heading_in)*seen+(1-seen)*self.heading_initial
        rate=-4*((obs@self.gyro)*(obs@self.gravity))@self.sum3
        delta=torch.clamp(rate*.02,-.1,.1)*body
        target=target-delta*(target@self.heading_rotate)
        target=torch.clamp(target*(1.5-.5*((target*target)@self.sum2)),-1,1)
        coverage=torch.clamp((obs@self.valid_fraction)*10,0,1)
        fresh=(torch.clamp((.015-sensor_meta@self.meta[:,:1]-sensor_meta@self.meta[:,1:2])*100,0,1)
               *torch.clamp(sensor_meta@self.meta[:,2:3],0,1)*body*coverage)
        x=torch.clamp((self.features(obs,rgb)-self.mean)/self.scale,-5,5);old=state@self.hidden_in
        r=torch.sigmoid(self.i_r(x)+self.h_r(old));z=torch.sigmoid(self.i_z(x)+self.h_z(old))
        candidate=torch.tanh(self.i_n(x)+r*self.h_n(old));hidden=old+fresh*((1-z)*candidate+z*old-old)
        context=torch.cat((x,hidden),dim=1)
        ref=self.heading_head(torch.cat((x[:,3:214],hidden),dim=1))
        n=torch.clamp((ref*ref)@self.sum2,.25,2.);inv=1.5-.5*n;inv=inv*(1.5-.5*n*inv*inv);ref=ref*inv
        target=target+fresh*(ref-target)
        c=target@self.command_axes[:,:1];s=target@self.command_axes[:,1:2]
        yaw=torch.clamp(1.6*s+.6*torch.clamp(-c*5,0,1)*torch.clamp(s*50+.01,-1,1),-.6,.6)
        translation=self.translation_head(context)*torch.clamp((c-self.alignment_cos)*100,0,1)
        vf=torch.clamp(translation@self.command_axes[:,:1],-.25,.45);vy=torch.clamp(translation@self.command_axes[:,1:2],-.2,.2)
        command=torch.cat((vf,vy,yaw),dim=1)*body*coverage*torch.clamp((.18-sensor_meta@self.meta[:,1:2])*10,0,1)
        evidence=torch.clamp((self.stop_head(context)-math.log(9.))*90,0,1)
        prior=state@self.counter_in;count=torch.clamp(prior+(4./3.)*evidence-1,0,1)
        pulse=torch.clamp((count-(1-1./30.))*30,0,1)*fresh
        counter=prior+fresh*(count-prior)-pulse;command=command*(1-pulse)
        memory=hidden@self.hidden_out+counter@self.counter_out+target@self.heading_out+(seen*0+1)@self.start_out
        return command,memory,1-seen,pulse
