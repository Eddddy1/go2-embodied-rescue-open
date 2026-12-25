# SPDX-License-Identifier: Apache-2.0
"""Self-contained tensor navigation: public A* prior + causal match + sampled guard.

No Python state, runtime geometry queries, hidden pose, judge cursor or seed.
The exact global A* search is performed OFFLINE; its 21 path nodes are constants.
Runtime uses a fixed velocity lattice and rectangular swept-ray intervals.
This is a new unverified navigation algorithm, not an equivalent serialization
of the external MuJoCo ray matcher, online A*, or unbounded occupancy map.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .expanded_navigation_features import ExpandedRGBEncoder


def selector(width, indices):
    return np.eye(width,dtype=np.float32)[:,indices].copy()


def ray_intervals(commands):
    angles=-np.pi+np.arange(72)*2*np.pi/72;lower=[];upper=[]
    for vx,vy,w in commands:
        lo=np.full(72,100.);hi=np.full(72,-100.)
        for t in np.linspace(0,1.2,9):
            if abs(w)<1e-6:x,y=vx*t,vy*t
            else:x=(vx*math.sin(w*t)+vy*(math.cos(w*t)-1))/w;y=(vx*(1-math.cos(w*t))+vy*math.sin(w*t))/w
            c,s=math.cos(w*t),math.sin(w*t)
            origin=np.array([(.32-x)*c-y*s,-(.32-x)*s-y*c])
            directions=np.array([np.cos(angles)*c+np.sin(angles)*s,-np.cos(angles)*s+np.sin(angles)*c])
            a=np.full(72,-np.inf);b=np.full(72,np.inf)
            for j,h in enumerate([.385,.195]):
                d=directions[j];safe=np.where(abs(d)>1e-9,d,1.)
                first=(-h-origin[j])/safe;last=(h-origin[j])/safe
                aa=np.minimum(first,last);bb=np.maximum(first,last)
                aa=np.where(abs(d)<1e-9,np.where(abs(origin[j])<=h,-np.inf,100.),aa)
                bb=np.where(abs(d)<1e-9,np.where(abs(origin[j])<=h,np.inf,-100.),bb)
                a=np.maximum(a,aa);b=np.minimum(b,bb)
            okay=(a<=b)&(b>=.05);lo=np.minimum(lo,np.where(okay,np.maximum(a,.05),100.));hi=np.maximum(hi,np.where(okay,b,-100.))
        lower.extend(lo);upper.extend(hi)
    return np.array(lower,np.float32)[None],np.array(upper,np.float32)[None]


class TensorPublicPathAgent(nn.Module):
    def __init__(self,body,image_weights,constants):
        super().__init__();self.motion=body
        self.image=ExpandedRGBEncoder((32,64,128)).eval()
        z=np.load(image_weights)
        self.image.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
        c=np.load(constants)
        def buf(name,value):self.register_buffer(name,torch.tensor(value,dtype=torch.float32))
        for name,idx in [('xy',[4,5]),('heading',[6,7]),('index',[8]),('started',[9]),('previous_command',[10,11,12])]:buf('s_'+name,selector(32,idx))
        for name,idx in [('ranges',list(range(45,117))),('valid',list(range(117,189))),('gravity',[3,4,5])]:buf('o_'+name,selector(189,idx))
        buf('gyro_left',selector(189,[1,2,4,5]));buf('gyro_right',selector(189,[4,5,4,5]));buf('omega_num',[[-4.],[-4.],[0.],[0.]]);buf('omega_den',[[0.],[0.],[1.],[1.]])
        buf('meta_fresh',selector(8,[0]));buf('meta_valid',selector(8,[2,6,7]));buf('sum3',np.ones((3,1),np.float32))
        buf('init_xy',c['initial_xy'][None]);buf('init_heading',c['initial_heading'][None]);buf('perp',[[0.,1.],[-1.,0.]])
        buf('command_xy',[[.65,0.],[0.,.45],[0.,0.]]);buf('heading_flip',[[1.,0.],[0.,-1.]])
        buf('velocity_x',[[1.],[0.]]);buf('velocity_y',[[0.],[1.]])
        bank=c['bank_lidar'];N=len(bank);self.bank_size=N
        buf('lidar_bank_weight',(-2*bank/72/.03**2).T);buf('lidar_bank_square',(bank**2/72/.03**2).T);buf('query_square_weight',np.ones((72,1),np.float32)/72/.03**2)
        proj=c['rgb_components']/c['rgb_scale'][None];buf('rgb_proj',proj);buf('rgb_proj_bias',(-c['rgb_mean']@proj)[None])
        # RGB/gravity quadratic distance, exact expansion; old CNN is unchanged.
        bg=np.concatenate((c['bank_rgbpc']/.7,c['bank_gravity']/.12),axis=1)
        buf('visual_query_scale',np.r_[np.full(8,1/.7),np.full(3,1/.12)][None])
        buf('visual_bank',(-2*bg/11).T);buf('visual_bias',(bg**2).sum(1)[None]/11);buf('visual_sum',np.ones((11,1),np.float32)/11)
        xy=c['labels_xy'];hd=c['labels_heading']
        buf('prior_bank',np.column_stack((-2*xy[:,0],-2*xy[:,1],np.ones(N))).T/.35**2)
        buf('prior_bias',(xy**2).sum(1)[None]/.35**2);buf('heading_bank',(-2*hd/.25**2).T);buf('heading_bias',np.full((1,N),2/.25**2,np.float32))
        buf('pose_labels',xy);buf('bank_ones',np.ones((N,1),np.float32));buf('norm2',np.ones((2,1),np.float32))
        scale=np.r_[np.full(8,1/(.7**2)/11),np.full(3,1/(.12**2)/11)].astype(np.float32)
        raw_visual=np.concatenate((c['bank_rgbpc'],c['bank_gravity']),axis=1)
        fused=np.concatenate(((-2*bank/72/.03**2).T,(bank**2/72/.03**2).T,
                              (-2*raw_visual*scale[None]).T,np.ones((1,N),np.float32),
                              (-2*xy/.35**2).T,np.ones((1,N),np.float32)/.35**2,
                              (-2*hd/.25**2).T),axis=0)
        buf('fused_bank',fused);buf('fused_bias',((raw_visual**2*scale[None]).sum(1)+(xy**2).sum(1)/.35**2+2/.25**2))
        buf('visual_norm_weight',scale[:,None])
        fresh_w=np.array([-100.,-100.,1.,0.,0.,0.,1.,1.],np.float32)
        buf('fresh_weight',fresh_w[None]);buf('fresh_bias',[-2.]);buf('one',[1.])
        buf('wall_bank',c['bank_wall']);
        points=c['points'];self.path_count=len(points);buf('path_ids',np.arange(len(points),dtype=np.float32)[None]);buf('path_points',points);buf('last_goal',points[-1:])
        init_features=np.r_[np.eye(32,dtype=np.float32),np.zeros((1,32),np.float32)]
        ix=init_features@selector(32,[4,5]);ix[-1]=c['initial_xy'];ih=init_features@selector(32,[6,7]);ih[-1]=c['initial_heading']
        buf('init_xy_weight',ix.T);buf('init_heading_weight',ih.T)
        M=len(points);buf('path_encode',np.r_[np.ones((M,1)), -np.ones((M,1))]);buf('path_encode_bias',np.r_[-np.arange(M),np.arange(M)])
        buf('path_decode',-np.tile(np.eye(M,dtype=np.float32),(1,2)));buf('path_decode_bias',np.ones(M,np.float32))
        buf('local_sum',np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],np.float32))
        buf('complete_weight',[[2.]]);buf('complete_bias',[-2*(M-.5)])
        # Velocity candidates are complete locomotion commands; body predictions
        # use a fixed development calibration, not simulator velocity feedback.
        command=np.array([[0,0,0],[.32,0,0],[.32,0,.6],[.32,0,-.6],[0,0,.6],[0,0,-.6],[-.18,0,0]],np.float32)
        self.K=len(command);pred=command.copy();pred[:,0]=np.sign(command[:,0])*np.maximum(abs(command[:,0])*1.12-.149,0.);pred[:,2]*=.6
        endpoints=[]
        for v,vy,w in pred:
            endpoints.append([v*1.2 if abs(w)<1e-6 else v*math.sin(w*1.2)/w,0. if abs(w)<1e-6 else v*(1-math.cos(w*1.2))/w])
        buf('candidate_commands',command);buf('endpoint_weight',(2*np.array(endpoints,np.float32)).T)
        buf('candidate_bias',np.array([-.2,0.,-.02,-.02,-.1,-.1,-.12],np.float32)[None]-np.arange(self.K,dtype=np.float32)[None]*1e-4)
        low,high=ray_intervals(pred);buf('ray_low',low);buf('ray_high',high)
        reduce=np.zeros((self.K*72,self.K),np.float32)
        for i in range(self.K):reduce[i*72:(i+1)*72,i]=1
        buf('collision_reduce',reduce)
        buf('all_score_weight',np.r_[2*np.array(endpoints,np.float32).T,-100*reduce].T)
        buf('constant_seen_weight',np.zeros((1,32),np.float32));buf('constant_seen_bias',[1.])
        compare=np.zeros((self.K,self.K*self.K),np.float32);aggregate=np.zeros((self.K*self.K,self.K),np.float32)
        for i in range(self.K):
            for j in range(self.K):compare[i,i*self.K+j]+=1;compare[j,i*self.K+j]-=1;aggregate[i*self.K+j,i]=1
        buf('pair_compare',compare);buf('pair_sum',aggregate);buf('zeros_tail',np.zeros((32,19),np.float32))
        for p in self.parameters():p.requires_grad_(False)

    def forward(self,obs,rgb,state,sensor_meta):
        seen=torch.clamp(state@self.s_started,0,1);start=1-seen
        initial_features=torch.cat((state,start),1)
        xy=F.linear(initial_features,self.init_xy_weight);heading=F.linear(initial_features,self.init_heading_weight)
        products=(obs@self.gyro_left)*(obs@self.gyro_right)
        omega=(products@self.omega_num)/torch.clamp(products@self.omega_den,min=.25)*.02
        heading=heading+(heading@self.perp)*omega
        heading=heading/(.5+.5*(heading*heading)@self.norm2)
        # Sensor-match-only position updates: no commanded motion is counted as
        # travelled distance or waypoint progress when feet slip.
        prior=xy
        ranges=obs@self.o_ranges;valid=obs@self.o_valid;gravity=obs@self.o_gravity
        pc=self.image(rgb)@self.rgb_proj+self.rgb_proj_bias
        visual=torch.cat((pc,gravity),1)
        features=torch.cat((ranges*valid,valid,visual,(visual*visual)@self.visual_norm_weight,
                            prior,(prior*prior)@self.norm2,heading),1)
        cost=F.linear(features,self.fused_bank.T,self.fused_bias)+(ranges*ranges*valid)@self.query_square_weight
        cost=torch.clamp(cost,min=0)
        weight=self.one/(1+cost);weight=weight*weight;weight=weight*weight
        total=weight@self.bank_ones;weights=weight/torch.clamp(total,min=1e-12)
        matched=weights@self.pose_labels
        fresh=torch.clamp(F.linear(sensor_meta,self.fresh_weight,self.fresh_bias),0,1)
        quality=torch.clamp(total*10000,0,1)
        correction=torch.clamp(matched-prior,-.06,.06)
        evidence=fresh*quality
        pose=prior+correction*evidence
        index=state@self.s_index
        lookup=torch.clamp(index,0,self.path_count-1)
        onehot=torch.clamp(F.linear(F.relu(F.linear(lookup,self.path_encode,self.path_encode_bias)),self.path_decode,self.path_decode_bias),0,1)
        target=onehot@self.path_points
        delta=target-pose
        arrival=torch.clamp((.24**2-(delta*delta)@self.norm2)*10000,0,1)*evidence
        next_index=torch.clamp(index+arrival,0,self.path_count)
        # The next control step follows the new index. No external path cursor.
        local=torch.cat((delta*heading,delta*(heading@self.perp)),1)@self.local_sum
        wall=weights@self.wall_bank
        radial=torch.cat([ranges*12 for _ in range(self.K)],1)
        hit=torch.clamp((radial-self.ray_low)*30,0,1)*torch.clamp((self.ray_high-radial)*30,0,1)
        hit=hit*torch.cat([valid*wall for _ in range(self.K)],1)
        score=F.linear(torch.cat((local,hit),1),self.all_score_weight,self.candidate_bias[0])
        count=torch.clamp((score@self.pair_compare)*100000+.5,0,1)@self.pair_sum
        chosen=torch.clamp((count-(self.K-.6))*10,0,1)
        command=(chosen@self.candidate_commands)*quality
        complete=torch.clamp(F.linear(next_index,self.complete_weight,self.complete_bias),0,1)
        command=command*(1-complete)
        actions,phase=self.motion.step_phase(obs,rgb,state,sensor_meta,command)
        end=complete*fresh*seen
        next_state=torch.cat((phase,pose,heading,next_index,F.linear(state,self.constant_seen_weight,self.constant_seen_bias),command,state@self.zeros_tail),1)
        return actions,next_state,start,end
