# SPDX-License-Identifier: Apache-2.0
"""Complete source MoE using the public loader's arithmetic operators.

All learned weights are retained. The 2048-wide expert backbone is partitioned
into eight exact256-row blocks; no neuron is removed. Softmax uses stable
sigmoid odds. L2 uses L1 preconditioning plus a Newton inverse square root;
its finite-precision difference must be measured, never called bitwise lossless.
This core still needs history_after450 and is not an Agent submission.
"""
from pathlib import Path
import argparse
import json
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def copied_linear(weight,bias):
    layer=nn.Linear(weight.shape[1],weight.shape[0])
    with torch.no_grad():layer.weight.copy_(weight);layer.bias.copy_(bias)
    return layer


class AllowedSoftmax(nn.Module):
    def __init__(self,packed=False):
        super().__init__();self.packed=bool(packed)
        for n in (8,4,2):
            if not self.packed:
                self.register_buffer(f'left{n}',torch.eye(n)[:,::2].contiguous())
                self.register_buffer(f'right{n}',torch.eye(n)[:,1::2].contiguous())
            else:
                # Encode each pair as [a-b,b,-b], then reconstruct max(a,b)
                # from three nonnegative values. Only fixed arithmetic is
                # regrouped; no source neuron or learned weight is removed.
                k=n//2;encode=torch.zeros(3*k,n);decode=torch.zeros(k,3*k)
                for i in range(k):
                    encode[i,2*i]=1;encode[i,2*i+1]=-1
                    encode[k+i,2*i+1]=1;encode[2*k+i,2*i+1]=-1
                    decode[i,i]=decode[i,k+i]=1;decode[i,2*k+i]=-1
                self.register_buffer(f'encode{n}',encode)
                self.register_buffer(f'encode_bias{n}',torch.zeros(3*k))
                self.register_buffer(f'decode{n}',decode)
                self.register_buffer(f'decode_bias{n}',torch.zeros(k))
    def forward(self,value):
        largest=value
        for n in (8,4,2):
            if self.packed:
                largest=F.linear(F.relu(F.linear(largest,getattr(self,f'encode{n}'),getattr(self,f'encode_bias{n}'))),
                                 getattr(self,f'decode{n}'),getattr(self,f'decode_bias{n}'))
            else:
                a=largest@getattr(self,f'left{n}');b=largest@getattr(self,f'right{n}')
                largest=F.relu(a-b)+b
        shifted=value-largest
        odds=torch.sigmoid(shifted)/torch.sigmoid(0.-shifted)
        return odds/(odds.mean(dim=1,keepdim=True)*8.)


class AllowedL2(nn.Module):
    def __init__(self,profile='legacy'):
        super().__init__();self.profile=profile
        if profile=='legacy':knots=np.array([1/32,1/16,1/8,1/4,1/2,1.],np.float32);self.newton_steps=3
        elif profile=='fine64_one':knots=np.geomspace(1/32,1.,65,dtype=np.float32);self.newton_steps=1
        elif profile=='fine16_two':knots=np.geomspace(1/32,1.,17,dtype=np.float32);self.newton_steps=2
        else:raise ValueError('unknown L2 arithmetic profile')
        values=1/np.sqrt(knots);slopes=np.diff(values)/np.diff(knots);delta=np.r_[slopes[0],np.diff(slopes)]
        self.register_buffer('knots',torch.tensor(knots[:-1][None]));self.register_buffer('slopes',torch.tensor(delta[:,None]))
        self.register_buffer('ones',torch.ones(1,len(knots)-1));self.initial=float(values[0])
        if profile!='legacy':
            self.register_buffer('knot_bias',torch.tensor(-knots[:-1]));self.register_buffer('initial_bias',torch.tensor([self.initial]))
    def forward(self,value):
        absolute=F.relu(value)+F.relu(0.-value)
        l1=(absolute.mean(dim=1,keepdim=True)*32.).clamp_min(1e-12)
        u=value/l1;n=(u*u).mean(dim=1,keepdim=True)*32.
        r=(self.initial+F.relu(n@self.ones-self.knots)@self.slopes if self.profile=='legacy' else
           F.linear(F.relu(F.linear(n,self.ones.T,self.knot_bias)),self.slopes.T,self.initial_bias))
        for _ in range(self.newton_steps):r=r*(1.5-.5*n*r*r)
        limit=l1/1e-12;r=r-F.relu(r-limit)
        return u*r


class FullMoEAllowedCore(nn.Module):
    def __init__(self,source,*,compatibility_math=True,normalization_profile='legacy',packed_softmax=False):
        super().__init__();self.compatibility_math=compatibility_math
        phase_source=hasattr(source,'encoder')
        history_norm=source.history_norm if phase_source else source.actor_obs_normalizer
        single_norm=source.single_norm if phase_source else source.single_obs_normalizer
        if history_norm.original_name!='Identity' or single_norm.original_name!='Identity':raise ValueError('source normalizers require explicit adaptation')
        params={}
        for name,value in source.named_parameters():
            if phase_source:
                name=('student_moe_encoder.'+name.removeprefix('encoder.')) if name.startswith('encoder.') else ('actor.network.'+name.removeprefix('actor.')) if name.startswith('actor.') else name
            params[name]=value
        self.motion_state_dimensions=params['actor.network.0.weight'].shape[1]-77
        if self.motion_state_dimensions not in (0,4):raise ValueError('unexpected full actor input width')
        p='student_moe_encoder.moe.'
        def linear(name):return copied_linear(params[name+'.weight'],params[name+'.bias'])
        b=p+'experts.backbone.network.'
        self.backbone=nn.Sequential(linear(b+'0'),nn.ELU(),linear(b+'2'),nn.ELU())
        hidden_w,hidden_b=params[b+'4.weight'],params[b+'4.bias']
        project_w,project_b=params[p+'experts.experts.weight'],params[p+'experts.experts.bias']
        if tuple(hidden_w.shape)!=(2048,256) or tuple(project_w.shape)!=(256,256,1):raise ValueError('unexpected full source expert dimensions')
        self.branch_hidden=nn.ModuleList([copied_linear(hidden_w[i*256:(i+1)*256],hidden_b[i*256:(i+1)*256]) for i in range(8)])
        self.branch_projection=nn.ModuleList([copied_linear(project_w[i*32:(i+1)*32,:,0],project_b[i*32:(i+1)*32]) for i in range(8)])
        g=p+'gating_network.0.network.'
        self.gate=nn.Sequential(linear(g+'0'),nn.ELU(),linear(g+'2'),nn.ELU(),linear(g+'4'),nn.ELU(),linear(g+'6'))
        self.actor=nn.Sequential(linear('actor.network.0'),nn.ELU(),linear('actor.network.2'),nn.ELU(),linear('actor.network.4'),nn.ELU(),linear('actor.network.6'))
        self.softmax=AllowedSoftmax(packed=packed_softmax);self.norm=AllowedL2(normalization_profile)
        for i in range(8):self.register_buffer(f'select{i}',torch.eye(8)[:,i:i+1].contiguous())
        self.register_buffer('gate_expand',torch.eye(8).repeat_interleave(32,dim=1))
        self.register_buffer('expert_sum',torch.eye(32).repeat(8,1))
        recovered={}
        for i in (0,2):
            recovered[b+str(i)+'.weight']=self.backbone[i].weight;recovered[b+str(i)+'.bias']=self.backbone[i].bias
        recovered[b+'4.weight']=torch.cat([x.weight for x in self.branch_hidden]);recovered[b+'4.bias']=torch.cat([x.bias for x in self.branch_hidden])
        recovered[p+'experts.experts.weight']=torch.cat([x.weight for x in self.branch_projection]).unsqueeze(-1)
        recovered[p+'experts.experts.bias']=torch.cat([x.bias for x in self.branch_projection])
        for i in (0,2,4,6):
            for suffix in ('weight','bias'):
                recovered[g+str(i)+'.'+suffix]=getattr(self.gate[i],suffix)
                recovered['actor.network.'+str(i)+'.'+suffix]=getattr(self.actor[i],suffix)
        if set(recovered)!=set(params):raise ValueError('source parameter coverage incomplete')
        if not all(torch.equal(recovered[k],params[k]) for k in params):raise ValueError('source parameters were changed')
        self.source_parameter_count=sum(x.numel() for x in params.values())

    def forward(self,obs,history_after,motion_state=None):
        feature=self.backbone(history_after);logits=self.gate(history_after)
        weights=self.softmax(logits) if self.compatibility_math else torch.softmax(logits,dim=1)
        terms=[]
        for i,(hidden,projection) in enumerate(zip(self.branch_hidden,self.branch_projection)):
            terms.append(projection(F.elu(hidden(feature))))
        total=(torch.cat(terms,dim=1)*(weights@self.gate_expand))@self.expert_sum
        latent=self.norm(total) if self.compatibility_math else F.normalize(total,dim=1,eps=1e-12)
        actor_input=torch.cat((latent,obs,motion_state),dim=1) if self.motion_state_dimensions else torch.cat((latent,obs),dim=1)
        return self.actor(actor_input)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    source=torch.jit.load(str(a.source),map_location='cpu').eval();core=FullMoEAllowedCore(source).eval()
    torch.save({'model':core.state_dict(),'source':str(a.source.resolve()),'source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest()},a.output/'core.pt')
    args=(torch.zeros(1,45),torch.zeros(1,450));names=['single_obs','history_after']
    if core.motion_state_dimensions:args=args+(torch.zeros(1,4),);names+=['motion_state']
    torch.onnx.export(core,args,a.output/'core.raw.onnx',input_names=names,output_names=['raw_native_actions'],
        dynamic_axes={name:{0:'batch'} for name in names+['raw_native_actions']},opset_version=17,dynamo=False)
    info={'status':'FULL_SOURCE_OPERATOR_COMPATIBILITY_CORE_NOT_AGENT','source':str(a.source.resolve()),'source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest(),
        'parameters':sum(x.numel() for x in core.parameters()),'source_parameters':core.source_parameter_count,
        'motion_state_dimensions':core.motion_state_dimensions,
        'all_source_learned_parameter_values_equal':True,'expert_backbone_features_retained':2048,'experts':8,
        'input':'current45 and history_after450; still needs32-state adapter','numerical_fidelity':'not yet validated; L2 approximation must be measured'}
    (a.output/'manifest.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2))


if __name__=='__main__':main()
