# SPDX-License-Identifier: Apache-2.0
"""Function-preserving channel expansion of the complete dense RGB Detector.

Net2Wider-style channel replication/divided outgoing weights, no source neuron
removed. Training-only channel dropout breaks replica symmetry. Initial F32
rounding and later trained capability require separate measured validation.
"""
import torch
from torch import nn
from torch.nn import functional as F

from sim.v9.train_football_detector import DenseFootballDetector


class ExpandedFeatures(nn.Sequential):
    def __init__(self,*layers,dropout=.05):super().__init__(*layers);self.dropout=dropout
    def forward(self,x):
        for layer in self:
            x=layer(x)
            if self.training and isinstance(layer,nn.ReLU) and self.dropout:x=F.dropout2d(x,p=self.dropout,training=True)
        return x


class WideDenseFootballDetector(DenseFootballDetector):
    def __init__(self,width_multiplier=5,*,initialize=None,dropout=.05):
        super().__init__()
        if width_multiplier<1 or int(width_multiplier)!=width_multiplier:raise ValueError('integer channel expansion only')
        source=DenseFootballDetector().eval()
        if initialize is not None:source.load_state_dict(initialize)
        incoming=torch.arange(3);layers=[]
        def widened(layer,outgoing):
            result=nn.Conv2d(len(incoming),len(outgoing),layer.kernel_size,stride=layer.stride,padding=layer.padding,dilation=layer.dilation,bias=True)
            copies=torch.bincount(incoming,minlength=layer.in_channels).float()
            with torch.no_grad():
                result.weight.copy_(layer.weight.detach()[outgoing][:,incoming]/copies[incoming][None,:,None,None]);result.bias.copy_(layer.bias.detach()[outgoing])
            return result
        for layer in source.features:
            if isinstance(layer,nn.Conv2d):
                outgoing=torch.arange(layer.out_channels*width_multiplier)%layer.out_channels
                layers.append(widened(layer,outgoing));incoming=outgoing
            else:layers.append(nn.ReLU())
        self.features=ExpandedFeatures(*layers,dropout=dropout)
        self.center=widened(source.center,torch.arange(1));self.box_heads=nn.ModuleList(widened(head,torch.arange(1)) for head in source.box_heads)
        self.width_multiplier=width_multiplier
