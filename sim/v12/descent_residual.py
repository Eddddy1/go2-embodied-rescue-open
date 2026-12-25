# SPDX-License-Identifier: Apache-2.0
"""A bounded, posture-gated residual over the frozen Go2 phase actor."""
from pathlib import Path

import torch
from torch import nn

from sim.v9.export_phase_startup import load_phase_actor


class DescentResidual(nn.Module):
    def __init__(self,actor_path:Path,amplitude=.4):
        super().__init__()
        self.base,mean,std=load_phase_actor(actor_path)
        self.base.requires_grad_(False)
        self.register_buffer('mean',mean)
        self.register_buffer('std',std)
        self.register_buffer('home',torch.tensor([[-.1,0,0,.1,0,0]*2])/.35)
        order=[3,4,5,0,1,2,9,10,11,6,7,8]
        self.register_buffer('permutation',torch.eye(12)[order])
        self.register_buffer('pitch',torch.eye(47)[:,3:4].contiguous())
        self.residual=nn.Linear(128,12)
        nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
        self.amplitude=float(amplitude)

    def forward(self,native_obs):
        hidden=self.base[:-1]((native_obs-self.mean)/self.std)
        raw=self.base[-1](hidden)
        baseline=torch.clamp((raw+self.home)@self.permutation,-1,1)
        gate=torch.clamp(((native_obs@self.pitch)-.04)/.08,0,1)
        delta=self.amplitude*torch.tanh(self.residual(hidden))*gate
        # Output remains in native policy coordinates. The physics adapter
        # maps this to official order and enforces the real [-1,1] limit.
        return (baseline+delta)@self.permutation.T-self.home
