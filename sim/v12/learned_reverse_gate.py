# SPDX-License-Identifier: Apache-2.0
"""Zero-initialized learned reverse extension of the frozen805 GRU navigation.

This module does not implement a route, FSM, or repair-policy selector. It keeps
the archived805 normalization, full GRU26, positive-velocity affine, and protocol.
The sole new trainable component is context292 -> reverse_logit1. Its clipped
value interpolates original vx toward-.25 without changing vy/yaw or state32.
Use forward_with_reverse_logits for a BCEWithLogits auxiliary loss: the clipped
forward path has zero gradient at negative logits and must not be its only loss.
"""
from pathlib import Path
import hashlib
import importlib.util
import math
import os

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
ARCHIVED_DEFINITION = Path(os.environ.get('GO2_REVERSE_NAV_DEFINITION', ROOT/'artifacts/moe/full_source_heading_agent_v3/full_source_navigation.py'))
ARCHIVED_SHA256 = 'c8474f7be8d6b0fe0499fafa85dbfce4a9bb64865d5a3a0549d2cfedcec76322'


def load_archived_definition():
    if hashlib.sha256(ARCHIVED_DEFINITION.read_bytes()).hexdigest() != ARCHIVED_SHA256:
        raise ValueError('805 archived navigation definition hash changed')
    spec = importlib.util.spec_from_file_location('_go2_frozen805_navigation', ARCHIVED_DEFINITION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_legacy = load_archived_definition()


def reverse_command(base_command, reverse_logit, forward_weight, reverse_bias):
    """g0 reproduces base; g1 sets vx-.25, preserving the other two commands."""
    gate = torch.clamp(reverse_logit, 0., 1.)
    return base_command - gate * F.linear(base_command, forward_weight, reverse_bias)


class ReverseGateNavigationSequence(_legacy.DirectNavigationSequence):
    """Trainable sequence, original parameter names retained for warm start."""
    def __init__(self, mean=None, scale=None, *, relative_heading=True):
        if not relative_heading:
            raise ValueError('this candidate preserves the805 heading-conditioned ABI')
        super().__init__(mean, scale, relative_heading=True)
        self.reverse_gate = nn.Linear(292, 1)
        nn.init.zeros_(self.reverse_gate.weight)
        nn.init.zeros_(self.reverse_gate.bias)
        self.register_buffer('reverse_forward_weight', torch.diag(torch.tensor([1., 0., 0.])))
        self.register_buffer('reverse_bias', torch.tensor([.25, 0., 0.]))

    @classmethod
    def from_805_checkpoint(cls, checkpoint):
        checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=True) if isinstance(checkpoint, (str, Path)) else checkpoint
        if not checkpoint.get('configuration', {}).get('relative_heading', False):
            raise ValueError('expected original heading-v3 checkpoint')
        model = cls()
        missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
        expected = {'reverse_gate.weight', 'reverse_gate.bias', 'reverse_forward_weight', 'reverse_bias'}
        if set(missing) != expected or unexpected:
            raise ValueError(f'not an exact805 warm start: missing={missing}, unexpected={unexpected}')
        return model

    def forward_with_reverse_logits(self, features):
        x = torch.clamp((features-self.mean)/self.scale, -5, 5)
        hidden, _ = self.gru(x)
        context = torch.cat((x, hidden), dim=-1)
        base = F.linear(torch.sigmoid(self.command_head(context)), self.command_affine_weight, self.command_bias)
        reverse_logit = self.reverse_gate(context)
        command = reverse_command(base, reverse_logit, self.reverse_forward_weight, self.reverse_bias)
        return command, self.goal_head(context).squeeze(-1), self.stage_head(hidden), self.velocity_head(context), reverse_logit.squeeze(-1)

    def forward(self, features):
        return self.forward_with_reverse_logits(features)[:4]


class ReverseGateHeadingAgent(_legacy.FullSourceHeadingAgent):
    """Same legal four inputs, same state32, complete original motion and RGB."""
    def __init__(self, motion, image_weights, sequence):
        super().__init__(motion, image_weights, sequence)
        self.reverse_gate = nn.Linear(292, 1)
        self.reverse_gate.load_state_dict(sequence.reverse_gate.state_dict())
        self.register_buffer('reverse_forward_weight', sequence.reverse_forward_weight.detach().clone())
        self.register_buffer('reverse_bias', sequence.reverse_bias.detach().clone())

    def forward(self, obs, rgb, state, sensor_meta):
        phase = state@self.phase_in
        heading = state@self.start_in
        x = torch.cat((obs, self.image(rgb), phase, sensor_meta, heading), dim=1)
        x = torch.clamp((x-self.mean)/self.scale, -5, 5)
        old = state@self.hidden_in
        r = torch.sigmoid(self.i_r(x)+self.h_r(old))
        z = torch.sigmoid(self.i_z(x)+self.h_z(old))
        n = torch.tanh(self.i_n(x)+r*self.h_n(old))
        hidden = (1-z)*n+z*old
        context = torch.cat((x, hidden), dim=1)
        base = F.linear(torch.sigmoid(self.command_head(context)), self.command_affine_weight, self.command_bias)
        command = reverse_command(base, self.reverse_gate(context), self.reverse_forward_weight, self.reverse_bias)
        coverage = torch.clamp((obs@self.valid_fraction)*10, 0, 1)
        lidar_fresh = torch.clamp((.18-sensor_meta@self.meta[:,1:2])*10, 0, 1)
        command = command*coverage*lidar_fresh
        evidence = torch.clamp((self.goal_head(context)-math.log(9.))*90, 0, 1)
        fresh = torch.clamp((.015-sensor_meta@self.meta[:,:1])*100, 0, 1)*torch.clamp(sensor_meta@self.meta[:,2:3], 0, 1)
        protocol = state@self.counter_in
        prior = torch.clamp(protocol-1, 0, 1)
        count = torch.clamp(prior+(4/3)*evidence-1, 0, 1)
        end = torch.clamp((count-(1-1/30))*30, 0, 1)*fresh
        next_protocol = 1+prior+fresh*(count-prior)-end
        start = 1-torch.clamp(protocol, 0, 1)
        products = (obs@self.heading_products_left)*(obs@self.heading_products_right)
        next_heading = heading+(products@self.heading_num)/torch.clamp(products@self.heading_den, min=.25)*self.motion.proprio_valid(sensor_meta)
        actions, next_phase = self.motion.step_phase(obs, rgb, state, sensor_meta, command)
        return actions, torch.cat((next_phase, hidden, next_protocol, next_heading), dim=1), start, end
