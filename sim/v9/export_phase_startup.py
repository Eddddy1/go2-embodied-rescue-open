# SPDX-License-Identifier: Apache-2.0
"""Adapt the frozen 47-input Go2 phase actor to the v9 startup diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import onnx
from onnx import numpy_helper
import torch
from torch import nn

from sim.v9.teacher_adapter import OFFICIAL_TO_LEGACY
from sim.v9.train_standard_agent import export_agent


def load_phase_actor(path):
    proto = onnx.load(str(path))
    values = {tensor.name: torch.from_numpy(numpy_helper.to_array(tensor).copy())
              for tensor in proto.graph.initializer}
    actor = nn.Sequential(nn.Linear(47, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                          nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))
    with torch.no_grad():
        for index in (0, 2, 4, 6):
            actor[index].weight.copy_(values[f"actor.mlp.{index}.weight"])
            actor[index].bias.copy_(values[f"actor.mlp.{index}.bias"])
    actor.requires_grad_(False)
    divider = next(node for node in proto.graph.node
                   if node.op_type == "Div" and node.input[1] in values
                   and values[node.input[1]].shape == (1, 47))
    return actor, values["actor.obs_normalizer._mean"], values[divider.input[1]]


class V9PhaseStartup(nn.Module):
    def __init__(self, source, *, speed, period_s, settle_s, use_input_command=False):
        super().__init__()
        self.actor, mean, std = load_phase_actor(source)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

        # Convert the scaled v9 fields and FR/FL/RR/RL order to native 47-D input.
        observation = torch.zeros(189, 47)
        observation[:6, :6] = torch.diag(torch.tensor([4.0] * 3 + [1.0] * 3))
        for offset, destination, scale in ((9, 11, 1.0), (21, 23, 20.0), (33, 35, 1.0)):
            for native, official in enumerate(OFFICIAL_TO_LEGACY):
                observation[offset + official, destination + native] = scale
        native_home_shift = torch.tensor([-0.1, 0.0, 0.0, 0.1, 0.0, 0.0] * 2)
        bias = torch.zeros(1, 47)
        bias[0, 11:23] = -native_home_shift
        bias[0, 35:47] = -native_home_shift / 0.35
        permutation = torch.eye(12)[OFFICIAL_TO_LEGACY, :]
        self.register_buffer("observation", observation)
        self.register_buffer("observation_bias", bias)
        self.register_buffer("native_to_official", permutation)
        self.register_buffer("action_home_shift", native_home_shift / 0.35)

        front = torch.zeros(189, 1)
        valid = torch.zeros(189, 1)
        front[45 + 34:45 + 39] = 0.2
        valid[117 + 34:117 + 39] = 0.2
        self.register_buffer("front", front)
        self.register_buffer("valid", valid)
        drive_axis = torch.zeros(1, 47)
        drive_axis[0, 6] = speed
        self.register_buffer("drive_axis", drive_axis)
        command_input = torch.zeros(189, 3)
        command_input[6:9] = torch.eye(3)
        native_command = torch.zeros(3, 47)
        native_command[:, 6:9] = torch.eye(3)
        self.register_buffer("command_input", command_input)
        self.register_buffer("native_command", native_command)
        self.register_buffer("command_norm_weights", torch.ones(3, 1))

        # Slots are sin, cos, elapsed settling time, and previous phase enable.
        slots = torch.eye(32)
        self.register_buffer("phase_slots", slots[:, :2].contiguous())
        self.register_buffer("clock_slot", slots[:, 2:3].contiguous())
        self.register_buffer("enabled_slot", slots[:, 3:4].contiguous())
        phase_input = torch.zeros(2, 47)
        phase_input[:, 9:11] = torch.eye(2)
        self.register_buffer("phase_input", phase_input)
        angle = 2 * math.pi * 0.02 / period_s
        sine, cosine = math.sin(angle), math.cos(angle)
        self.register_buffer("phase_rotation", torch.tensor([[cosine, -sine], [sine, cosine]]))
        self.register_buffer("initial_phase", torch.tensor([[sine, cosine]]))
        imu_valid = torch.zeros(8, 1)
        imu_valid[6, 0] = 1.0
        self.register_buffer("imu_valid", imu_valid)
        self.register_buffer("rgb_dependency", torch.zeros(3, 1))
        self.settle_s = settle_s
        self.speed = speed
        self.use_input_command = use_input_command
        self.output_projection_folded = False

    def fold_action_projection(self):
        """Put the final layer directly in official joint order and centering."""
        if self.output_projection_folded:
            return
        final = self.actor[-1]
        with torch.no_grad():
            final.weight.copy_(self.native_to_official.T @ final.weight)
            final.bias.copy_((final.bias + self.action_home_shift) @ self.native_to_official)
        self.output_projection_folded = True

    def forward(self, obs, rgb, state, sensor_meta):
        command = obs @ self.command_input if self.use_input_command else None
        return self.step_motion(obs, rgb, state, sensor_meta, command)

    def step_motion(self, obs, rgb, state, sensor_meta, command, short_settle=None):
        clock = state @ self.clock_slot
        imu_ready = sensor_meta @ self.imu_valid
        settled = torch.clamp((clock - (self.settle_s - 0.02)) / 0.02, 0, 1)
        if short_settle is not None:
            short_ready = torch.clamp(clock / 0.02, 0, 1)
            settled = settled + short_settle * (short_ready - settled)
        if self.use_input_command:
            command = command * settled * imu_ready
            native_drive = command @ self.native_command
            speed = (torch.relu(command) + torch.relu(command * -1.0)) @ self.command_norm_weights
        else:
            clearance = torch.clamp((obs @ self.front - 0.06) / 0.06, 0, 1)
            clear = clearance * torch.clamp((obs @ self.valid) / 0.6, 0, 1)
            drive = settled * clear * imu_ready
            native_drive = drive @ self.drive_axis
            speed = self.speed * drive
        moving = torch.clamp((speed - 0.09) / 0.01, 0, 1)
        phase = state @ self.phase_slots * moving
        native_obs = obs @ self.observation + self.observation_bias
        native_obs = native_obs + native_drive + phase @ self.phase_input
        raw = self.actor((native_obs - self.mean) / self.std)
        actions = raw if self.output_projection_folded else (raw + self.action_home_shift) @ self.native_to_official
        actions = torch.clamp(actions + rgb.mean(dim=(2, 3)) @ self.rgb_dependency, -1, 1)
        next_phase = (phase @ self.phase_rotation
                      + (1 - state @ self.enabled_slot) * self.initial_phase) * moving
        next_clock = torch.clamp(clock + 0.02 * imu_ready, 0, self.settle_s + 0.02)
        if short_settle is not None:
            short_clock = torch.clamp(clock + 0.02 * imu_ready, 0, 0.04)
            next_clock = next_clock + short_settle * (short_clock - next_clock)
        next_state = (next_phase @ self.phase_slots.T + next_clock @ self.clock_slot.T
                      + moving @ self.enabled_slot.T)
        return actions, next_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--period-s", type=float, default=0.6)
    parser.add_argument("--settle-s", type=float, default=0.8)
    parser.add_argument("--use-input-command", action="store_true",
                        help="use the contract command slots for local locomotion tests")
    args = parser.parse_args()
    if min(args.speed, args.period_s, args.settle_s) <= 0:
        parser.error("speed, period and settling time must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    model = V9PhaseStartup(args.source, speed=args.speed, period_s=args.period_s,
                           settle_s=args.settle_s, use_input_command=args.use_input_command).eval()
    path = args.output / "agent_candidate.onnx"
    export_agent(model, args.contract, path)
    report = {
        "source": str(args.source.resolve()),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "speed_mps": args.speed, "period_s": args.period_s, "settle_s": args.settle_s,
        "scope": ("frozen locomotion actor driven by input command slots"
                  if args.use_input_command else
                  "frozen phase actor with v9 joint order, observation scaling, and live clearance"),
    }
    (args.output / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
