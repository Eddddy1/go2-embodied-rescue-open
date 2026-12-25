# SPDX-License-Identifier: Apache-2.0
"""v12 single-ONNX agent: support exploration, slope residual, finish head, v2 lifecycle.

Inputs are the documented go2-agent-v2 contract; every decision uses only the
contract tensors. The finish head and lifecycle slots live inside the graph so
the caller supplies no route, pose, map or evaluator state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn
from torch.nn import functional as F

from sim.v9.compact_onnx import compact_affine_graph
from sim.v12.support_perception import SupportPerception
from sim.v12.visual_primitive_agent import VisualPrimitiveAgent


class FinishPerception(nn.Module):
    """Four-way finish-marker head: none / left / centre / right."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
            nn.Linear(64, 4))

    def forward(self, rgb):
        return self.image(rgb)


class VisualFinishAgent(VisualPrimitiveAgent):
    def __init__(self, actor_path, perception, finish, *, slope_support=None, support_margin=6.,
                 speed=.28, finish_threshold=1.0, confirmation=3):
        super().__init__(actor_path, perception, slope_support=slope_support,
                         support_margin=support_margin, speed=speed)
        self.finish = finish.eval()
        for parameter in self.finish.parameters():
            parameter.requires_grad_(False)
        self.finish_threshold = float(finish_threshold)
        self.confirmation = int(confirmation)
        eye = torch.eye(32)
        self.register_buffer("finish_counter", eye[:, 24:25].contiguous())
        self.register_buffer("finish_latch", eye[:, 25:26].contiguous())
        self.register_buffer("start_latch", eye[:, 26:27].contiguous())
        self.register_buffer("zero", torch.zeros(1, 1))
        self.register_buffer("one", torch.ones(1, 1))
        self.register_buffer("counter_out", eye[24:25].t().contiguous())
        self.register_buffer("latch_out", eye[25:26].t().contiguous())
        self.register_buffer("start_out", eye[26:27].t().contiguous())
        self.register_buffer("left_bin", torch.tensor([[0., 1., 0., 0.]]))
        self.register_buffer("right_bin", torch.tensor([[0., 0., 0., 1.]]))
        self.register_buffer("meta_rgb_age", torch.eye(8)[:, :1])
        self.register_buffer("meta_rgb_valid", torch.eye(8)[:, 2:3])

    def forward(self, obs, rgb, state, sensor_meta):
        command, next_extra, sensor_ok = super().policy_step(obs, rgb, state, sensor_meta)

        logits = self.finish(rgb)
        probability = F.softmax(logits, dim=1)
        score = logits[:, 1:].max(dim=1, keepdim=True).values - logits[:, :1]
        fresh = torch.clamp((.01 - sensor_meta @ self.meta_rgb_age) * 100, 0, 1) * (sensor_meta @ self.meta_rgb_valid)
        detected = torch.clamp((score - self.finish_threshold) * 10, 0, 1) * fresh
        counter = torch.clamp(state @ self.finish_counter + detected, 0, 4.)
        end = torch.clamp((counter - (self.confirmation - 1)) * 10, 0, 1)
        latch = torch.clamp(torch.maximum(state @ self.finish_latch, end), 0, 1)
        started = torch.clamp(state @ self.start_latch, 0, 1)
        episode_start = 1 - started
        episode_end = latch

        visible = torch.clamp((score - self.finish_threshold) * 10, 0, 1)
        direction = probability @ self.left_bin.t() - probability @ self.right_bin.t()
        drive = torch.clamp(visible * .70, 0, 1)
        ranges = torch.clamp(12 * (obs @ self.distance), 0, 4)
        valid = obs @ self.valid
        very_near = torch.clamp((torch.relu(.15 - ranges) * valid) @ self.all_rays * 100, 0, 1)
        front_risk = torch.clamp((torch.relu(.24 - ranges) * valid) @ self.front_guard * 100, 0, 1)
        approach = latch * (1 - very_near) * (1 - front_risk)
        command = torch.cat((torch.maximum(command[:, :1], torch.maximum(drive * .20, approach * .22)),
                             command[:, 1:2],
                             torch.clamp(command[:, 2:3] - .35 * visible * direction, -.6, .6)), dim=1)
        actions, motion_state = self.motion.step_motion(obs, rgb, state, sensor_meta, command)
        if self.slope_support is not None:
            gravity = obs @ self.gravity
            uphill = torch.clamp(((gravity @ self.pitch_axis) - .07) / .11, 0, 1) * sensor_ok
            actions = torch.clamp(actions + uphill * self.slope_support(obs, state), -1, 1)

        lifecycle = (counter @ self.counter_out.t() + latch @ self.latch_out.t()
                     + torch.ones_like(episode_start) @ self.start_out.t())
        return actions, motion_state + next_extra + lifecycle, episode_start, episode_end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--perception", type=Path, required=True)
    parser.add_argument("--finish", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-estimator", type=Path)
    parser.add_argument("--ramp-feedback", type=Path)
    parser.add_argument("--margin", type=float, default=6.)
    parser.add_argument("--speed", type=float, default=.28)
    parser.add_argument("--finish-threshold", type=float, default=1.)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if bool(args.support_estimator) != bool(args.ramp_feedback):
        parser.error("support estimator and feedback must be supplied together")
    torch.set_num_threads(1)
    perception = SupportPerception()
    perception.load_state_dict(torch.load(args.perception, map_location="cpu", weights_only=True)["model"])
    finish = FinishPerception()
    finish.load_state_dict(torch.load(args.finish, map_location="cpu", weights_only=True)["model"])
    slope = None
    if args.support_estimator:
        from sim.v9.export_corridor_agent import SlopeSupport
        from sim.v9.support_estimator import SupportEstimator
        slope = SlopeSupport(SupportEstimator(args.support_estimator),
                             json.loads(args.ramp_feedback.read_text())["best"]["params"])
    model = VisualFinishAgent(args.actor, perception, finish, slope_support=slope,
                              support_margin=args.margin, speed=args.speed,
                              finish_threshold=args.finish_threshold).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name("agent_uncompacted.onnx")
    examples = (torch.zeros((1, 189)), torch.zeros((1, 3, 64, 64)),
                torch.zeros((1, 32)), torch.zeros((1, 8)))
    torch.onnx.export(
        model, examples, raw, input_names=["obs", "rgb", "state", "sensor_meta"],
        output_names=["actions", "next_state", "episode_start", "episode_end"],
        dynamic_axes={name: {0: "batch"} for name in
                      ("obs", "rgb", "state", "sensor_meta", "actions", "next_state",
                       "episode_start", "episode_end")},
        opset_version=17, dynamo=False)
    graph = onnx.load(raw)
    graph.graph.initializer.append(numpy_helper.from_array(np.array(0, np.float32), "primitive_zero"))
    for node in graph.graph.node:
        if node.op_type == "Neg":
            node.op_type = "Sub"
            node.input.insert(0, "primitive_zero")
    graph = compact_affine_graph(graph, combine_projections=True)
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    entry = graph.metadata_props.add()
    entry.key = "go2_contract"
    entry.value = json.dumps(contract, separators=(",", ":"))
    onnx.checker.check_model(graph)
    onnx.save(graph, args.output)
    report = {"status": "DEVELOPMENT_AGENT_V2", "model": str(args.output.resolve()),
              "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "nodes": len(graph.graph.node),
              "actor": str(args.actor.resolve()), "actor_sha256": hashlib.sha256(args.actor.read_bytes()).hexdigest(),
              "perception": str(args.perception.resolve()),
              "perception_sha256": hashlib.sha256(args.perception.read_bytes()).hexdigest(),
              "finish": str(args.finish.resolve()), "finish_sha256": hashlib.sha256(args.finish.read_bytes()).hexdigest(),
              "finish_threshold": args.finish_threshold, "state_slots_used": 32,
              "scope": "local sensor-driven exploration with finish-marker end; not official scoring"}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
