# SPDX-License-Identifier: Apache-2.0
"""Compact sensor-driven exploration with explicit motion primitives.

The terrain network and frozen gait are composed in one graph. No route, pose,
map, checkpoint, or evaluator state enters this module. Slots 24..31 are kept
free for goal/lifecycle memory rather than growing the old probe state machine.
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
from sim.v9.export_phase_startup import V9PhaseStartup
from sim.v9.train_standard_agent import export_agent
from sim.v12.support_perception import SupportPerception


class VisualPrimitiveAgent(nn.Module):
    def __init__(self, actor_path, perception, *, slope_support=None, support_margin=6., speed=.28):
        super().__init__()
        self.perception = perception
        self.slope_support = slope_support
        self.support_margin = float(support_margin)
        self.speed = float(speed)
        self.motion = V9PhaseStartup(actor_path, speed=speed, period_s=.6, settle_s=.8, use_input_command=True)
        self.motion.fold_action_projection()
        eye = torch.eye(32)
        self.register_buffer("confirmation_in", eye[:, 4:7])
        self.register_buffer("yaw_in", eye[:, 7:8])
        self.register_buffer("direction_in", eye[:, 8:9])
        self.register_buffer("scan_in", eye[:, 9:10])
        self.register_buffer("still_in", eye[:, 10:11])
        self.register_buffer("recovery_in", eye[:, 11:12])
        self.register_buffer("image_in", eye[:, 12:16])
        self.register_buffer("range_in", eye[:, 16:19])
        self.register_buffer("seen_in", eye[:, 19:20])
        self.register_buffer("command_in", eye[:, 20:23])
        self.register_buffer("standing_in", eye[:, 23:24])
        self.register_buffer("extra_out", eye[4:24])
        distance, valid = torch.zeros(189, 72), torch.zeros(189, 72)
        distance[45:117], valid[117:189] = torch.eye(72), torch.eye(72)
        self.register_buffer("distance", distance)
        self.register_buffer("valid", valid)
        sectors = torch.zeros(72, 5)
        for i, center in enumerate((18, 27, 36, 45, 54)):
            sectors[center - 3:center + 4, i] = 1 / 7
        self.register_buffer("sectors", sectors)
        self.register_buffer("center", torch.eye(5)[:, 2:3])
        self.register_buffer("left", torch.eye(5)[:, 4:5])
        self.register_buffer("right", torch.eye(5)[:, :1])
        self.register_buffer("front_three", torch.eye(5)[:, 1:4])
        self.register_buffer("sum_three", torch.ones(3, 1))
        self.register_buffer("sum_four", torch.ones(4, 1) / 4)
        self.register_buffer("central_support", torch.tensor([[0.], [1.], [0.]]))
        self.register_buffer("support_direction", torch.tensor([[-1.], [0.], [1.]]))
        front_guard = torch.zeros(72, 1)
        front_guard[27:46] = 1
        self.register_buffer("front_guard", front_guard)
        self.register_buffer("all_rays", torch.ones(72, 1))
        self.register_buffer("gravity", torch.eye(189)[:, 3:6])
        self.register_buffer("gyro", torch.eye(189)[:, :3])
        self.register_buffer("pitch_axis", torch.tensor([[-1.], [0.], [0.]]))
        self.register_buffer("upright_axis", torch.tensor([[0.], [0.], [-1.]]))
        self.register_buffer("meta_rgb_age", torch.eye(8)[:, :1])
        self.register_buffer("meta_scan_age", torch.eye(8)[:, 1:2])
        self.register_buffer("meta_rgb_valid", torch.eye(8)[:, 2:3])
        self.register_buffer("meta_imu_age", torch.eye(8)[:, 4:5])
        self.register_buffer("meta_joint_age", torch.eye(8)[:, 5:6])
        self.register_buffer("meta_imu_valid", torch.eye(8)[:, 6:7])
        self.register_buffer("meta_joint_valid", torch.eye(8)[:, 7:8])
        self.register_buffer("previous_forward", torch.tensor([[1.], [0.], [0.]]))

    def policy_step(self, obs, rgb, state, meta):
        scan_fresh = torch.clamp((.18 - meta @ self.meta_scan_age) / .08, 0, 1)
        rgb_fresh = torch.clamp((.18 - meta @ self.meta_rgb_age) / .08, 0, 1) * (meta @ self.meta_rgb_valid)
        body_ok = ((meta @ self.meta_imu_valid) * (meta @ self.meta_joint_valid)
                   * torch.clamp((.12 - meta @ self.meta_imu_age) * 10, 0, 1)
                   * torch.clamp((.12 - meta @ self.meta_joint_age) * 10, 0, 1))
        gravity = obs @ self.gravity
        upright = gravity @ self.upright_axis
        sensor_ok = body_ok * scan_fresh * rgb_fresh * torch.clamp((upright - .85) * 8, 0, 1)
        new_frame = torch.clamp((.01 - meta @ self.meta_rgb_age) * 100, 0, 1) * sensor_ok
        evidence = torch.clamp((self.perception.support_margin(obs, rgb) - self.support_margin) * 100, 0, 1)
        old_confirmation = state @ self.confirmation_in
        confirmation = ((1 - new_frame) * old_confirmation
                        + new_frame * torch.clamp(old_confirmation + 1, 0, 3) * evidence) * sensor_ok
        supported = torch.clamp((confirmation - 1.5) * 2, 0, 1) * evidence
        center_support = supported @ self.central_support
        support_turn = torch.clamp(supported @ self.support_direction, -1, 1)

        ranges = torch.clamp(12 * (obs @ self.distance), 0, 4)
        valid = obs @ self.valid
        coverage = valid @ self.sectors
        # Missing beams exert no wall pressure, but do not establish support.
        distances = (ranges * valid + 4 * (1 - valid)) @ self.sectors
        front = distances @ self.center
        left, right = distances @ self.left, distances @ self.right
        coverage3 = coverage @ self.front_three
        measured = torch.clamp(((coverage3 @ self.sum_three) - 2.6) * 4, 0, 1)
        observed_drive = measured * torch.clamp((front - .25) / .30, 0, 1)
        front_risk = torch.clamp((torch.relu(.24 - ranges) * valid) @ self.front_guard * 100, 0, 1)
        very_near = torch.clamp((torch.relu(.15 - ranges) * valid) @ self.all_rays * 100, 0, 1)

        image = F.avg_pool2d(rgb.mean(dim=1, keepdim=True), 32, 32).flatten(1)
        previous_image = state @ self.image_in
        change = image - previous_image
        image_change = (torch.relu(change) + torch.relu(-change)) @ self.sum_four
        scan_three = distances @ self.front_three
        delta_scan = scan_three - state @ self.range_in
        range_change = (torch.relu(delta_scan) + torch.relu(-delta_scan)) @ self.sum_three
        seen = state @ self.seen_in
        previous_forward = (state @ self.command_in) @ self.previous_forward
        still = (torch.clamp((.002 - image_change) * 500, 0, 1)
                 * torch.clamp((.04 - range_change) * 25, 0, 1) * seen
                 * torch.clamp((previous_forward - .08) * 10, 0, 1))
        still_timer = ((1 - new_frame) * (state @ self.still_in)
                       + new_frame * torch.clamp((state @ self.still_in) + .1 * still - .2 * (1 - still), 0, 2.))
        recovery_ready = torch.clamp((still_timer - .75) * 20, 0, 1)
        old_recovery = state @ self.recovery_in
        recovery_timer = torch.clamp(old_recovery + .02 * torch.clamp(recovery_ready + old_recovery * 100, 0, 1), 0, 4.)
        recovery = torch.clamp(recovery_timer * 100, 0, 1) * torch.clamp((3.5 - recovery_timer) * 100, 0, 1)
        recovery_timer = recovery_timer * torch.clamp((3.6 - recovery_timer) * 100, 0, 1)
        still_timer = still_timer * (1 - recovery)

        old_direction = state @ self.direction_in
        turn_preference = torch.clamp((left - right) * 2, -1, 1)
        tie = 1 - torch.clamp((torch.relu(turn_preference) + torch.relu(-turn_preference)) * 100, 0, 1)
        fallback = old_direction + torch.clamp((.1 - torch.relu(old_direction) - torch.relu(-old_direction)) * 10, 0, 1)
        choice = torch.clamp(turn_preference + tie * fallback, -1, 1)
        has_support = torch.clamp(supported @ self.sum_three, 0, 1)
        direction = torch.clamp((1 - has_support) * old_direction + has_support * choice, -1, 1)
        direction = direction + torch.clamp((.1 - torch.relu(direction) - torch.relu(-direction)) * 10, 0, 1)
        pivot_direction = torch.clamp(direction * 100, -1, 1)

        # Pivoting is bounded and uses measured clearance around the body; it
        # does not authorize forward motion into an unobserved corridor.
        established = torch.clamp((state @ self.standing_in) + has_support + measured, 0, 1) * sensor_ok
        scan_timer = torch.clamp((state @ self.scan_in) + .02 * (1 - has_support), 0, 12.) * (1 - has_support)
        look = ((1 - has_support) * (1 - measured) * torch.clamp((12. - scan_timer) * 100, 0, 1)
                * established * (1 - front_risk))
        wall_turn = .25 * (torch.relu(.65 - right) - torch.relu(.65 - left))
        visual_turn = .50 * support_turn * (1 - center_support)
        desired_turn = torch.clamp(visual_turn + .5 * look * pivot_direction + .50 * recovery * pivot_direction
                                   + wall_turn * center_support, -.55, .55)
        yaw_rate = -4 * ((obs @ self.gyro) * gravity) @ self.sum_three
        yaw_error = torch.clamp(.99 * (state @ self.yaw_in) + .02 * (yaw_rate - desired_turn), -.35, .35)
        turn = torch.clamp(desired_turn - yaw_error, -.6, .6)
        drive = torch.clamp(center_support + observed_drive, 0, 1) * (1 - front_risk) * (1 - recovery)
        forward = self.speed * drive * (1 - .35 * (torch.relu(turn) + torch.relu(-turn)))
        side = torch.clamp(.15 * (torch.relu(.6 - right) - torch.relu(.6 - left)), -.08, .08) * drive
        motion_ok = sensor_ok * (1 - very_near)
        command = torch.cat((forward, side, turn * torch.clamp(has_support + measured + look + recovery, 0, 1)), dim=1) * motion_ok
        remembered_image = (1 - new_frame) * previous_image + new_frame * image
        remembered_scan = (1 - new_frame) * (state @ self.range_in) + new_frame * scan_three
        next_extra = torch.cat((confirmation, yaw_error, direction, scan_timer, still_timer, recovery_timer,
                                remembered_image, remembered_scan, torch.clamp(seen + new_frame, 0, 1), command,
                                established), dim=1)
        return command, next_extra @ self.extra_out, sensor_ok

    def forward(self, obs, rgb, state, sensor_meta):
        command, next_extra, sensor_ok = self.policy_step(obs, rgb, state, sensor_meta)
        actions, motion_state = self.motion.step_motion(obs, rgb, state, sensor_meta, command)
        if self.slope_support is not None:
            uphill = torch.clamp(((obs @ self.gravity) @ self.pitch_axis - .07) / .11, 0, 1) * sensor_ok
            actions = torch.clamp(actions + uphill * self.slope_support(obs, state), -1, 1)
        return actions, motion_state + next_extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--perception", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-estimator", type=Path)
    parser.add_argument("--ramp-feedback", type=Path)
    parser.add_argument("--margin", type=float, default=6.)
    parser.add_argument("--speed", type=float, default=.28)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if bool(args.support_estimator) != bool(args.ramp_feedback):
        parser.error("support estimator and feedback must be supplied together")
    torch.set_num_threads(1)
    perception = SupportPerception()
    perception.load_state_dict(torch.load(args.perception, map_location="cpu", weights_only=True)["model"])
    slope = None
    if args.support_estimator:
        from sim.v9.export_corridor_agent import SlopeSupport
        from sim.v9.support_estimator import SupportEstimator
        slope = SlopeSupport(SupportEstimator(args.support_estimator), json.loads(args.ramp_feedback.read_text())["best"]["params"])
    model = VisualPrimitiveAgent(args.actor, perception, slope_support=slope, support_margin=args.margin, speed=args.speed).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name("agent_uncompacted.onnx")
    export_agent(model, args.contract, raw)
    graph = onnx.load(raw)
    graph.graph.initializer.append(numpy_helper.from_array(np.array(0, np.float32), "primitive_zero"))
    for node in graph.graph.node:
        if node.op_type == "Neg":
            node.op_type = "Sub"
            node.input.insert(0, "primitive_zero")
    graph = compact_affine_graph(graph, combine_projections=True)
    onnx.save(graph, args.output)
    report = {"status": "DEVELOPMENT_CONTROL_ONLY", "model": str(args.output.resolve()),
              "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "nodes": len(graph.graph.node),
              "actor": str(args.actor.resolve()), "actor_sha256": hashlib.sha256(args.actor.read_bytes()).hexdigest(),
              "perception": str(args.perception.resolve()), "perception_sha256": hashlib.sha256(args.perception.read_bytes()).hexdigest(),
              "speed": args.speed, "margin": args.margin, "state_slots_used": 24,
              "scope": "local route-free exploration candidate, no finish signal or guaranteed unknown-terrain safety"}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
