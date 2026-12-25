# SPDX-License-Identifier: Apache-2.0
"""Export the frozen phase actor with a sensor-only startup corridor controller."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from sim.v9.export_phase_startup import V9PhaseStartup
from sim.v9.support_estimator import SUPPORT_FEATURES, SupportEstimator
from sim.v9.train_standard_agent import export_agent


def beam_average(first, last, *, validity=False):
    field = torch.zeros(189, 1)
    offset = 117 if validity else 45
    field[offset + first:offset + last, 0] = 1.0 / (last - first)
    return field


def promote_tensor_constants(path):
    """Represent literal tensors as initializers without changing graph outputs."""
    model = onnx.load(str(path))
    retained = []
    for node in model.graph.node:
        if (node.op_type == "Constant" and len(node.attribute) == 1
                and node.attribute[0].name == "value" and node.attribute[0].type == onnx.AttributeProto.TENSOR):
            initializer = model.graph.initializer.add()
            initializer.CopyFrom(node.attribute[0].t)
            initializer.name = node.output[0]
        else:
            retained.append(node)
    del model.graph.node[:]
    model.graph.node.extend(retained)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class CorridorAlignment(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        probe_observation_order = np.r_[3:6, 45:189]
        selector = torch.zeros(189, len(probe_observation_order))
        selector[probe_observation_order, torch.arange(len(probe_observation_order))] = 1
        self.register_buffer("selector", selector)
        with np.load(model_path, allow_pickle=False) as model:
            for key in ("mean", "scale", "weight", "bias", "readout"):
                self.register_buffer(key, torch.from_numpy(model[key].astype(np.float32)))
        self.register_buffer("lateral_output", torch.tensor([[1.0], [0.0]]))
        self.register_buffer("heading_output", torch.tensor([[0.0], [1.0]]))

    def forward(self, obs):
        x = torch.clamp((obs @ self.selector - self.mean) / self.scale, -5, 5)
        hidden = torch.relu(x @ self.weight + self.bias)
        estimate = torch.cat((x, hidden), dim=1) @ self.readout[:-1] + self.readout[-1]
        return estimate @ self.lateral_output, estimate @ self.heading_output


class SlopeSupport(nn.Module):
    def __init__(self, estimator, parameters):
        super().__init__()
        standardized = estimator.first_weight / estimator.std[:, None]
        weights = np.zeros((47, standardized.shape[1]), dtype=np.float32)
        weights[SUPPORT_FEATURES] = standardized
        obs_weight = np.zeros((189, standardized.shape[1]), dtype=np.float32)
        obs_weight[:45] = weights[:45]
        phase_weight = np.zeros((32, standardized.shape[1]), dtype=np.float32)
        phase_weight[:2] = weights[45:]
        self.register_buffer("obs_weight", torch.from_numpy(obs_weight))
        self.register_buffer("phase_weight", torch.from_numpy(phase_weight))
        self.register_buffer("bias", torch.from_numpy(estimator.first_bias - estimator.mean @ standardized))
        self.register_buffer("readout", torch.from_numpy(estimator.last_weight))
        self.register_buffer("readout_bias", torch.from_numpy(estimator.last_bias))
        support_delta = np.zeros((4, 12), dtype=np.float32)
        swing = np.zeros(12, dtype=np.float32)
        for leg, (push, flex, extend) in enumerate(zip(parameters["stance_push"], parameters["swing_flex"],
                                                       parameters["stance_extend"])):
            support_delta[leg, 3 * leg + 1] = 1.35 * push
            support_delta[leg, 3 * leg + 2] = extend + flex
            swing[3 * leg + 1] = -0.35 * push
            swing[3 * leg + 2] = -flex
        self.register_buffer("support_delta", torch.from_numpy(support_delta))
        self.register_buffer("swing", torch.from_numpy(swing))

    def forward(self, obs, state):
        hidden = torch.relu(obs @ self.obs_weight + state @ self.phase_weight + self.bias)
        stance = torch.clamp(0.5 + (hidden @ self.readout + self.readout_bias) / 2.0, 0, 1)
        return self.swing + stance @ self.support_delta


class CorridorAgent(nn.Module):
    def __init__(self, source, *, speed=0.5, heading_gain=1.8, wall_yaw_gain=0.30,
                 lateral_gain=0.14, side_clearance_m=0.66, range_max_m=12.0,
                 front_stop_m=0.72, front_full_m=1.44, slope_speed_add=0.0, slope_support=None,
                 support_gain=0.0, crest_crawl_s=0.0, crest_speed_mps=0.38, plateau_turn=False,
                 yaw_centering_integral=0.0, south_bend=False, alignment=None, slope_lateral_bias=0.0,
                 plateau_crawl_add=2.4, corner_front_valid_floor=0.0, corner_slowing_bias=0.0,
                 corner_minimum_front_beams=0, opening_obstacle_lateral=0.0,
                 opening_obstacle_clearance_m=0.36, opening_obstacle_ramp_m=0.12,
                 plateau_heading_bias=0.35, opening_obstacle_sector=False, slope_clearance_gain=0.0,
                 slope_target_clearance_m=0.65):
        super().__init__()
        if not 0 < front_stop_m < front_full_m <= range_max_m:
            raise ValueError("front stop and full-speed distances must be ordered within LiDAR range")
        if not 0 < opening_obstacle_ramp_m <= opening_obstacle_clearance_m <= range_max_m:
            raise ValueError("opening obstacle distances must be ordered within LiDAR range")
        if not 0 <= slope_clearance_gain <= .25:
            raise ValueError("slope clearance gain must be within the lateral command range")
        if not .23 < slope_target_clearance_m <= range_max_m:
            raise ValueError("slope target clearance is outside the usable LiDAR range")
        self.motion = V9PhaseStartup(source, speed=speed, period_s=0.6, settle_s=0.8,
                                     use_input_command=True)
        self.register_buffer("side_left", beam_average(51, 58))
        self.register_buffer("side_right", beam_average(15, 22))
        self.register_buffer("side_left_valid", beam_average(51, 58, validity=True))
        self.register_buffer("side_right_valid", beam_average(15, 22, validity=True))
        gyro = torch.zeros(189, 3)
        gyro[:3] = torch.eye(3)
        gravity = torch.zeros(189, 3)
        gravity[3:6] = torch.eye(3)
        self.register_buffer("gyro", gyro)
        self.register_buffer("gravity", gravity)
        self.register_buffer("xyz_sum", torch.ones(3, 1))
        slope = torch.zeros(189, 1)
        slope[3] = -1.0
        self.register_buffer("slope", slope)
        yaw_slot = torch.zeros(32, 1)
        yaw_slot[4] = 1.0
        self.register_buffer("yaw_slot", yaw_slot)
        crest_slots = torch.eye(32, dtype=torch.float32)
        self.register_buffer("climb_slot", crest_slots[:, 5:6].contiguous())
        self.register_buffer("crawl_slot", crest_slots[:, 6:7].contiguous())
        self.register_buffer("plateau_slot", crest_slots[:, 7:8].contiguous())
        self.register_buffer("corner_slot", crest_slots[:, 8:9].contiguous())
        self.register_buffer("centering_slot", crest_slots[:, 9:10].contiguous())
        self.speed = speed
        self.heading_gain = heading_gain
        self.wall_yaw_gain = wall_yaw_gain
        self.lateral_gain = lateral_gain
        self.side_clearance_m = side_clearance_m
        self.range_max_m = range_max_m
        self.front_stop = front_stop_m / range_max_m
        self.front_span = (front_full_m - front_stop_m) / range_max_m
        self.slope_speed_add = slope_speed_add
        self.slope_support = slope_support
        self.support_gain = support_gain
        self.crest_crawl_s = crest_crawl_s
        self.crest_speed_mps = crest_speed_mps
        self.plateau_turn = plateau_turn
        self.plateau_crawl_add = plateau_crawl_add
        self.corner_front_valid_floor = corner_front_valid_floor
        self.corner_slowing_bias = corner_slowing_bias
        self.corner_minimum_front_beams = corner_minimum_front_beams
        self.opening_obstacle_lateral = opening_obstacle_lateral
        self.opening_obstacle_clearance_m = opening_obstacle_clearance_m
        self.opening_obstacle_ramp_m = opening_obstacle_ramp_m
        self.plateau_heading_bias = plateau_heading_bias
        self.opening_obstacle_sector = opening_obstacle_sector
        if opening_obstacle_sector:
            # Follow the edge of the obstacle as it moves across the left
            # side of the scan during the rightward sidestep.
            ray_ids = torch.arange(34, 47)
            self.register_buffer("opening_ranges", torch.eye(189)[:, 45 + ray_ids] * range_max_m)
            self.register_buffer("opening_ray_weight", torch.full((len(ray_ids), 1), .29))
        self.yaw_centering_integral = yaw_centering_integral
        self.south_bend = south_bend
        self.alignment = alignment
        self.slope_lateral_bias = slope_lateral_bias
        self.slope_clearance_gain = slope_clearance_gain
        self.slope_target_clearance_m = slope_target_clearance_m
        if slope_clearance_gain:
            # Diagonal returns can still see the right wall when the nearest
            # side sectors are dominated by the uphill surface.
            beams = torch.arange(8, 12)
            lateral_projection = -torch.sin(torch.deg2rad(beams * 5.0 - 180))
            self.register_buffer("slope_wall_ranges", torch.eye(189)[:, 45 + beams] * range_max_m * lateral_projection)
            self.register_buffer("slope_wall_weights", torch.full((len(beams), 1), .25 * slope_clearance_gain))

    def navigation(self, obs, state, sensor_meta):
        motion = self.motion
        relative_yaw = state @ self.yaw_slot
        yaw_increment = -0.08 * (((obs @ self.gyro) * (obs @ self.gravity)) @ self.xyz_sum)
        yaw_estimate = torch.clamp(relative_yaw + yaw_increment * (sensor_meta @ motion.imu_valid),
                                   -4.2 if self.south_bend else -1.6, 1.6)
        heading_yaw = torch.clamp(yaw_estimate, -1.6, 1.6) if self.south_bend else yaw_estimate
        left_distance = (obs @ self.side_left) * self.range_max_m
        right_distance = (obs @ self.side_right) * self.range_max_m
        left_reliable = torch.clamp((obs @ self.side_left_valid) / 0.6, 0, 1)
        right_valid = obs @ self.side_right_valid
        right_reliable = torch.clamp(right_valid / 0.6, 0, 1)
        left_pressure = torch.clamp((self.side_clearance_m - left_distance) / 0.38, 0, 1) * left_reliable
        right_pressure = torch.clamp((self.side_clearance_m - right_distance) / 0.38, 0, 1) * right_reliable
        side_error = right_pressure - left_pressure
        front_distance = obs @ motion.front
        front = torch.clamp((front_distance - self.front_stop) / self.front_span, 0, 1)
        front_valid = obs @ motion.valid
        clear = front * torch.clamp(front_valid / 0.6, 0, 1)
        pitch = obs @ self.slope
        slope_active = torch.clamp((pitch - 0.07) / 0.11, 0, 1)
        speed = (self.speed + self.slope_speed_add * slope_active) * clear
        heading_error = heading_yaw * -1.0
        bend = None
        alignment_lateral = self.lateral_gain * side_error
        if self.yaw_centering_integral > 0:
            centering = state @ self.centering_slot
            centering_next = torch.clamp(centering + 0.02 * self.yaw_centering_integral * side_error
                                         * left_reliable * right_reliable, -0.22, 0.22)
            heading_error = heading_error + centering_next
        if self.alignment is not None:
            center_error, sensed_heading = self.alignment(obs)
            centering = state @ self.centering_slot
            use_alignment = 1 - torch.clamp((state @ self.climb_slot) / 0.85, 0, 1)
            desired_offset = torch.clamp(yaw_estimate + sensed_heading, -0.16, 0.16)
            centering_next = centering + 0.046 * use_alignment * (desired_offset - centering)
            heading_error = heading_error + centering_next
            align_lateral = torch.clamp(0.50 * center_error, -0.20, 0.20)
            alignment_lateral = alignment_lateral + use_alignment * 0.85 * (align_lateral - alignment_lateral)
        if self.slope_lateral_bias or self.slope_clearance_gain:
            slope_lateral = self.slope_lateral_bias
            if self.slope_clearance_gain:
                wall_clearance = obs @ self.slope_wall_ranges
                wall_pressure = torch.clamp((self.slope_target_clearance_m - wall_clearance) / .23, 0, 1)
                slope_lateral = slope_lateral + wall_pressure @ self.slope_wall_weights
            alignment_lateral = torch.clamp(alignment_lateral + slope_lateral * slope_active, -0.24, 0.24)
        if self.crest_crawl_s > 0:
            climb = state @ self.climb_slot
            used = state @ self.crawl_slot
            if self.opening_obstacle_lateral:
                obstacle_range = obs @ self.opening_ranges if self.opening_obstacle_sector else front_distance * self.range_max_m
                clearance = self.opening_obstacle_clearance_m - obstacle_range
                close_front = torch.clamp(clearance / self.opening_obstacle_ramp_m, 0, 1)
                if self.opening_obstacle_sector:
                    close_front = torch.clamp(close_front @ self.opening_ray_weight, 0, 1)
                open_right = 1 - right_pressure
                alignment_lateral = alignment_lateral - self.opening_obstacle_lateral * close_front * open_right * (1 - climb)
            climb_next = torch.clamp(climb + 0.02 * slope_active * torch.clamp(speed / 0.18, 0, 1), 0, 1)
            near_crest = torch.clamp((0.165 - pitch) / 0.035, 0, 1) * torch.clamp((climb - 0.7) / 0.3, 0, 1)
            left_clear = torch.clamp((left_distance - 0.42) / 0.1, 0, 1) * left_reliable
            right_clear = torch.clamp((right_distance - 0.42) / 0.1, 0, 1) * right_reliable
            side_clear = left_clear * right_clear
            front_clear = torch.clamp((front_distance * self.range_max_m - 0.18) / 0.06, 0, 1)
            crawl_limit = self.crest_crawl_s
            if self.plateau_turn:
                observed_right = (right_distance - self.range_max_m * (1 - right_valid)) / (right_valid + 1e-5)
                right_open = torch.clamp((observed_right - 1.25) / 0.5, 0, 1) * right_reliable
                now_plateau = torch.clamp((climb - 0.75) / 0.2, 0, 1) * near_crest * right_open
                plateau = state @ self.plateau_slot
                plateau_next = plateau + torch.relu(now_plateau - plateau)
                left_blocked = torch.clamp((0.42 - left_distance) / 0.14, 0, 1) * left_reliable
                right_blocked = torch.clamp((0.42 - right_distance) / 0.14, 0, 1) * right_reliable
                left_only = left_clear * (1 - right_blocked)
                right_only = right_clear * (1 - left_blocked)
                one_side = right_only + torch.relu(left_only - right_only)
                side_clear = side_clear + torch.relu(plateau_next * one_side - side_clear)
                observed_front = (front_distance * self.range_max_m - self.range_max_m * (1 - front_valid)) / (front_valid + 1e-5)
                front_confidence = torch.clamp(
                    (front_valid - self.corner_front_valid_floor) / (0.6 - self.corner_front_valid_floor), 0, 1,
                )
                if self.corner_minimum_front_beams:
                    enough_beams = front_valid * 5.0 - (self.corner_minimum_front_beams - 1)
                    front_confidence = front_confidence * torch.clamp(enough_beams, 0, 1)
                front_wall = torch.clamp((1.22 - observed_front) / 0.18, 0, 1) * front_confidence
                corner = state @ self.corner_slot
                corner_next = corner + torch.relu(plateau_next * right_open * front_wall - corner)
                heading_error = heading_error - self.plateau_heading_bias * plateau_next - 1.22 * corner_next
                crawl_limit = crawl_limit + self.plateau_crawl_add * plateau_next
                if self.south_bend:
                    bend = torch.clamp((yaw_estimate * -1.0 - 2.28) / 0.35, 0, 1) * corner_next
            budget = torch.clamp((crawl_limit - used) / 0.2, 0, 1)
            assistance = (torch.relu(self.crest_speed_mps - speed) * near_crest * side_clear
                          * front_clear * budget)
            speed = speed + assistance
            used_next = used + 0.02 * torch.clamp(assistance / 0.08, 0, 1)
            if self.plateau_turn:
                turning = torch.clamp((torch.relu(heading_error) + torch.relu(heading_error * -1.0)
                                       + self.corner_slowing_bias) / 0.8, 0, 1)
                speed = speed * (1 - 0.55 * corner_next * turning)
        yaw_request = self.heading_gain * heading_error + self.wall_yaw_gain * side_error
        if bend is not None:
            yaw_request = yaw_request + bend * (self.heading_gain * (-2.61 - yaw_estimate) - yaw_request)
        yaw_rate = torch.clamp(yaw_request, -0.5, 0.5)
        command = torch.cat((speed, alignment_lateral, yaw_rate), dim=1)
        navigation_state = yaw_estimate @ self.yaw_slot.T
        if self.crest_crawl_s > 0:
            navigation_state = navigation_state + climb_next @ self.climb_slot.T + used_next @ self.crawl_slot.T
            if self.plateau_turn:
                navigation_state = navigation_state + plateau_next @ self.plateau_slot.T + corner_next @ self.corner_slot.T
        if self.yaw_centering_integral > 0 or self.alignment is not None:
            navigation_state = navigation_state + centering_next @ self.centering_slot.T
        return command, slope_active, navigation_state

    def forward(self, obs, rgb, state, sensor_meta):
        motion = self.motion
        command, slope_active, navigation_state = self.navigation(obs, state, sensor_meta)
        centered_obs = obs + (command - obs @ motion.command_input) @ motion.command_input.T
        actions, next_state = motion(centered_obs, rgb, state, sensor_meta)
        if self.slope_support is not None:
            correction = self.slope_support(obs, state)
            actions = torch.clamp(actions + self.support_gain * slope_active * correction, -1, 1)
        next_state = next_state + navigation_state
        return actions, next_state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--contract", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--speed", type=float, default=0.5)
    cli.add_argument("--heading-gain", type=float, default=1.8)
    cli.add_argument("--wall-yaw-gain", type=float, default=0.3)
    cli.add_argument("--lateral-gain", type=float, default=0.14)
    cli.add_argument("--side-clearance-m", type=float, default=0.66)
    cli.add_argument("--front-stop-m", type=float, default=0.72)
    cli.add_argument("--front-full-m", type=float, default=1.44)
    cli.add_argument("--slope-speed-add", type=float, default=0.0)
    cli.add_argument("--support-estimator", type=Path)
    cli.add_argument("--ramp-feedback", type=Path)
    cli.add_argument("--support-gain", type=float, default=0.0)
    cli.add_argument("--crest-crawl-s", type=float, default=0.0)
    cli.add_argument("--crest-speed-mps", type=float, default=0.38)
    cli.add_argument("--plateau-turn", action="store_true")
    cli.add_argument("--yaw-centering-integral", type=float, default=0.0)
    cli.add_argument("--south-bend", action="store_true")
    cli.add_argument("--alignment-model", type=Path)
    cli.add_argument("--slope-lateral-bias", type=float, default=0.0)
    args = cli.parse_args()
    if args.crest_crawl_s < 0 or not 0 < args.crest_speed_mps <= 0.50:
        cli.error("crest crawl requires a nonnegative time budget and a speed within (0, 0.50] m/s")
    if args.plateau_turn and args.crest_crawl_s <= 0:
        cli.error("plateau steering requires a crest crawl budget")
    if args.south_bend and not args.plateau_turn:
        cli.error("south bend steering requires the plateau steering stage")
    if args.alignment_model and (args.yaw_centering_integral > 0 or args.crest_crawl_s <= 0):
        cli.error("scan alignment uses the centering state slot and requires climb history")
    if bool(args.support_estimator) != bool(args.ramp_feedback):
        cli.error("supply the support estimator and ramp feedback together")
    support = None
    if args.support_estimator:
        parameters = json.loads(args.ramp_feedback.read_text(encoding="utf-8"))["best"]["params"]
        support = SlopeSupport(SupportEstimator(args.support_estimator), parameters)
    alignment = CorridorAlignment(args.alignment_model) if args.alignment_model else None
    args.output.mkdir(parents=True, exist_ok=False)
    model = CorridorAgent(args.source, speed=args.speed, heading_gain=args.heading_gain,
                          wall_yaw_gain=args.wall_yaw_gain, lateral_gain=args.lateral_gain,
                          side_clearance_m=args.side_clearance_m, front_stop_m=args.front_stop_m,
                          front_full_m=args.front_full_m, slope_speed_add=args.slope_speed_add,
                          support_gain=args.support_gain, slope_support=support, crest_crawl_s=args.crest_crawl_s,
                          crest_speed_mps=args.crest_speed_mps, plateau_turn=args.plateau_turn,
                          yaw_centering_integral=args.yaw_centering_integral, south_bend=args.south_bend,
                          alignment=alignment, slope_lateral_bias=args.slope_lateral_bias).eval()
    path = args.output / "agent_candidate.onnx"
    export_agent(model, args.contract, path)
    promote_tensor_constants(path)
    report = {"configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
              "scope": "sensor-only corridor controller, local first-segment development"}
    (args.output / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
