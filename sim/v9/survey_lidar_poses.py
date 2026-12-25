# SPDX-License-Identifier: Apache-2.0
"""Generate labelled LiDAR observations from a public scene for local map fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from sim.v9.sensors import V9Sensors
from sim.v9.runtime import DEFAULT_JOINT_POSITION, V9Runtime
from sim.v9.task import load_task


class PublicScanSurvey:
    def __init__(self, task):
        self.model = mujoco.MjModel.from_binary_path(str(task.scene))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        robot = self.model.body_rootid[self.model.geom_bodyid] == base
        self.model.geom_group[robot] = 5
        self.visible = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        azimuth, elevation = np.meshgrid(V9Sensors.horizontal_angles, V9Sensors.vertical_angles, indexing="ij")
        self.local = np.stack((np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                               np.sin(elevation)), axis=-1).reshape(-1, 3)
        config = task.sensors["lidar"]
        self.mount = np.asarray(config["position_m"], dtype=float)
        self.range_min = float(config["range_min_m"])
        self.range_max = float(config["range_max_m"])
        self.noise = float(config["noise_std_m"])
        self.dropout = float(config["dropout_probability"])
        self.min_relative_height = float(task.sensors.get("lidar_min_relative_height_m", -0.22))
        self.geom_ids = np.empty(len(self.local), dtype=np.int32)
        self.ranges = np.empty(len(self.local), dtype=np.float64)

    def scan(self, xyz, rotation, rng):
        origin = xyz + rotation @ self.mount
        vectors = self.local @ rotation.T
        mujoco.mj_multiRay(self.model, self.data, origin, vectors.ravel(), self.visible,
                           True, -1, self.geom_ids, self.ranges, None, len(vectors), self.range_max)
        valid = ((self.ranges >= self.range_min) & (self.ranges <= self.range_max)
                 & (rng.random(len(vectors)) >= self.dropout))
        noisy = np.clip(self.ranges + rng.normal(0., self.noise, len(vectors)), self.range_min, self.range_max)
        valid &= origin[2] + noisy * vectors[:, 2] - xyz[2] >= self.min_relative_height
        distance = np.min(np.where(valid, noisy, np.inf).reshape(72, 9), axis=1)
        valid_azimuth = np.isfinite(distance)
        return np.where(valid_azimuth, distance / self.range_max, 1.), valid_azimuth

    def floor_height(self, xy):
        origin = np.array([xy[0], xy[1], .54])
        distance = mujoco.mj_ray(self.model, self.data, origin, np.array([0., 0., -1.]),
                                 self.visible, 1, -1, self.geom_ids[:1])
        return float(np.clip(.54 - distance, 0, .22)) if distance >= 0 else 0.0


def rotation_matrix(yaw, pitch, roll):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def observed_anchors(course, variants):
    with np.load(course, allow_pickle=False) as data:
        mask = data["time_s"] > 38.0
        pose = data["label_pose"][mask][::25]
        gravity = data["observations"][mask, 3:6][::25]
    groups = np.zeros(len(pose), dtype=np.int32)
    collected = [(pose, gravity, groups)]
    for i, path in enumerate(variants, start=1):
        with path.with_suffix(".jsonl").open(encoding="utf-8") as stream:
            trace = [json.loads(line) for line in stream]
        with np.load(path.with_suffix(".inputs.npz"), allow_pickle=False) as data:
            mask = (data["time_s"] >= 29.) & (data["time_s"] < 47.)
            trajectory = np.asarray([[*row["truth_xyz"], row["truth_yaw"]] for row in trace])
            pose = trajectory[mask][::12]
            gravity = data["observations"][mask, 3:6][::12]
        collected.append((pose, gravity, np.full(len(pose), i, dtype=np.int32)))
    return tuple(np.concatenate(values) for values in zip(*collected))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", required=True, type=Path)
    cli.add_argument("--course", required=True, type=Path)
    cli.add_argument("--variant", action="append", type=Path, default=[])
    cli.add_argument("--count", type=int, default=36000)
    cli.add_argument("--region", choices=("course", "east", "ramp", "mouth"), default="course")
    cli.add_argument("--seed", type=int, default=22087)
    cli.add_argument("--joint-reference", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.count < 100 or args.output.exists():
        cli.error("use a new output path and at least 100 samples")
    args.output.mkdir(parents=True)
    task = load_task(args.task)
    survey = PublicScanSurvey(task)
    mouth_sensor = None
    if args.region == "mouth":
        mouth_runtime = V9Runtime(task, SimpleNamespace(reset=lambda: None))
        mouth_runtime.reset()
        mouth_sensor = V9Sensors(mouth_runtime.model, mouth_runtime.data, task.sensors,
                                 rng=np.random.default_rng(args.seed + 11))
        if args.joint_reference:
            with np.load(args.joint_reference, allow_pickle=False) as joint:
                motions = joint["observations"][1100:10000, 9:21].copy()
        else:
            motions = np.zeros((1, 12), dtype=np.float32)
        if not len(motions):
            raise ValueError("no joint observations for the sequential survey")
    poses, gravity, groups = observed_anchors(args.course, args.variant)
    # Keep useful weight on the S bend instead of letting the long tunnel lead-in dominate.
    probability = np.where(groups == 0, 1.0, 4.0)
    probability /= probability.sum()
    rng = np.random.default_rng(args.seed)
    features = np.empty((args.count, 149), dtype=np.float32)
    labels = np.empty((args.count, 4), dtype=np.float32)
    anchors = rng.choice(len(poses), size=args.count, p=probability)
    start = time.monotonic()
    for i, index in enumerate(anchors):
        pose = poses[index]
        if args.region == "east":
            if rng.random() < .62:
                xy = rng.uniform([11.16, 4.14], [11.84, 7.2])
            else:
                xy = rng.uniform([7.80, 4.20], [11.84, 6.25])
            xyz = np.r_[xy, rng.uniform(.266, .348)]
            yaw, pitch, roll = rng.uniform(-.32, .32), rng.normal(0, .055), rng.normal(0, .042)
        elif args.region == "mouth":
            xyz = rng.uniform([11.04, 5.77, .265], [11.65, 6.65, .364])
            yaw = math.pi + rng.uniform(-.23, .23)
            pitch, roll = rng.uniform(-.17, .13), rng.normal(0, .034)
        elif args.region == "ramp":
            xy = rng.uniform([8.94, 5.63], [11.82, 6.82])
            xyz = np.r_[xy, .30 + survey.floor_height(xy) + rng.normal(0, .044)]
            yaw = math.pi + rng.uniform(-.48, .48)
            pitch, roll = rng.uniform(-.30, .16), rng.normal(0, .054)
        else:
            xyz = pose[:3].astype(float) + np.clip(rng.normal(0, [.27, .25, .045]), -.63, .63)
            yaw_spread = 0.55 if rng.random() < 0.65 else 1.55
            yaw = pose[3] + rng.normal(0, yaw_spread)
            pitch = np.arcsin(np.clip(gravity[index, 0], -1, 1)) + rng.normal(0, .033)
            roll = np.arctan2(-gravity[index, 1], -gravity[index, 2]) + rng.normal(0, .028)
        rotation = rotation_matrix(yaw, pitch, roll)
        if mouth_sensor is None:
            lidar, valid = survey.scan(xyz, rotation, rng)
        else:
            base_qadr = mouth_runtime.base_qadr
            mouth_runtime.data.qpos[base_qadr:base_qadr + 3] = xyz
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, rotation.ravel())
            mouth_runtime.data.qpos[base_qadr + 3:base_qadr + 7] = quaternion
            mouth_runtime.data.qpos[mouth_runtime.qadr] = DEFAULT_JOINT_POSITION + motions[rng.integers(len(motions))]
            mujoco.mj_forward(mouth_runtime.model, mouth_runtime.data)
            lidar, valid, _ = mouth_sensor.sample_lidar()
        heading_noise = rng.uniform(-.22, .22)
        integrated_yaw = yaw + heading_noise
        features[i] = np.r_[-rotation[2], lidar, valid, np.cos(integrated_yaw), np.sin(integrated_yaw)]
        labels[i] = [*xyz, -heading_noise]
        if (i + 1) % 6000 == 0:
            print(json.dumps({"samples": i + 1, "wall_s": time.monotonic() - start}), flush=True)
    if mouth_sensor is not None:
        mouth_sensor.close()
    with (args.output / "survey.npz").open("xb") as stream:
        np.savez_compressed(stream, features=features, labels=labels, anchors=anchors,
                            validation=np.arange(len(anchors)) % 11 == 0)
    report = {"samples": args.count, "anchors": len(poses), "seed": args.seed, "region": args.region,
              "scene_sha256": hashlib.sha256(task.scene.read_bytes()).hexdigest(),
              "elapsed_s": time.monotonic() - start,
              "scope": "synthetic survey of the public scene; coordinates are offline labels only"}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
