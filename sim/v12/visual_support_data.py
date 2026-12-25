# SPDX-License-Identifier: Apache-2.0
"""Offline, geometry-supervised RGB/LiDAR support examples.

Only RGB64, reduced LiDAR and gravity are model features. Ray-cast geometry,
sample poses and scenario kinds are labels/diagnostics, never policy inputs.
The targets describe a short swept corridor, not a guarantee of traversability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim.v9.sensors import BatchedV9Sensors, SensorPacket, V9Sensors
from sim.v9.task import load_task


KINDS = ("flat", "ramp", "crest", "drop", "gap", "barrier", "narrow", "down")
ANGLES = np.deg2rad([-25., 0., 25.])  # right, straight, left
DISTANCES = np.arange(.28, 1.49, .10)


def quaternion(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2),
                             math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2))
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def _geom(name, pos, size, color, **attrs):
    values = {"name": name, "type": "box", "pos": " ".join(map(str, pos)),
              "size": " ".join(map(str, size)), "rgba": " ".join(map(str, (*color, 1))),
              "group": "3", **attrs}
    return "<geom " + " ".join(f'{key}="{value}"' for key, value in values.items()) + "/>"


def make_scene(rng, kind):
    """Generate one layout; multiple views of it stay in the same split."""
    floor_color = rng.uniform(.35, .95, 3)
    wall_color = rng.uniform(.015, .35, 3)
    if rng.random() < .5:
        floor_color = np.full(3, rng.uniform(.7, 1.))
        wall_color = np.full(3, rng.uniform(.015, .20))
    if rng.random() < .30:
        wall_color = rng.uniform(.3, .9, 3)
    lower_color = floor_color if rng.random() < .5 else rng.uniform(.1, .9, 3)
    width = float(rng.uniform(.58, .95))
    slope = math.radians(float(rng.uniform(6, 18)))
    length = float(rng.uniform(1.7, 3.0))
    base_x = 0.
    ground = .6
    body_pitch = 0.
    geoms = [_geom("lower_ground", (0, 0, -.45), (10, 10, .05), lower_color)]
    if kind in ("ramp", "crest", "down"):
        angle = -slope if kind == "down" else slope
        height = length * math.tan(angle)
        start_z = .6 if angle >= 0 else 1.4
        geoms.append(_geom("approach", (-2., 0., start_z - .05), (2., width, .05), floor_color))
        half = length / (2 * math.cos(angle))
        geoms.append(_geom("slope", (length / 2, 0, start_z + height / 2 - .05 * math.cos(angle)),
                           (half, width, .05), floor_color,
                           quat=" ".join(map(str, quaternion(0, -angle, 0)))))
        geoms.append(_geom("plateau", (length + 2., 0, start_z + height - .05),
                           (2., width, .05), floor_color))
        base_x = float(rng.uniform(-.5, length - .2) if kind == "ramp" else rng.uniform(length - .65, length + .4))
        ground = start_z + np.clip(base_x / length, 0, 1) * height
        body_pitch = -angle if 0 < base_x < length else 0.
        if kind == "crest":
            body_pitch *= rng.uniform(0., 1.)
    elif kind in ("drop", "gap"):
        edge = float(rng.uniform(.4, 1.6))
        geoms.append(_geom("near_ground", ((edge - 4) / 2, 0, .55), ((edge + 4) / 2, width, .05), floor_color))
        if kind == "gap":
            gap = float(rng.uniform(.18, .9))
            far = edge + gap
            geoms.append(_geom("far_ground", ((far + 5) / 2, 0, .55), ((5 - far) / 2, width, .05), floor_color))
    else:
        if kind == "narrow":
            width = float(rng.uniform(.30, .48))
        geoms.append(_geom("ground", (0, 0, .55), (5, width, .05), floor_color))
        if kind == "barrier":
            x = float(rng.uniform(.5, 1.55))
            h = float(rng.choice([.08, .14, .25, .65, 1.2]))
            geoms.append(_geom("obstacle", (x, rng.uniform(-.25, .25), .6 + h / 2),
                               (rng.uniform(.05, .18), rng.uniform(.25, width), h / 2),
                               floor_color if rng.random() < .5 else wall_color))
    # Wall endings are independent of support and class: absent diagonal returns
    # must not become a shortcut for predicting a drop.
    for name, sign in (("right", -1), ("left", 1)):
        if rng.random() < .9 and kind != "narrow":
            end = float(base_x + rng.uniform(.05, 4.0))
            geoms.append(_geom(name + "_wall", ((end - 4) / 2, sign * (width + .05), ground + .45),
                               ((end + 4) / 2, .05, .65), wall_color))
    # Uncorrelated surface marks provide both textured and feature-poor views.
    for i in range(8 if rng.random() < .6 else 0):
        x = float(base_x + rng.uniform(.6, 2.5))
        geoms.append(_geom(f"mark_{i}", (x, rng.uniform(-width, width), ground + .002),
                           (rng.uniform(.02, .10), rng.uniform(.02, .1), .001), rng.uniform(.2, .95, 3),
                           group="2", contype="0", conaffinity="0"))
    xml = ('<mujoco><option timestep=".002" gravity="0 0 -9.81"/>'
           '<visual><global offwidth="320" offheight="240"/></visual><worldbody>'
           '<light pos="0 -2 6" dir="0 0 -1" diffuse=".8 .8 .8"/>'
           '<body name="base_link"><freejoint/><geom type="sphere" size=".01" mass="1" group="5" '
           'contype="0" conaffinity="0"/></body>' + "".join(geoms) + '</worldbody></mujoco>')
    return mujoco.MjModel.from_xml_string(xml), float(base_x), float(ground), float(body_pitch), width


def label_corridors(sensor):
    """Offline short-path labels: 0 unsafe, 1 supported, 2 unobserved.

    Heights are sampled across the footprint, including near support and gaps.
    The visibility test uses only surfaces actually visible to this camera; a
    geometrically safe but fully occluded corridor is labelled unobserved.
    """
    origin = np.asarray(sensor.data.xpos[sensor.base_id]).copy()
    rotation = np.asarray(sensor.data.xmat[sensor.base_id]).reshape(3, 3)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    camera_origin = origin + rotation @ sensor.camera_position
    camera_rotation = rotation @ sensor.camera_rotation
    labels, visible_fractions = [], []
    for offset in ANGLES:
        angle = yaw + offset
        along = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-along[1], along[0]])
        points = np.array([origin[:2] + distance * along + lateral * across
                           for distance in DISTANCES for lateral in (-.20, 0, .20)])
        heights = []
        visible = 0
        for xy in points:
            ray_origin = np.array([*xy, origin[2] + .20])
            distance = sensor._ray_distance(ray_origin, np.array([0., 0., -1.]))
            height = ray_origin[2] - distance if distance is not None else -10.
            heights.append(height)
            target = np.array([*xy, height + .006])
            delta = target - camera_origin
            depth = float(-((target - camera_origin) @ camera_rotation)[2])
            if depth <= .05:
                continue
            projected = delta @ camera_rotation
            if (abs(projected[0] / depth) > math.tan(math.radians(30)) * 4 / 3
                    or abs(projected[1] / depth) > math.tan(math.radians(30))):
                continue
            norm = float(np.linalg.norm(delta))
            hit = sensor._ray_distance(camera_origin, delta / norm)
            visible += int(hit is not None and abs(hit - norm) < .04)
        heights = np.asarray(heights).reshape(len(DISTANCES), 3)
        longitudinal = np.abs(np.diff(heights, axis=0)) / .10
        transverse = np.abs(np.diff(heights, axis=1)) / .20
        supported = (np.all(heights > origin[2] - .65) and np.all(heights < origin[2] + .35)
                     and np.max(longitudinal) < .52 and np.max(transverse) < .52)
        visibility = visible / len(points)
        # Unsafe surfaces can remain unobserved. Both classes suppress movement;
        # distinguishing them is useful for learning and uncertainty reporting.
        label = 1 if supported and visibility >= .12 else 0 if not supported and visibility >= .06 else 2
        labels.append(label)
        visible_fractions.append(visibility)
    return np.asarray(labels, np.int64), np.asarray(visible_fractions, np.float32)


def generate(sensor_config, scenes, views, seed):
    rng = np.random.default_rng(seed)
    rows = {key: [] for key in ("rgb", "lidar", "valid", "gravity", "label", "visibility_label", "scene_id", "kind")}
    for scene in range(scenes):
        kind_index = scene % len(KINDS)
        model, x, ground, pitch, width = make_scene(rng, KINDS[kind_index])
        data = mujoco.MjData(model)
        sensor = V9Sensors(model, data, sensor_config, rng=np.random.default_rng(seed + scene * 131))
        try:
            for view in range(views):
                z = ground + float(rng.uniform(.275, .32))
                roll = float(rng.uniform(-.07, .07))
                yaw = float(rng.uniform(-.5, .5))
                data.qpos[:7] = [x, rng.uniform(-min(width - .23, .16), min(width - .23, .16)), z,
                                  *quaternion(roll, pitch + rng.uniform(-.04, .04), yaw)]
                mujoco.mj_forward(model, data)
                packet = sensor.sample(view * .1)
                labels, visibility = label_corridors(sensor)
                rows["rgb"].append(np.rint(packet.rgb * 255).clip(0, 255).astype(np.uint8))
                rows["lidar"].append(packet.lidar_distance)
                rows["valid"].append(packet.lidar_valid.astype(np.float32))
                rows["gravity"].append(data.xmat[sensor.base_id].reshape(3, 3).T @ np.array([0., 0., -1.]))
                rows["label"].append(labels)
                rows["visibility_label"].append(visibility)
                rows["scene_id"].append(scene)
                rows["kind"].append(kind_index)
        finally:
            sensor.close()
        if (scene + 1) % 20 == 0:
            print(json.dumps({"scenes": scene + 1, "rows": len(rows["rgb"])}), flush=True)
    return {key: np.asarray(value) for key, value in rows.items()}


def preview(rows, output):
    indices = np.linspace(0, len(rows["rgb"]) - 1, min(24, len(rows["rgb"])), dtype=int)
    canvas = Image.new("RGB", (6 * 192, math.ceil(len(indices) / 6) * 222), "white")
    draw = ImageDraw.Draw(canvas)
    for j, i in enumerate(indices):
        x, y = j % 6 * 192, j // 6 * 222
        image = Image.fromarray(rows["rgb"][i].transpose(1, 2, 0)).resize((192, 192))
        canvas.paste(image, (x, y))
        draw.text((x + 2, y + 194), f'{KINDS[int(rows["kind"][i])]} R/C/L:{rows["label"][i].tolist()}', fill="black")
    canvas.save(output)


def label_capture(task, capture, *, views=1, stride=1, seed=0):
    """Reconstruct evaluator geometry solely to label archived legal inputs."""
    from sim.v9.runtime import DEFAULT_JOINT_POSITION, V9Runtime

    runtime = V9Runtime(task, None)
    rng = np.random.default_rng(seed)
    visited = set()
    trace = [json.loads(line) for line in capture.with_suffix(".jsonl").read_text().splitlines()]
    rows = {key: [] for key in ("rgb", "lidar", "valid", "gravity", "label", "visibility_label", "scene_id", "kind", "time_s")}
    with np.load(capture.with_suffix(".inputs.npz"), allow_pickle=False) as values:
        sensor = V9Sensors(runtime.model, runtime.data, task.sensors, rng=np.random.default_rng(0))
        try:
            for image, index in zip(values["rgb_frames"][::stride], values["rgb_control_indices"][::stride]):
                index = int(index)
                # The trace pose is after the action; previous row describes the
                # input pose, except at reset where the task pose is explicit.
                obs = values["observations"][index]
                gravity = obs[3:6]
                roll = math.atan2(-float(gravity[1]), -float(gravity[2]))
                pitch = math.asin(float(np.clip(gravity[0], -1, 1)))
                xyz = trace[index - 1]["truth_xyz"] if index else task.initial_position
                yaw = trace[index - 1]["truth_yaw"] if index else task.initial_yaw
                pose_key = tuple(np.rint(np.array([*xyz[:2], yaw]) / .05).astype(int))
                if views > 1 and pose_key in visited:
                    continue
                visited.add(pose_key)
                for view in range(views):
                    offset = rng.uniform(-.07, .07, 3) if view else np.zeros(3)
                    offset[2] *= .1
                    r = roll + (rng.uniform(-.035, .035) if view else 0.)
                    p = pitch + (rng.uniform(-.04, .04) if view else 0.)
                    y = yaw + (rng.uniform(-.7, .7) if view else 0.)
                    runtime.data.qpos[runtime.base_qadr:runtime.base_qadr + 7] = [*(np.asarray(xyz) + offset), *quaternion(r, p, y)]
                    runtime.data.qpos[runtime.qadr] = obs[9:21] + DEFAULT_JOINT_POSITION
                    mujoco.mj_forward(runtime.model, runtime.data)
                    labels, visible = label_corridors(sensor)
                    if view:
                        packet = sensor.sample(float(values["time_s"][index]))
                        pixels = np.rint(packet.rgb * 255).clip(0, 255).astype(np.uint8)
                        lidar, valid = packet.lidar_distance, packet.lidar_valid.astype(np.float32)
                        g = runtime.data.xmat[sensor.base_id].reshape(3, 3).T @ np.array([0., 0., -1.])
                    else:
                        pixels, lidar, valid, g = image, obs[45:117], obs[117:189], gravity
                    for key, value in (("rgb", pixels), ("lidar", lidar), ("valid", valid),
                                       ("gravity", g), ("label", labels), ("visibility_label", visible),
                                       ("scene_id", 0), ("kind", 0), ("time_s", values["time_s"][index])):
                        rows[key].append(value)
        finally:
            sensor.close()
    return {key: np.asarray(value) for key, value in rows.items()}


def sample_reference(task, count, seed, *, sparse_views=False, checkpoint=None):
    """Uniform training viewpoints, with no route/waypoint sampling or features."""
    from sim.v9.runtime import DEFAULT_JOINT_POSITION, V9Runtime

    runtime = V9Runtime(task, None)
    rng = np.random.default_rng(seed)
    mujoco.mj_forward(runtime.model, runtime.data)
    sensor = BatchedV9Sensors(runtime.model, runtime.data, task.sensors, rng=np.random.default_rng(seed + 1))
    rows = {key: [] for key in ("rgb", "lidar", "valid", "gravity", "label", "visibility_label", "scene_id", "kind")}
    regions = task.manifest["rules"]["legal_regions"]
    attempts = 0
    try:
        while len(rows["rgb"]) < count:
            attempts += 1
            if attempts > count * 100:
                raise RuntimeError("insufficient valid random training viewpoints")
            region = regions[int(rng.integers(len(regions)))]
            xy = rng.uniform(np.asarray(region["low"])[:2] + .25, np.asarray(region["high"])[:2] - .25)
            yaw = float(rng.uniform(-math.pi, math.pi))
            along, across = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
            heights = []
            for delta in (np.zeros(2), .18 * along, -.18 * along, .15 * across, -.15 * across):
                # Sample below high ceilings as well as on raised platforms;
                # a ray starting above a tunnel roof would miss its usable floor.
                origin = np.array([*(xy + delta), .50 if attempts % 2 else 1.0])
                hit = sensor._ray_distance(origin, np.array([0., 0., -1.]))
                heights.append(origin[2] - hit if hit is not None else -10.)
            heights = np.asarray(heights)
            if np.min(heights) < -.05 or np.max(heights) > .8 or np.ptp(heights) > .11:
                continue
            pitch = -math.atan2(heights[1] - heights[2], .36) + float(rng.uniform(-.04, .04))
            roll = math.atan2(heights[3] - heights[4], .30) + float(rng.uniform(-.03, .03))
            runtime.data.qpos[runtime.base_qadr:runtime.base_qadr + 7] = [*xy, heights[0] + rng.uniform(.275, .32),
                                                                       *quaternion(roll, pitch, yaw)]
            runtime.data.qpos[runtime.qadr] = DEFAULT_JOINT_POSITION
            mujoco.mj_forward(runtime.model, runtime.data)
            # Reject views whose body starts inside a wall. This is a training
            # geometry check and is not exposed in the saved input features.
            radial = [sensor._ray_distance(runtime.data.xpos[sensor.base_id],
                                          np.array([math.cos(a), math.sin(a), 0.]))
                      for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
            if any(hit is not None and hit < .24 for hit in radial):
                continue
            distances, valid, fraction = sensor.sample_lidar()
            if sparse_views and valid[24:49].mean() > .6:
                continue
            packet = SensorPacket(len(rows["rgb"]) * .1, distances, valid, fraction, sensor.sample_rgb())
            labels, visible = label_corridors(sensor)
            for key, value in (("rgb", np.rint(packet.rgb * 255).clip(0, 255).astype(np.uint8)),
                               ("lidar", packet.lidar_distance), ("valid", packet.lidar_valid.astype(np.float32)),
                               ("gravity", runtime.data.xmat[sensor.base_id].reshape(3, 3).T @ np.array([0., 0., -1.])),
                               ("label", labels), ("visibility_label", visible), ("scene_id", 1_000_000), ("kind", 0)):
                rows[key].append(value)
            if len(rows["rgb"]) % 200 == 0:
                if checkpoint is not None:
                    np.savez_compressed(checkpoint, **{key: np.asarray(value) for key, value in rows.items()})
                print(json.dumps({"reference_samples": len(rows["rgb"]), "attempts": attempts}), flush=True)
    finally:
        sensor.close()
    return {key: np.asarray(value) for key, value in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=160)
    parser.add_argument("--validation-scenes", type=int, default=48)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--seed", type=int, default=120201)
    parser.add_argument("--capture", type=Path,
                        help="existing evaluation report JSON to label instead of generating synthetic scenes")
    parser.add_argument("--augment-views", type=int, default=1)
    parser.add_argument("--capture-stride", type=int, default=1)
    parser.add_argument("--reference-samples", type=int, default=0,
                        help="uniform training viewpoints in the reference scene, without route sampling")
    parser.add_argument("--sparse-views", action="store_true",
                        help="retain low-front-coverage reference viewpoints for perception training")
    args = parser.parse_args()
    if min(args.scenes, args.validation_scenes, args.views) < 1:
        parser.error("scene and view counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    task = load_task(args.task)
    if args.reference_samples:
        rows = sample_reference(task, args.reference_samples, args.seed, sparse_views=args.sparse_views,
                                checkpoint=args.output / "partial.npz")
        path = args.output / "reference.npz"
        np.savez_compressed(path, **rows)
        preview(rows, args.output / "reference.png")
        report = {"scope": "public-scene random-view training data, not independent validation",
                  "rows": len(rows["rgb"]), "seed": args.seed,
                  "sparse_views": args.sparse_views,
                  "label_counts": np.bincount(rows["label"].ravel(), minlength=3).tolist(),
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "task": task.id, "scene_sha256": hashlib.sha256(task.scene.read_bytes()).hexdigest()}
        (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return
    if args.capture:
        if min(args.augment_views, args.capture_stride) < 1:
            parser.error("augmentation views and capture stride must be positive")
        rows = label_capture(task, args.capture, views=args.augment_views, stride=args.capture_stride, seed=args.seed)
        np.savez_compressed(args.output / "capture.npz", **rows)
        preview(rows, args.output / "capture.png")
        print(json.dumps({"rows": len(rows["rgb"]), "label_counts": np.bincount(rows["label"].ravel(), minlength=3).tolist(),
                          "scope": "offline geometric labels of legal archived images; not policy inputs"}))
        return
    sensors = task.sensors
    report = {"scope": "synthetic RGB/LiDAR support supervision; no physical traversal result", "seed": args.seed,
              "class_order": ["unsafe", "supported", "unobserved"], "directions_deg": [-25, 0, 25],
              "kinds": list(KINDS), "split_unit": "independently generated whole scene", "splits": {}}
    for split, scenes, seed in (("train", args.scenes, args.seed), ("validation", args.validation_scenes, args.seed + 50000)):
        rows = generate(sensors, scenes, args.views, seed)
        path = args.output / f"{split}.npz"
        np.savez_compressed(path, **rows)
        preview(rows, args.output / f"{split}.png")
        report["splits"][split] = {"rows": len(rows["rgb"]), "scenes": scenes,
                                  "label_counts": np.bincount(rows["label"].ravel(), minlength=3).tolist(),
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
