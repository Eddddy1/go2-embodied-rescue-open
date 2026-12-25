# SPDX-License-Identifier: Apache-2.0
"""Visibility-limited corridor labels: judge support only from points the camera can see."""
from __future__ import annotations

import math

import numpy as np

ANGLES = np.deg2rad([-25., 0., 25.])
DISTANCES = np.arange(.30, 1.49, .10)
LATERALS = (-.15, 0., .15)
MIN_VISIBLE = .15
NEAR_VISIBLE = 99.0  # near-ground invisibility is normal for a level camera
SLOPE_LIMIT_PER_M = 1.5


def _project(camera_origin, camera_rotation, point):
    delta = point - camera_origin
    local = delta @ camera_rotation
    depth = -local[2]
    if depth <= .05:
        return None
    u = .5 + local[0] / depth / (2 * (4 / 3) * math.tan(math.radians(30)))
    v = .5 - local[1] / depth / (2 * math.tan(math.radians(30)))
    return u, v, depth


def label_corridors_v2(sensor):
    origin = np.asarray(sensor.data.xpos[sensor.base_id]).copy()
    rotation = np.asarray(sensor.data.xmat[sensor.base_id]).reshape(3, 3)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    camera_origin = origin + rotation @ sensor.camera_position
    camera_rotation = rotation @ sensor.camera_rotation
    labels, fractions = [], []
    for offset in ANGLES:
        angle = yaw + offset
        along = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-along[1], along[0]])
        samples = []
        total = 0
        for distance in DISTANCES:
            for lateral in LATERALS:
                total += 1
                xy = origin[:2] + distance * along + lateral * across
                ray_origin = np.array([*xy, origin[2] + .20])
                drop = sensor._ray_distance(ray_origin, np.array([0., 0., -1.]))
                if drop is None:
                    continue
                height = ray_origin[2] - drop
                target = np.array([*xy, height + .006])
                projected = _project(camera_origin, camera_rotation, target)
                if projected is None:
                    continue
                u, v, depth = projected
                if not (0 <= u <= 1 and 0 <= v <= 1):
                    continue
                delta = target - camera_origin
                norm = float(np.linalg.norm(delta))
                hit = sensor._ray_distance(camera_origin, delta / norm)
                if hit is None or abs(hit - norm) > .04:
                    continue
                samples.append((float(distance), float(lateral), float(height)))
        fraction = len(samples) / total
        fractions.append(fraction)
        if fraction < MIN_VISIBLE or not any(sample[0] <= NEAR_VISIBLE for sample in samples):
            labels.append(2)
            continue
        heights = np.array([sample[2] for sample in samples])
        distances = np.array([sample[0] for sample in samples])
        laterals = np.array([sample[1] for sample in samples])
        supported = bool(np.all(heights >= origin[2] - .65) and np.all(heights <= origin[2] + .35))
        if supported:
            for lateral in LATERALS:
                line = np.abs(laterals - lateral) < 1e-6
                if not line.any():
                    continue
                order = np.argsort(distances[line])
                d = distances[line][order]
                h = heights[line][order]
                if len(d) >= 2 and np.max(np.abs(np.diff(h)) / np.maximum(np.diff(d), 1e-6)) > SLOPE_LIMIT_PER_M:
                    supported = False
                    break
        # A corridor whose only visible ground is far away is not certified.
        labels.append(1 if supported else 0)
    return np.asarray(labels, np.int64), np.asarray(fractions, np.float32)
