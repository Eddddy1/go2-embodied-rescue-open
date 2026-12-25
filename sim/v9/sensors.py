# SPDX-License-Identifier: Apache-2.0
"""Versioned virtual RGB and LiDAR sensing for Go2 interface v1.0.05."""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from sim.competition_sensors import preprocess_rgb


@dataclass(frozen=True)
class SensorPacket:
    stamp_s: float
    lidar_distance: np.ndarray
    lidar_valid: np.ndarray
    lidar_valid_fraction: float
    rgb: np.ndarray


def _rotation_from_xyaxes(xyaxes) -> np.ndarray:
    values = np.asarray(xyaxes, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("camera xyaxes must contain two finite 3-vectors")
    x, y = values[:3], values[3:]
    if abs(np.linalg.norm(x) - 1) > 1e-6 or abs(np.linalg.norm(y) - 1) > 1e-6:
        raise ValueError("camera xyaxes vectors must be normalized")
    if abs(float(x @ y)) > 1e-6:
        raise ValueError("camera xyaxes vectors must be orthogonal")
    z = np.cross(x, y)
    return np.column_stack((x, y, z))


class V9Sensors:
    """Sample the public reference-task RGB and LiDAR profiles."""

    horizontal_angles = np.deg2rad(np.arange(-180, 180, 5, dtype=float))
    vertical_angles = np.deg2rad(np.arange(-48, 49, 12, dtype=float))

    def __init__(self, model, data, sensors, *, rng=None):
        self.model, self.data = model, data
        self.config = sensors
        if sensors.get("schema_version") != "go2-sensors/1":
            raise ValueError("unsupported sensor schema")
        self.rng = rng if rng is not None else np.random.default_rng()
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        if self.base_id < 0:
            raise ValueError("base_link body is required")
        self.up = -np.asarray(model.opt.gravity, dtype=float)
        self.up /= np.linalg.norm(self.up)
        lidar = sensors["lidar"]
        camera = sensors["camera"]
        if (
            int(lidar["horizontal_samples"]),
            int(lidar["vertical_channels"]),
            float(lidar["vertical_fov_deg"]),
        ) != (72, 9, 96):
            raise ValueError("reference LiDAR must be 72x9 over 96 degrees")
        self.lidar_position = np.asarray(lidar["position_m"], dtype=float)
        self.range_min = float(lidar["range_min_m"])
        self.range_max = float(lidar["range_max_m"])
        self.range_noise = float(lidar["noise_std_m"])
        self.dropout = float(lidar["dropout_probability"])
        self.min_relative_height = float(sensors.get(
            "lidar_min_relative_height_m",
            sensors.get("lidar_min_relative_height_m", -0.22),
        ))
        camera_values = (
            int(camera["width"]),
            int(camera["height"]),
            float(camera["fovy_deg"]),
        )
        if camera_values != (320, 240, 60):
            raise ValueError("reference camera must be 320x240 with 60 degree vFOV")
        self.camera_position = np.asarray(camera["position_m"], dtype=float)
        self.camera_rotation = _rotation_from_xyaxes(camera["xyaxes"])
        self.capture_native_rgb = False
        self.native_rgb = None
        self._renderer = mujoco.Renderer(model, height=240, width=320)
        self._scene_option = mujoco.MjvOption()
        self._scene_option.geomgroup[:] = 0
        for group in (0, 2, 3):
            self._scene_option.geomgroup[group] = 1
        self._ray_groups = np.zeros(6, dtype=np.uint8)
        self._ray_groups[[0, 3]] = 1
        self._robot_bodies = {self.base_id}
        for body in range(model.nbody):
            ancestor = body
            while ancestor:
                if ancestor == self.base_id:
                    self._robot_bodies.add(body)
                    break
                ancestor = int(model.body_parentid[ancestor])
        self._robot_geom = np.isin(model.geom_bodyid, tuple(self._robot_bodies))

    def close(self):
        self._renderer.close()

    def _ray_distance(self, origin, direction):
        offset = 0.0
        geom_id = np.empty(1, dtype=np.int32)
        for _ in range(2 * int(self._robot_geom.sum()) + 8):
            distance = mujoco.mj_ray(
                self.model,
                self.data,
                origin + offset * direction,
                direction,
                self._ray_groups,
                1,
                self.base_id,
                geom_id,
            )
            if distance < 0:
                return None
            distance += offset
            if distance > self.range_max:
                return None
            if self._robot_geom[geom_id[0]]:
                offset = distance + 1e-5
                continue
            return distance if distance >= self.range_min else None
        return None

    def sample_lidar(self):
        base_origin = np.asarray(self.data.xpos[self.base_id], dtype=float)
        base_rotation = np.asarray(self.data.xmat[self.base_id], dtype=float).reshape(3, 3)
        origin = base_origin + base_rotation @ self.lidar_position
        nearest = np.full(72, np.inf, dtype=np.float64)
        raw_valid = 0
        for horizontal, azimuth in enumerate(self.horizontal_angles):
            for elevation in self.vertical_angles:
                local = np.array([
                    math.cos(elevation) * math.cos(azimuth),
                    math.cos(elevation) * math.sin(azimuth),
                    math.sin(elevation),
                ])
                direction = base_rotation @ local
                hit = self._ray_distance(origin, direction)
                if hit is None or self.rng.random() < self.dropout:
                    continue
                if self.range_noise > 0:
                    hit = float(np.clip(
                        hit + self.rng.normal(0.0, self.range_noise),
                        self.range_min,
                        self.range_max,
                    ))
                # sensor_meta reports valid raw rays before the height-band
                # reduction; a ground return can be valid even if filtered out.
                raw_valid += 1
                endpoint = origin + hit * direction
                if float((endpoint - base_origin) @ self.up) < self.min_relative_height:
                    continue
                nearest[horizontal] = min(nearest[horizontal], hit)
        valid = np.isfinite(nearest)
        distance = np.ones(72, dtype=np.float32)
        distance[valid] = (nearest[valid] / self.range_max).astype(np.float32)
        return distance, valid, raw_valid / 648.0

    def sample_rgb(self):
        self._renderer.update_scene(self.data, scene_option=self._scene_option)
        if self._renderer.scene.nlight:
            self._renderer.scene.lights[0].headlight = 1
        base_origin = np.asarray(self.data.xpos[self.base_id], dtype=float)
        base_rotation = np.asarray(self.data.xmat[self.base_id], dtype=float).reshape(3, 3)
        rotation = base_rotation @ self.camera_rotation
        origin = base_origin + base_rotation @ self.camera_position
        forward = -rotation[:, 2]
        up = rotation[:, 1]
        for camera in self._renderer.scene.camera:
            camera.pos[:] = origin
            camera.forward[:] = forward
            camera.up[:] = up
            camera.orthographic = 0
            near = float(camera.frustum_near)
            half = near * math.tan(math.radians(60.0) / 2)
            camera.frustum_bottom = -half
            camera.frustum_top = half
            camera.frustum_center = 0
            camera.frustum_width = half * 320 / 240
        raw_frame = self._renderer.render()
        if self.capture_native_rgb:
            self.native_rgb = raw_frame
        return preprocess_rgb(raw_frame)

    def sample(self, stamp_s=None):
        stamp = float(self.data.time if stamp_s is None else stamp_s)
        if not np.isfinite(stamp):
            raise ValueError("sensor timestamp must be finite")
        distance, valid, fraction = self.sample_lidar()
        rgb = self.sample_rgb()
        return SensorPacket(stamp, distance, valid, fraction, rgb)


class BatchedV9Sensors(V9Sensors):
    """Compute the same virtual LiDAR rays in one MuJoCo call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._vectors = np.array([
            [math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
            for azimuth in self.horizontal_angles for elevation in self.vertical_angles
        ])
        self._ray_distances = np.empty(len(self._vectors), dtype=np.float64)
        self._geom_ids = np.empty(len(self._vectors), dtype=np.int32)

    def sample_lidar(self):
        base_origin = np.asarray(self.data.xpos[self.base_id], dtype=float)
        rotation = np.asarray(self.data.xmat[self.base_id], dtype=float).reshape(3, 3)
        origin = base_origin + rotation @ self.lidar_position
        directions = (self._vectors @ rotation.T).copy(order="C")
        groups = self.model.geom_group[self._robot_geom].copy()
        self.model.geom_group[self._robot_geom] = 5
        try:
            mujoco.mj_multiRay(self.model, self.data, origin, directions.ravel(), self._ray_groups,
                               True, -1, self._geom_ids, self._ray_distances, None,
                               len(directions), self.range_max)
        finally:
            self.model.geom_group[self._robot_geom] = groups
        nearest = np.full(72, np.inf)
        raw_valid = 0
        projected = directions @ self.up
        mount_height = (origin - base_origin) @ self.up
        for index in np.flatnonzero((self._ray_distances >= self.range_min) & (self._ray_distances <= self.range_max)):
            hit = self._ray_distances[index]
            if self.rng.random() < self.dropout:
                continue
            if self.range_noise > 0:
                hit = float(np.clip(hit + self.rng.normal(0.0, self.range_noise), self.range_min, self.range_max))
            raw_valid += 1
            if mount_height + hit * projected[index] < self.min_relative_height:
                continue
            azimuth = index // 9
            nearest[azimuth] = min(nearest[azimuth], hit)
        valid = np.isfinite(nearest)
        distance = np.where(valid, nearest / self.range_max, 1).astype(np.float32)
        return distance, valid, raw_valid / 648.0


def pack_agent_inputs(proprioception, command, packet, now_s):
    """Pack obs[189], rgb and sensor_meta exactly as interface v1.0.05."""
    if not isinstance(packet, SensorPacket):
        raise TypeError("packet must be a SensorPacket")
    now_s = float(now_s)
    age = now_s - packet.stamp_s
    if not math.isfinite(now_s) or age < -1e-6:
        raise ValueError("invalid sensor/control timestamp")
    gyro = np.asarray(proprioception["gyro"], dtype=np.float32)
    gravity = np.asarray(proprioception["gravity"], dtype=np.float32)
    command = np.asarray(command, dtype=np.float32)
    q_delta = np.asarray(proprioception["q_delta"], dtype=np.float32)
    qd = np.asarray(proprioception["qd"], dtype=np.float32)
    previous = np.asarray(proprioception["previous_action"], dtype=np.float32)
    if any(value.shape != (3,) for value in (gyro, gravity, command)):
        raise ValueError("gyro, gravity and command must be 3-vectors")
    if any(value.shape != (12,) for value in (q_delta, qd, previous)):
        raise ValueError("joint observations and previous action must be 12-vectors")
    obs = np.concatenate((
        gyro * np.float32(.25),
        gravity,
        command,
        q_delta,
        qd * np.float32(.05),
        previous,
        packet.lidar_distance,
        packet.lidar_valid.astype(np.float32),
    )).astype(np.float32)
    if obs.shape != (189,) or not np.isfinite(obs).all():
        raise ValueError("packed Agent observation must be finite [189]")
    sensor_meta = np.array([
        max(0.0, age),
        max(0.0, age),
        1.0,
        packet.lidar_valid_fraction,
        0.0,
        0.0,
        1.0,
        1.0,
    ], dtype=np.float32)
    return obs[None], np.asarray(packet.rgb, dtype=np.float32)[None], sensor_meta[None]
