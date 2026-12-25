# SPDX-License-Identifier: Apache-2.0
"""User-clarified height filtering with otherwise provisional local sensors.

The internal ray geometry uses simulator transforms to implement a physical
sensor. The public sample contains only 72 ranges/valid flags, gyro and optional
RGB. It never exposes robot/world position, obstacle XYZ or scene object names.

Default height rule, clarified by the user on 2026-11-17: retain hit heights
``h >= -0.22m`` along gravity-up relative to the robot base/root reference
origin, with no upper height limit. This is not height above a ground map.
The explicit legacy ``mount_band`` mode preserves historical local diagnostics.
Other mounting/ray alignment details remain provisional. Default ranges are
Euclidean lengths. No return, out-of-range or filtered hit is NaN/invalid,
never evidence of free space. Nine elevations include both [-48,+48] endpoints.

The opt-in ``gravity_aligned_horizontal_min`` mode is a local virtual scanner
for the 2-D navigator. Its ray bundles are stabilized to gravity, its zero
azimuth is the robot root's projected +x axis, and each hit is projected onto
the horizontal plane before aggregation. It is not the official scanner
implementation, nor evidence of ground support, slope or overhead clearance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import mujoco

if TYPE_CHECKING:
    from sim.navigation import SensorFrame


@dataclass(frozen=True)
class LocalSensorConfig:
    status: str = "provisional_local"
    schema: str = "go2-local-sensors/1"
    mount_body_name: str = "base_link"
    mount_site_name: str | None = None
    mount_position_m: tuple[float, float, float] = (0.22, 0.0, 0.06)
    mount_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    # Explicit camera-link pose relative to the named body/site.  None keeps
    # the historical co-mounted camera so archived configs remain replayable.
    rgb_mount_body_name: str | None = None
    rgb_mount_site_name: str | None = None
    rgb_mount_position_m: tuple[float, float, float] | None = None
    rgb_mount_quat_wxyz: tuple[float, float, float, float] | None = None
    robot_root_body_name: str = "base_link"
    gyro_sensor_name: str | None = "imu_gyro"
    horizontal_bins: int = 72
    vertical_beams: int = 9
    vertical_fov_deg: float = 96.0
    min_range_m: float = 0.05
    max_range_m: float = 12.0
    rate_hz: float = 10.0
    height_filter_mode: str = "base_lower_bound"
    min_height_from_base_m: float = -0.22
    height_band_m: tuple[float, float] = (-0.25, 0.25)
    lidar_measurement_mode: str = "euclidean_min"
    geom_groups: tuple[int, ...] = (0, 3)
    rgb_enabled: bool = False
    rgb_width: int = 320
    rgb_height: int = 240
    rgb_vfov_deg: float = 60.0
    rgb_output_size: int = 64
    official_sensor_meta: str = "unknown; no official sensors.json supplied"

    def __post_init__(self):
        if self.status != "provisional_local" or self.schema != "go2-local-sensors/1":
            raise ValueError("Local sensor configuration must be labelled provisional_local")
        if self.horizontal_bins != 72 or self.vertical_beams != 9 or self.vertical_fov_deg != 96:
            raise ValueError("Local baseline requires 72 horizontal x 9 vertical beams over 96 degrees")
        if self.rate_hz != 10 or self.min_range_m != .05 or self.max_range_m != 12:
            raise ValueError("Local baseline uses 10Hz and 0.05–12m")
        if self.height_filter_mode not in ("base_lower_bound", "mount_band"):
            raise ValueError("height_filter_mode must be base_lower_bound or legacy mount_band")
        if not math.isfinite(self.min_height_from_base_m):
            raise ValueError("min_height_from_base_m must be finite")
        if len(self.height_band_m) != 2 or not self.height_band_m[0] < 0 < self.height_band_m[1]:
            raise ValueError("height_band_m must straddle the sensor origin")
        if self.lidar_measurement_mode not in ("euclidean_min", "gravity_aligned_horizontal_min"):
            raise ValueError("Unknown provisional local lidar_measurement_mode")
        if len(self.mount_position_m) != 3 or len(self.mount_quat_wxyz) != 4:
            raise ValueError("Invalid mounting transform dimensions")
        if not np.isfinite((*self.mount_position_m, *self.mount_quat_wxyz, *self.height_band_m)).all():
            raise ValueError("Mount transform and height band must be finite")
        if abs(np.linalg.norm(self.mount_quat_wxyz) - 1) > 1e-6:
            raise ValueError("Mount quaternion must be normalized (w,x,y,z)")
        separate_rgb = self.rgb_mount_position_m is not None or self.rgb_mount_quat_wxyz is not None
        if separate_rgb:
            if self.rgb_mount_position_m is None or self.rgb_mount_quat_wxyz is None:
                raise ValueError("Camera position and quaternion must be provided together")
            if len(self.rgb_mount_position_m) != 3 or len(self.rgb_mount_quat_wxyz) != 4:
                raise ValueError("Invalid camera mounting transform dimensions")
            if not np.isfinite((*self.rgb_mount_position_m, *self.rgb_mount_quat_wxyz)).all():
                raise ValueError("Camera mounting transform must be finite")
            if abs(np.linalg.norm(self.rgb_mount_quat_wxyz) - 1) > 1e-6:
                raise ValueError("Camera quaternion must be normalized (w,x,y,z)")
        elif self.rgb_mount_body_name is not None or self.rgb_mount_site_name is not None:
            raise ValueError("Camera body/site requires an explicit camera transform")
        if self.rgb_mount_body_name is not None and self.rgb_mount_site_name is not None:
            raise ValueError("Camera mount must identify a body or a site, not both")
        if any(g not in range(6) for g in self.geom_groups):
            raise ValueError("MuJoCo geom group must be in 0..5")
        if (self.rgb_width, self.rgb_height, self.rgb_vfov_deg, self.rgb_output_size) != (320, 240, 60, 64):
            raise ValueError("RGB contract is 320x240/vFOV60 -> full-frame bilinear 64x64")

    @classmethod
    def from_json(cls, path: str | Path) -> "LocalSensorConfig":
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        # Configs saved before the user clarification used a mount-relative
        # band. Preserve that explicit historical diagnostic on reload; fresh
        # configs written by this version always include the new mode field.
        content.setdefault("height_filter_mode", "mount_band")
        for key in ("mount_position_m", "mount_quat_wxyz", "rgb_mount_position_m",
                    "rgb_mount_quat_wxyz", "height_band_m", "geom_groups"):
            if key in content and content[key] is not None:
                content[key] = tuple(content[key])
        return cls(**content)

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def preprocess_rgb(image: np.ndarray, *, legacy_center_crop: bool = False) -> np.ndarray:
    """RGB uint8 HWC -> full-frame half-pixel bilinear 64x64, CHW /255.

    Guide v1.0.02 section 5.2 requires direct resizing of the entire 320x240
    image, without cropping. ``legacy_center_crop=True`` reproduces the old
    nonconforming local dataset preprocessing and must not be used for the
    guide contract.
    """
    if image.shape != (240, 320, 3) or image.dtype != np.uint8:
        raise ValueError("RGB frame must be uint8 [240,320,3]")
    if not isinstance(legacy_center_crop, (bool, np.bool_)):
        raise TypeError("legacy_center_crop must be an explicit boolean")
    source = (image[:, 40:280] if legacy_center_crop else image).astype(np.float32)
    # Half-pixel sample centres, bilinear interpolation, no hidden dependency
    # on image-library antialias defaults or integer rounding.
    source_height, source_width = source.shape[:2]
    coordinates_x = (np.arange(64, dtype=np.float32) + .5) * (source_width / 64) - .5
    coordinates_y = (np.arange(64, dtype=np.float32) + .5) * (source_height / 64) - .5
    lower_x, lower_y = np.floor(coordinates_x).astype(int), np.floor(coordinates_y).astype(int)
    upper_x, upper_y = np.minimum(lower_x + 1, source_width-1), np.minimum(lower_y + 1, source_height-1)
    weight_x, weight_y = coordinates_x-lower_x, coordinates_y-lower_y
    horizontal = source[:, lower_x] * (1-weight_x)[None, :, None] + source[:, upper_x] * weight_x[None, :, None]
    resized = horizontal[lower_y] * (1-weight_y)[:, None, None] + horizontal[upper_y] * weight_y[:, None, None]
    return np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.float32) / np.float32(255)


class CompetitionSensors:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 config: LocalSensorConfig | None = None):
        self.model, self.data = model, data
        self.config = config or LocalSensorConfig()
        cfg = self.config
        self._root_id = self._named_id(mujoco.mjtObj.mjOBJ_BODY, cfg.robot_root_body_name)
        if self._root_id == 0:
            raise ValueError("Robot root cannot be world")
        self._mount_type = mujoco.mjtObj.mjOBJ_SITE if cfg.mount_site_name else mujoco.mjtObj.mjOBJ_BODY
        self._mount_id = self._named_id(self._mount_type, cfg.mount_site_name or cfg.mount_body_name)
        robot_bodies = {self._root_id}
        for body in range(model.nbody):
            ancestor = body
            while ancestor:
                if ancestor == self._root_id:
                    robot_bodies.add(body)
                    break
                ancestor = int(model.body_parentid[ancestor])
        self._robot_geom = np.isin(model.geom_bodyid, tuple(robot_bodies))
        self._gyro_id = (self._named_id(mujoco.mjtObj.mjOBJ_SENSOR, cfg.gyro_sensor_name)
                         if cfg.gyro_sensor_name else None)
        if self._gyro_id is not None and (model.sensor_dim[self._gyro_id] != 3 or
                model.sensor_type[self._gyro_id] != mujoco.mjtSensor.mjSENS_GYRO):
            raise ValueError("gyro_sensor_name must reference a three-axis gyro")
        self.angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
        elevation = np.deg2rad(np.linspace(-48, 48, 9))
        a, e = self.angles[:, None], elevation[None, :]
        self._rays = np.stack(np.broadcast_arrays(np.cos(e) * np.cos(a),
                              np.cos(e) * np.sin(a), np.sin(e)), axis=-1)
        self._mount_rotation = np.empty(9)
        mujoco.mju_quat2Mat(self._mount_rotation, np.asarray(cfg.mount_quat_wxyz, dtype=float))
        self._mount_rotation = self._mount_rotation.reshape(3, 3)
        self._rgb_mount_type = self._mount_type
        self._rgb_mount_id = self._mount_id
        self._rgb_mount_rotation = None
        if cfg.rgb_mount_position_m is not None:
            if cfg.rgb_mount_site_name:
                self._rgb_mount_type = mujoco.mjtObj.mjOBJ_SITE
                self._rgb_mount_id = self._named_id(self._rgb_mount_type, cfg.rgb_mount_site_name)
            elif cfg.rgb_mount_body_name:
                self._rgb_mount_type = mujoco.mjtObj.mjOBJ_BODY
                self._rgb_mount_id = self._named_id(self._rgb_mount_type, cfg.rgb_mount_body_name)
            self._rgb_mount_rotation = np.empty(9)
            mujoco.mju_quat2Mat(self._rgb_mount_rotation, np.asarray(cfg.rgb_mount_quat_wxyz, dtype=float))
            self._rgb_mount_rotation = self._rgb_mount_rotation.reshape(3, 3)
        self._groups = np.zeros(6, dtype=np.uint8)
        self._groups[list(cfg.geom_groups)] = 1
        gravity = np.asarray(model.opt.gravity)
        self._up = -gravity / np.linalg.norm(gravity) if np.linalg.norm(gravity) > 0 else np.array([0., 0., 1.])
        self._last_stamp: float | None = None
        self._renderer = None

    def _named_id(self, kind, name: str) -> int:
        identifier = mujoco.mj_name2id(self.model, kind, name)
        if identifier < 0:
            raise ValueError(f"Required sensor mounting/object name missing: {name}")
        return identifier

    def reset(self) -> None:
        self._last_stamp = None

    def _mount_transform(self) -> tuple[np.ndarray, np.ndarray]:
        if self._mount_type == mujoco.mjtObj.mjOBJ_SITE:
            origin, rotation = self.data.site_xpos[self._mount_id], self.data.site_xmat[self._mount_id]
        else:
            origin, rotation = self.data.xpos[self._mount_id], self.data.xmat[self._mount_id]
        rotation = rotation.reshape(3, 3)
        return origin + rotation @ self.config.mount_position_m, rotation @ self._mount_rotation

    def _rgb_mount_transform(self) -> tuple[np.ndarray, np.ndarray]:
        """Camera-link x-forward/y-left/z-up pose; legacy configs co-mount it."""
        if self._rgb_mount_rotation is None:
            return self._mount_transform()
        if self._rgb_mount_type == mujoco.mjtObj.mjOBJ_SITE:
            origin, rotation = self.data.site_xpos[self._rgb_mount_id], self.data.site_xmat[self._rgb_mount_id]
        else:
            origin, rotation = self.data.xpos[self._rgb_mount_id], self.data.xmat[self._rgb_mount_id]
        rotation = rotation.reshape(3, 3)
        return origin + rotation @ self.config.rgb_mount_position_m, rotation @ self._rgb_mount_rotation

    def _ray_range(self, origin: np.ndarray, direction: np.ndarray) -> float | None:
        # mj_ray bodyexclude excludes only one body. Skip intersections with
        # every geom in the entire robot subtree, including articulated legs.
        offset = 0.0
        geom_id = np.empty(1, dtype=np.int32)
        for _ in range(2 * int(self._robot_geom.sum()) + 8):
            distance = mujoco.mj_ray(self.model, self.data, origin + offset * direction,
                                     direction, self._groups, 1, self._root_id, geom_id)
            if distance < 0:
                return None
            distance += offset
            if distance > self.config.max_range_m:
                return None
            if self._robot_geom[geom_id[0]]:
                offset = distance + 1e-5
                continue
            if distance < self.config.min_range_m:
                return None
            return distance if self._height_allowed(origin, direction, distance) else None
        return None

    def _height_allowed(self, origin: np.ndarray, direction: np.ndarray, distance: float) -> bool:
        vertical = distance * float(direction @ self._up)
        if self.config.height_filter_mode == "mount_band":
            low, high = self.config.height_band_m
            return low <= vertical <= high
        # World/gravity vertical is independent of robot tilt. The reference
        # is the base frame origin, not its inertial COM or LiDAR mount.
        height = float((origin-self.data.xpos[self._root_id]) @ self._up) + vertical
        lower = self.config.min_height_from_base_m
        return height >= lower or math.isclose(height, lower, rel_tol=0., abs_tol=1e-10)

    def _horizontal_scan_rotation(self) -> np.ndarray | None:
        """Gravity-stabilized virtual scan, expressed relative to body heading.

        The mount translation is applied by _mount_transform. The virtual scan
        deliberately uses robot-root heading rather than the mount's yaw/tilt;
        otherwise its azimuth bins would not match a body-forward 2-D planner.
        A vertical robot +x axis has no horizontal heading: return no scan.
        """
        body_forward = self.data.xmat[self._root_id].reshape(3, 3)[:, 0]
        forward = body_forward - np.dot(body_forward, self._up) * self._up
        norm = np.linalg.norm(forward)
        if norm < 1e-6:
            return None
        forward /= norm
        left = np.cross(self._up, forward)
        return np.column_stack((forward, left, self._up))

    def _gyro_z(self) -> float:
        if self._gyro_id is not None:
            address = self.model.sensor_adr[self._gyro_id]
            return float(self.data.sensordata[address + 2])
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, self._mount_type, self._mount_id, velocity, 1)
        return float(velocity[2])

    def _render_rgb(self, origin: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=240, width=320)
            self._rgb_scene_option = mujoco.MjvOption()
            # The official v8 MJB puts course geometry in visual group 3,
            # which MuJoCo hides by default. Preserve the other default group
            # settings while explicitly rendering that course geometry.
            self._rgb_scene_option.geomgroup[3] = 1
        self._renderer.update_scene(self.data, scene_option=self._rgb_scene_option)
        # A local virtual pinhole camera, attached to the configured sensor
        # frame (x forward, z up). The MJB has no camera to silently reuse.
        for camera in self._renderer.scene.camera:
            camera.pos[:] = origin
            camera.forward[:] = rotation[:, 0]
            camera.up[:] = rotation[:, 2]
            camera.orthographic = 0
            near = float(camera.frustum_near)
            half = near * math.tan(math.radians(60) / 2)
            camera.frustum_bottom, camera.frustum_top = -half, half
            camera.frustum_center = 0
            # MuJoCo's GL camera uses a horizontal half-width here.  A factor
            # of two compresses the image horizontally compared with a
            # native fovy=60 named camera at the same 320x240 resolution.
            camera.frustum_width = half * 320 / 240
        return preprocess_rgb(self._renderer.render())

    def sample(self, stamp_s: float | None = None) -> "SensorFrame | None":
        from sim.navigation import SensorFrame
        stamp = float(self.data.time if stamp_s is None else stamp_s)
        if not math.isfinite(stamp):
            raise ValueError("Sensor timestamp must be finite")
        if self._last_stamp is not None:
            if stamp < self._last_stamp:
                self.reset()
            elif stamp - self._last_stamp < .1 - 1e-9:
                return None
        origin, rotation = self._mount_transform()
        horizontal = self.config.lidar_measurement_mode == "gravity_aligned_horizontal_min"
        scan_rotation = self._horizontal_scan_rotation() if horizontal else rotation
        ranges = np.full(72, np.nan, dtype=np.float32)
        if scan_rotation is not None:
            for index, ray_bundle in enumerate(self._rays):
                hits = []
                for ray in ray_bundle:
                    direction = scan_rotation @ ray
                    hit = self._ray_range(origin, direction)
                    if hit is not None:
                        if horizontal:
                            hit *= math.sqrt(max(0., 1 - float(direction @ self._up) ** 2))
                        hits.append(hit)
                if hits:
                    ranges[index] = min(hits)
        valid = np.isfinite(ranges)
        if self.config.rgb_enabled:
            rgb_origin, rgb_rotation = self._rgb_mount_transform()
            rgb = self._render_rgb(rgb_origin, rgb_rotation)
        else:
            rgb = None
        self._last_stamp = stamp
        meta = {
            "status": "provisional_local", "official_sensor_meta": self.config.official_sensor_meta,
            "angles_rad": "linspace(-pi,pi,72,endpoint=False)",
            "frame": ("gravity-up, robot-root projected +x forward, y left; azimuth counterclockwise"
                      if horizontal else "mount x-forward y-left z-up; azimuth counterclockwise"),
            "vertical_beams": 9, "vertical_fov_deg": 96.0,
            "height_filter_mode": self.config.height_filter_mode,
            "height_contract": ("user_clarification_20261117" if self.config.height_filter_mode == "base_lower_bound"
                                and self.config.min_height_from_base_m == -.22 else "local_diagnostic_override"),
            "height_band_m": (list(self.config.height_band_m) if self.config.height_filter_mode == "mount_band" else None),
            "min_height_from_base_m": (self.config.min_height_from_base_m if self.config.height_filter_mode == "base_lower_bound" else None),
            "max_height_from_base_m": None,
            "height_reference": ("gravity-up displacement from robot base/root origin, not mount or ground height"
                                 if self.config.height_filter_mode == "base_lower_bound" else
                                 "legacy gravity-up displacement from mount, not ground height"),
            "other_sensor_contract": "mount, ray alignment and noise remain provisional_local",
            "lidar_measurement_mode": self.config.lidar_measurement_mode,
            "range_definition": ("minimum gravity-horizontal projected range among in-band vertical ray hits"
                                 if horizontal else "minimum Euclidean range among in-band vertical ray hits"),
            "scan_heading_valid": scan_rotation is not None,
            "mount_orientation_semantics": ("gravity-stabilized virtual scan ignores mount rotation; translation retained"
                                            if horizontal else "full mount rotation applied to all rays"),
            "terrain_semantics": "does not certify ground support, slope or overhead clearance",
            "invalid_semantics": "unknown; NaN is not free space",
            "gyro_source": "configured_gyro" if self._gyro_id is not None else "local_virtual_gyro",
            "rgb": "320x240 vfov60 full-frame half-pixel bilinear64 CHW/255" if rgb is not None else "disabled",
            "rgb_mount_semantics": ("explicit independent camera-link x-forward y-left z-up; "
                                    "optical axes x-right=-y_link y-down=-z_link z-forward=x_link"
                                    if self._rgb_mount_rotation is not None else
                                    "legacy co-mounted with lidar"),
        }
        return SensorFrame(stamp_s=stamp, lidar_m=ranges, valid=valid,
                           gyro_z=self._gyro_z(), rgb=rgb, sensor_meta=meta)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
