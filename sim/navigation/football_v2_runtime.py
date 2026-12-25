# SPDX-License-Identifier: Apache-2.0
"""V2 football detection, monocular range, projection, and confirmation."""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FootballObservation:
    stamp_s: float
    confidence: float
    bbox_normalized: tuple[float, float, float, float]
    forward_m: float
    euclidean_m: float
    world_xy: tuple[float, float]


@dataclass(frozen=True)
class FootballReport:
    stamp_s: float
    confidence: float
    world_xy: tuple[float, float]
    observations: int
    forward_m: float
    euclidean_m: float


class FootballV2DetectorRange:
    """Run the handed-over detector and range ONNX sessions on RGB64."""

    def __init__(self, detector_path, range_path, *, confidence_threshold=.5):
        import onnxruntime as ort

        self.detector_path = Path(detector_path).resolve()
        self.range_path = Path(range_path).resolve()
        self.confidence_threshold = float(confidence_threshold)
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence threshold must be in [0,1]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.detector = ort.InferenceSession(
            str(self.detector_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.ranger = ort.InferenceSession(
            str(self.range_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if self.detector.get_inputs()[0].name != "obs":
            raise ValueError("detector input contract must be named obs")
        if self.ranger.get_inputs()[0].name != "bbox":
            raise ValueError("range input contract must be named bbox")

    def detect(self, rgb):
        rgb = np.asarray(rgb, dtype=np.float32)
        if rgb.ndim != 4 or rgb.shape[1:] != (3, 64, 64):
            raise ValueError("rgb must have shape [B,3,64,64]")
        if not np.isfinite(rgb).all():
            raise ValueError("rgb must be finite")
        return np.asarray(self.detector.run(None, {"obs": rgb})[0], dtype=np.float32)

    def estimate_range(self, boxes):
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        return np.asarray(self.ranger.run(None, {"bbox": boxes})[0], dtype=np.float32)


def project_ball_to_start_frame(
    bbox_normalized,
    forward_m,
    *,
    robot_xy,
    robot_yaw,
    camera_mount_xyz,
    camera_mount_quat_wxyz,
):
    """Project a detected football center to the reset start frame.

    The handover range model predicts distance along the camera optical axis.
    Bounding-box horizontal position converts to camera-frame lateral offset
    using the documented fx=41.5686 at RGB64. Vertical components are not used
    because the reported result is a planar position.
    """
    box = np.asarray(bbox_normalized, dtype=float)
    robot_xy = np.asarray(robot_xy, dtype=float)
    mount = np.asarray(camera_mount_xyz, dtype=float)
    quat = np.asarray(camera_mount_quat_wxyz, dtype=float)
    if box.shape != (4,) or not np.isfinite([*box, forward_m, *robot_xy, *mount, *quat, robot_yaw]).all():
        raise ValueError("football projection inputs must be finite")
    if not 0 <= box[0] < box[2] <= 1 or not 0 <= box[1] < box[3] <= 1:
        raise ValueError("invalid normalized bounding box")
    if forward_m <= 0:
        raise ValueError("forward range must be positive")
    if mount.shape != (3,) or quat.shape != (4,) or abs(np.linalg.norm(quat) - 1) > 1e-6:
        raise ValueError("invalid camera mount transform")

    center_x = float((box[0] + box[2]) * 32.0)
    left_camera = -forward_m * (center_x - 31.5) / 41.5686
    w, x, y, z = quat
    camera_rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    camera_point = camera_rotation @ np.array([forward_m, left_camera, 0.0])
    base_point = mount + camera_point
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    world = robot_xy + np.array([[c, -s], [s, c]]) @ base_point[:2]
    return tuple(float(value) for value in world)


class FootballTracker:
    """Confirm one stable football after repeated spatially consistent frames."""

    def __init__(self, *, min_observations=3, association_radius_m=.75, timeout_s=2.0):
        if min_observations < 1 or association_radius_m <= 0 or timeout_s <= 0:
            raise ValueError("invalid football tracker bounds")
        self.min_observations = int(min_observations)
        self.association_radius_m = float(association_radius_m)
        self.timeout_s = float(timeout_s)
        self.points = []
        self.forward = []
        self.euclidean = []
        self.confidence = []
        self.last_stamp = None
        self.reported = None

    def observe(self, observation):
        if not isinstance(observation, FootballObservation):
            raise TypeError("observe expects FootballObservation")
        if self.last_stamp is not None and observation.stamp_s <= self.last_stamp:
            return None
        if self.last_stamp is not None and observation.stamp_s - self.last_stamp > self.timeout_s:
            self.points.clear()
            self.forward.clear()
            self.euclidean.clear()
            self.confidence.clear()
        if self.points:
            center = np.mean(np.asarray(self.points), axis=0)
            if np.linalg.norm(center - np.asarray(observation.world_xy)) > self.association_radius_m:
                return None
        self.last_stamp = float(observation.stamp_s)
        self.points.append(np.asarray(observation.world_xy, dtype=float))
        self.forward.append(float(observation.forward_m))
        self.euclidean.append(float(observation.euclidean_m))
        self.confidence.append(float(observation.confidence))
        if self.reported is not None or len(self.points) < self.min_observations:
            return None
        self.reported = FootballReport(
            stamp_s=float(observation.stamp_s),
            confidence=float(np.mean(self.confidence)),
            world_xy=tuple(float(v) for v in np.median(np.asarray(self.points), axis=0)),
            observations=len(self.points),
            forward_m=float(np.median(self.forward)),
            euclidean_m=float(np.median(self.euclidean)),
        )
        return self.reported


def observations_from_batch(
    detection,
    ranges,
    rgb_stamp_s,
    *,
    robot_xy,
    robot_yaw,
    camera_mount_xyz,
    camera_mount_quat_wxyz,
    confidence_threshold=.5,
    min_range_m=.7,
    max_range_m=3.1,
    box_edge_margin=.08,
):
    """Convert detected boxes and ranges into projected observations."""
    detections = np.asarray(detection, dtype=float).reshape(-1, 5)
    ranges = np.asarray(ranges, dtype=float).reshape(-1, 2)
    edge_margin = float(box_edge_margin)
    if len(detections) != len(ranges):
        raise ValueError("detection and range batch sizes differ")
    if not 0 <= edge_margin < .5:
        raise ValueError("box_edge_margin must be in [0,.5)")
    observations = []
    for det, distance in zip(detections, ranges):
        confidence, xmin, ymin, xmax, ymax = det
        forward, euclidean = distance
        if confidence < confidence_threshold or not min_range_m <= forward <= max_range_m:
            continue
        if xmax <= xmin or ymax <= ymin:
            continue
        # A clipped box does not identify the projected object centre. Reject
        # it rather than letting a border hit seed the confirmation tracker.
        if (
            xmin <= edge_margin
            or ymin <= edge_margin
            or xmax >= 1.0 - edge_margin
            or ymax >= 1.0 - edge_margin
        ):
            continue
        world_xy = project_ball_to_start_frame(
            (xmin, ymin, xmax, ymax),
            forward,
            robot_xy=robot_xy,
            robot_yaw=robot_yaw,
            camera_mount_xyz=camera_mount_xyz,
            camera_mount_quat_wxyz=camera_mount_quat_wxyz,
        )
        observations.append(
            FootballObservation(
                stamp_s=float(rgb_stamp_s),
                confidence=float(confidence),
                bbox_normalized=(float(xmin), float(ymin), float(xmax), float(ymax)),
                forward_m=float(forward),
                euclidean_m=float(euclidean),
                world_xy=world_xy,
            )
        )
    return observations
