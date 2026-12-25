# SPDX-License-Identifier: Apache-2.0
"""V9 football detector inputs, visible labels and fresh-frame event scoring."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from sim.competition_sensors import preprocess_rgb
from sim.navigation.football_v2_runtime import FootballObservation
from sim.v9.sensors import _rotation_from_xyaxes
from sim.v9.survey_lidar_poses import rotation_matrix


def set_football(runtime, task, xyz):
    """Set the reference task's dynamic target before the episode."""
    target = task.manifest["target"]
    joint = mujoco.mj_name2id(runtime.model, mujoco.mjtObj.mjOBJ_JOINT, target["joint"])
    geom = mujoco.mj_name2id(runtime.model, mujoco.mjtObj.mjOBJ_GEOM, target["geom"])
    if joint < 0 or geom < 0:
        raise ValueError("the scene does not contain the task football")
    address = runtime.model.jnt_qposadr[joint]
    velocity = runtime.model.jnt_dofadr[joint]
    runtime.data.qpos[address:address + 7] = [*xyz, 1., 0., 0., 0.]
    runtime.data.qvel[velocity:velocity + 6] = 0.
    mujoco.mj_forward(runtime.model, runtime.data)
    return geom


def football_visibility(sensors, geom_id):
    """Return the native box and whether the RGB64 sampler sees the target."""
    renderer = sensors._renderer
    scene = renderer.scene
    geoms = [g for g in scene.geoms[:scene.ngeom] if g.segid >= 0]
    target = [g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid == geom_id for g in geoms]
    if not any(target):
        return None, False
    # Neighboring integer IDs can blend into another valid ID at a rendered
    # edge. Give only the target a green channel and keep all occluders red.
    # Restore the sensor's scene after this scoring-only render.
    flags = scene.flags.copy()
    original_ids = [g.segid for g in geoms]
    pixels = np.empty((240, 320, 3), dtype=np.uint8)
    try:
        if renderer._gl_context:
            renderer._gl_context.make_current()
        scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
        for g, is_target in zip(geoms, target):
            g.segid = (0x00FF00 if is_target else 0x0000FF) - 1
        mujoco.mjr_render(renderer._rect, scene, renderer._mjr_context)
        mujoco.mjr_readPixels(pixels, None, renderer._rect, renderer._mjr_context)
    finally:
        for g, segid in zip(geoms, original_ids):
            g.segid = segid
        np.copyto(scene.flags, flags)
    if renderer._gl_context:
        pixels = pixels[::-1]
    mask = pixels[:, :, 1] > 0
    rows, columns = np.where(mask)
    if len(rows) == 0:
        return None, False
    height, width = mask.shape
    box = np.asarray([columns.min() / width, rows.min() / height,
                      (columns.max() + 1) / width, (rows.max() + 1) / height], dtype=np.float32)
    coverage = preprocess_rgb(np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=2))
    return box, bool(np.any(coverage[0] > 0))


def visible_football_box(sensors, geom_id):
    """Read visible-box labels for the RGB64 scoring path."""
    box, sampled = football_visibility(sensors, geom_id)
    return box if sampled else None


def box_iou(a, b):
    if a is None or b is None:
        return 0.
    first = np.maximum(np.asarray(a[2:4]) - a[:2], 0)
    second = np.maximum(np.asarray(b[2:4]) - b[:2], 0)
    overlap = np.maximum(np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2]), 0)
    intersection = float(np.prod(overlap))
    union = float(np.prod(first) + np.prod(second) - intersection)
    return intersection / union if union > 0 else 0.


class FootballProjection:
    """Approximate a detected ball position from the box and calibrated camera."""

    def __init__(self, camera, radius_m, *, allow_side_clip=False):
        self.mount = np.asarray(camera["position_m"], dtype=float)
        self.rotation = _rotation_from_xyaxes(camera["xyaxes"])
        focal = 32 / math.tan(math.radians(camera["fovy_deg"] / 2))
        self.fx = focal * camera["height"] / camera["width"]
        self.fy = focal
        self.radius = float(radius_m)
        self.allow_side_clip = allow_side_clip
        self.allow_partial_side = False
        self.support_height = None

    def partial_side_diameter(self, prediction):
        confidence, xmin, ymin, xmax, ymax = map(float, prediction)
        width, height = xmax-xmin, ymax-ymin
        single_side = (xmin < .018) != (xmax > .982)
        complete_height = .025 <= ymin < ymax <= .965 and height >= .12
        diameter = height * self.fx / self.fy
        if (self.allow_side_clip and self.allow_partial_side and confidence >= .69
                and single_side and complete_height and width >= max(.043,.40*diameter)):
            return max(width,diameter)
        return None

    def _project(self, prediction):
        confidence, xmin, ymin, xmax, ymax = map(float, prediction)
        width, height = xmax-xmin, ymax-ymin
        if confidence < .50 or width < .032 or height <= 0.:
            return None
        left_edge, right_edge = xmin < .018, xmax > .982
        projected_left, projected_right = xmin, xmax
        if left_edge or right_edge:
            # Use the vertical apparent diameter to bound the missing side.
            # Keep the detector's original box for the actual event.
            partial_diameter = self.partial_side_diameter(prediction)
            diameter = max(width,height * self.fx / self.fy) if partial_diameter is None else partial_diameter
            vertical_clip = ymin < .013 or ymax > .987
            legacy_side = (self.allow_side_clip and left_edge != right_edge and confidence >= .54
                           and width >= .105 and height >= .12 and width >= .67*diameter
                           and (not vertical_clip or height >= .87*width*self.fy/self.fx))
            if partial_diameter is None and not legacy_side:
                return None
            projected_left = xmax-diameter if left_edge else xmin
            projected_right = xmin+diameter if right_edge else xmax
            width = diameter
        left = math.atan((projected_left - .5) * 64 / self.fx)
        right = math.atan((projected_right - .5) * 64 / self.fx)
        bearing = (left + right) * .5
        depth = self.radius * math.cos(bearing) / math.sin((right - left) * .5)
        if not .20 <= depth <= 3.7:
            return None
        center_y = (ymin + ymax) * .5
        if ymax > .987 and ymin > .015:
            center_y = ymin + .5 * width * self.fy / self.fx
        elif ymin < .013 and ymax < .98:
            center_y = ymax - .5 * width * self.fy / self.fx
        right_m = depth * math.tan(bearing)
        upward = -depth * (center_y - .5) * 64 / self.fy
        return confidence, (xmin,ymin,xmax,ymax), depth, np.array([right_m,upward,-depth])

    def ground_height(self, prediction, gravity, body_height):
        """Estimate candidate height above an observed level support plane."""
        projection = self._project(prediction)
        if projection is None or body_height is None:
            return None
        point_camera = projection[-1]
        point_body = self.mount+self.rotation@point_camera
        return float(body_height-np.asarray(gravity)@point_body)

    def _project_bottom_corner(self, prediction, gravity):
        """Resolve a bottom-corner crop using the two visible sphere tangencies."""
        confidence, xmin, ymin, xmax, ymax = map(float, prediction)
        left, right = xmin < .018, xmax > .982
        if (self.support_height is None or not self.allow_side_clip or left == right
                or confidence < .54 or ymax < .987 or ymin < .30 or ymax-ymin < .05
                or xmax-xmin < .08):
            return None
        # A sphere centre lies one radius inside each silhouette tangent plane.
        x = ((xmax if left else xmin)-.5)*64/self.fx
        y = (ymin-.5)*64/self.fy
        gravity = np.asarray(gravity, dtype=float)
        rows = np.array([[1.,0.,x],[0.,1.,-y],self.rotation.T@gravity])
        if np.linalg.cond(rows) > 25.:
            return None
        tangent = np.array([
            self.radius*math.hypot(1.,x)*(-1. if left else 1.),
            -self.radius*math.hypot(1.,y),
            self.support_height-gravity@self.mount-self.radius,
        ])
        point = np.linalg.solve(rows,tangent)
        depth = -float(point[2])
        if not .20 <= depth <= 1.45:
            return None
        angles = np.arctan2(point[:2],depth)
        radii = np.arcsin(self.radius/np.hypot(point[:2],depth))
        lower,upper = np.tan(angles-radii),np.tan(angles+radii)
        predicted = np.clip([.5+self.fx*lower[0]/64,.5-self.fy*upper[1]/64,
                             .5+self.fx*upper[0]/64,.5-self.fy*lower[1]/64],0.,1.)
        box = (xmin,ymin,xmax,ymax)
        if box_iou(predicted,box) < .78 or predicted[3] < .985 or (left and predicted[0] > .02) or (right and predicted[2] < .98):
            return None
        return confidence,box,depth,point

    def locate(self, prediction, gravity, pose, stamp):
        projection = self._project(prediction)
        if projection is None:
            projection = self._project_bottom_corner(prediction,gravity)
        if projection is None:
            return None
        confidence, box, depth, point_camera = projection
        pitch = math.asin(float(np.clip(gravity[0], -1., 1.)))
        roll = math.atan2(-float(gravity[1]), -float(gravity[2]))
        point_body = self.mount + self.rotation @ point_camera
        point = np.asarray(pose[:2]) + (rotation_matrix(pose[2], pitch, roll) @ point_body)[:2]
        return FootballObservation(float(stamp), confidence, box, depth,
                                   float(np.linalg.norm(point_camera)), tuple(map(float, point)))


class DetectorWorker:
    def __init__(self, path):
        import onnxruntime as ort

        self.path = Path(path).resolve()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=["CPUExecutionProvider"])
        if tuple(item.name for item in self.session.get_inputs()) != ("obs",):
            raise ValueError("Detector must have one obs input")
        if tuple(item.name for item in self.session.get_outputs()) != ("actions",):
            raise ValueError("Detector must have one actions output")

    def predict(self, rgb):
        x = np.asarray(rgb, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != (3, 64, 64):
            raise ValueError("Detector RGB must have shape [B,3,64,64]")
        value = self.session.run(["actions"], {"obs": x})[0]
        if (value.shape != (len(x), 5) or not np.isfinite(value).all()
                or np.any((value < 0) | (value > 1)) or np.any(value[:, 1:3] > value[:, 3:5])):
            raise ValueError("Detector output violates the v9 box contract")
        return value


@dataclass
class DetectionScore:
    confidence: float = .5
    iou: float = .5
    frames_to_confirm: int = 3
    positive_frames: int = 0
    true_positive_frames: int = 0
    false_positive_frames: int = 0
    false_negative_frames: int = 0
    true_negative_frames: int = 0
    true_events: int = 0
    false_events: int = 0
    hit_streak: int = 0
    false_streak: int = 0
    false_box: np.ndarray | None = None

    def update(self, prediction, target_box):
        present = target_box is not None
        visible = prediction[0] >= self.confidence
        iou = box_iou(prediction[1:], target_box)
        matched = visible and present and iou >= self.iou
        self.positive_frames += present
        self.true_positive_frames += matched
        self.false_positive_frames += visible and not matched
        self.false_negative_frames += present and not matched
        self.true_negative_frames += not visible and not present
        self.hit_streak = self.hit_streak + 1 if matched else 0
        event = self.hit_streak >= self.frames_to_confirm and not self.true_events
        self.true_events += event
        if visible and not matched:
            same_track = box_iou(prediction[1:], self.false_box) >= self.iou
            self.false_streak = self.false_streak + 1 if same_track else 1
            self.false_box = prediction[1:].copy()
        else:
            self.false_streak = 0
            self.false_box = None
        error_event = self.false_streak == self.frames_to_confirm
        self.false_events += error_event
        return bool(matched), float(iou), bool(event), bool(error_event)

    def summary(self):
        tp, fp, fn = (int(v) for v in (self.true_positive_frames, self.false_positive_frames, self.false_negative_frames))
        positive_episodes = int(self.positive_frames > 0)
        return {"positive_frames": int(self.positive_frames), "true_positive_frames": tp,
                "false_positive_frames": fp, "false_negative_frames": fn,
                "true_negative_frames": int(self.true_negative_frames),
                "frame_precision": tp / max(tp + fp, 1), "frame_recall": tp / max(tp + fn, 1),
                "true_events": int(self.true_events), "false_events": int(self.false_events),
                "target_visible_in_episode": bool(positive_episodes),
                "event_precision": int(self.true_events) / max(self.true_events + self.false_events, 1),
                "event_recall": int(self.true_events) / max(positive_episodes, 1)}


def sample_football_placement(task, rng, base_xy, yaw):
    """Sample the manifest's range and lateral intervals for a local episode."""
    target = task.manifest["target"]
    if rng.random() < float(target.get("absent_probability", 0)):
        return np.array([-40., -40., target["radius_m"]])
    forward = rng.uniform(*target["distance_m"])
    lateral = rng.uniform(*target["lateral_m"])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.r_[np.asarray(base_xy) + [c * forward - s * lateral, s * forward + c * lateral], target["radius_m"]]
