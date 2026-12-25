# SPDX-License-Identifier: Apache-2.0
"""Online 2D exploration using only public scans and gyro measurements.

Design references: occupancy log odds, correlative scan matching, A*, and
dynamic-window velocity sampling (also illustrated by PythonRobotics).
The implementation here is original; no third-party source was copied.

Limitations: command integration is an odometry prior, not a measurement of
motion. Scan matching in symmetric/open scenes cannot guarantee position
observability. A height-aggregated scan cannot certify rough-terrain support,
slope, or tunnel clearance. This module is a local baseline/teacher, not the
official four-input/32-state ONNX submission.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
from numbers import Integral, Real

import numpy as np

from .grid import OccupancyGrid
from .scan_contract import obstacle_mask, sanitize_scan


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class GoalSpec:
    x: float
    y: float
    frame: str = "start"

    def __post_init__(self):
        if self.frame != "start" or not np.isfinite([self.x, self.y]).all():
            raise ValueError("goal must be finite and expressed in the reset start frame")


@dataclass
class NavConfig:
    resolution: float = .1
    max_range: float = 12.
    max_scan_age: float = .3
    goal_tolerance: float = .3
    hold_s: float = 10.
    max_vx: float = .3
    min_vx: float = -.1
    max_wz: float = .5
    safety_margin: float = .1
    body_length: float = .6
    body_width: float = .32
    control_dt: float = .1
    min_confidence: float = .35
    min_valid_beams: int = 18
    replan_s: float = .8
    frontier_goal_weight: float = 1.
    lidar_offset_xy: tuple[float, float] = (0., 0.)
    scan_match_yaw_window: float = .01
    dwa_horizon: float = 1.
    stuck_s: float = 4.
    stuck_distance: float = .12
    recovery_s: float = 3.
    initial_map_size: int = 201
    max_map_size: int = 1601

    def __post_init__(self):
        positive = ("resolution", "max_range", "max_scan_age", "goal_tolerance",
                    "max_vx", "max_wz", "body_length", "body_width", "control_dt",
                    "replan_s", "dwa_horizon", "stuck_s", "stuck_distance", "recovery_s")
        nonnegative = ("hold_s", "safety_margin", "scan_match_yaw_window")
        other_reals = ("min_vx", "min_confidence", "frontier_goal_weight")
        for name in positive + nonnegative + other_reals:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real scalar")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in nonnegative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.max_range <= .05:
            raise ValueError("max_range must exceed the .05 m minimum valid range")
        if self.min_vx > 0:
            raise ValueError("min_vx must be nonpositive")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must lie in [0, 1]")
        # The A* Euclidean heuristic is a lower bound on the frontier objective
        # only when its terminal goal-distance weight is at least one.
        if self.frontier_goal_weight < 1:
            raise ValueError("frontier_goal_weight must be at least one")
        if self.scan_match_yaw_window > math.pi:
            raise ValueError("scan_match_yaw_window must not exceed pi radians")
        for name in ("min_valid_beams", "initial_map_size", "max_map_size"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
        if not 1 <= self.min_valid_beams <= 72:
            raise ValueError("min_valid_beams must lie in [1, 72]")
        if self.initial_map_size < 3 or self.max_map_size < self.initial_map_size:
            raise ValueError("map sizes must satisfy 3 <= initial_map_size <= max_map_size")
        offset = np.asarray(self.lidar_offset_xy, dtype=object)
        if offset.shape != (2,) or any(isinstance(value, (bool, np.bool_)) or
                not isinstance(value, Real) or not math.isfinite(value) for value in offset):
            raise ValueError("lidar_offset_xy must contain two finite known mount coordinates")


@dataclass
class SensorFrame:
    stamp_s: float
    lidar_m: np.ndarray
    valid: np.ndarray
    gyro_z: float
    rgb: object = None
    sensor_meta: object = None
    obstacle_hit: object = None  # Explicit local extension; not part of official 189-D obs.
    body_velocity_mps: tuple[float, float] | None = None  # Optional onboard odometry.


@dataclass
class NavDecision:
    command: np.ndarray
    status: str
    pose: np.ndarray
    confidence: float
    path: np.ndarray
    reason: str


class Navigator:
    angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)

    def __init__(self, config: NavConfig | None = None):
        if config is not None and not isinstance(config, NavConfig):
            raise TypeError("config must be NavConfig")
        self.config = config if config is not None else NavConfig()
        self.goal = None
        self.reset(None)

    def _make_footprint(self):
        c = self.config
        # Dense interior and edge samples check the rectangle, not just centre.
        footprints = []
        for margin in (c.safety_margin, 0.):
            hx, hy = c.body_length / 2 + margin, c.body_width / 2 + margin
            xs = np.linspace(-hx, hx, max(3, int(np.ceil(2 * hx / (c.resolution * .7))) + 1))
            ys = np.linspace(-hy, hy, max(3, int(np.ceil(2 * hy / (c.resolution * .7))) + 1))
            xx, yy = np.meshgrid(xs, ys)
            footprints.append(np.column_stack((xx.ravel(), yy.ravel())))
        self._footprint, self._body_footprint = footprints

    def reset(self, goal: GoalSpec | None):
        if goal is not None and not isinstance(goal, GoalSpec):
            raise TypeError("reset expects GoalSpec")
        c = self.config
        # Revalidate changes made between episodes before allocating or changing
        # state, and rebuild both footprints from this episode's configuration.
        c.__post_init__()
        self._make_footprint()
        self.goal = goal
        self.grid = OccupancyGrid(c.resolution, c.initial_map_size, c.max_map_size)
        self.pose = np.zeros(3, dtype=float)
        self.confidence = 0.
        self.path = np.empty((0, 2), dtype=float)
        self._command = np.zeros(3)
        self._last_stamp = None
        self._last_plan = -math.inf
        self._path_kind = "exploring"
        self._hold_start = None
        self._exploring = False
        self.goal_path_m = None
        self._history = deque()
        self._trail = [self.pose[:2].copy()]
        self._frontier_visits = []
        self._blocked_viewpoints = deque(maxlen=24)
        self._blocked_passages = deque(maxlen=16)
        self._recovery_until = -math.inf
        self._recovery_target = None
        self._blocked_since = None

    def set_goal(self, goal: GoalSpec):
        """Update an observed destination while retaining the online map."""
        if not isinstance(goal, GoalSpec):
            raise TypeError("set_goal expects GoalSpec")
        if goal != self.goal:
            self.goal = goal
            self._last_plan = -math.inf
            self._hold_start = None
            self.goal_path_m = None

    def set_exploring(self, enabled: bool):
        if enabled != self._exploring:
            self._exploring = enabled
            self._last_plan = -math.inf
            self._hold_start = None

    def _decision(self, command, status, reason):
        command = np.asarray(command, dtype=float)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise RuntimeError("nonfinite navigation output")
        self._command = command.copy()
        return NavDecision(command.copy(), status, self.pose.copy(), float(self.confidence),
                           self.path.copy(), reason)

    def _stop(self, reason, status="stopped"):
        self._hold_start = None
        return self._decision(np.zeros(3), status, reason)

    def _match(self, ranges, valid, predicted):
        c = self.config
        hits = valid & np.isfinite(ranges) & (ranges >= .05) & (ranges < c.max_range - 1e-3)
        count = int(hits.sum())
        if count < 6 or not self.grid.occupied().any():
            # The gyro/command prior is explicitly lower-confidence in open space.
            return predicted, .55 if valid.sum() >= c.min_valid_beams else .0
        local = (ranges[hits, None] * np.column_stack((np.cos(self.angles[hits]), np.sin(self.angles[hits])))
                 + np.asarray(c.lidar_offset_xy))
        likelihood = self.grid.match_likelihood()
        offsets = np.unique(np.r_[np.arange(-.1, .10001, c.resolution / 2), 0.])
        best = (-math.inf, predicted, .0)
        for dyaw in (-c.scan_match_yaw_window, 0., c.scan_match_yaw_window):
            yaw = predicted[2] + dyaw
            co, si = np.cos(yaw), np.sin(yaw)
            rotated = local @ np.array([[co, si], [-si, co]])
            for dx in offsets:
                for dy in offsets:
                    p = predicted + np.array([dx, dy, dyaw])
                    cells = self.grid.world_to_cell(rotated + p[:2])
                    inside = self.grid.in_bounds(cells)
                    values = np.full(count, .15)
                    if np.any(inside):
                        k = cells[inside]
                        values[inside] = likelihood[k[:, 1], k[:, 0]]
                        observed = self.grid.observed[k[:, 1], k[:, 0]]
                        values[np.flatnonzero(inside)[~observed]] = .15
                    quality = float(values.mean())
                    score = quality - .14 * (dx * dx + dy * dy) / .01 - .04 * abs(dyaw) / max(c.scan_match_yaw_window, 1e-6)
                    if score > best[0]:
                        best = (score, p, quality)
        quality = best[2]
        # Evidence quantity and endpoint agreement both influence this heuristic.
        coverage = min(1., valid.sum() / 48.)
        conf = coverage * (.15 + .85 * quality)
        return best[1], float(np.clip(conf, 0, 1))

    def _footprint_violations(self, pose, footprint):
        co, si = np.cos(pose[2]), np.sin(pose[2])
        points = footprint @ np.array([[co, si], [-si, co]]) + pose[:2]
        return int((~self.grid.cells_free(points)).sum())

    def _safe_pose(self, pose):
        return self._footprint_violations(pose, self._footprint) == 0

    def _search(self, mask, target=None, frontiers=None, now=0.):
        """A* on known free space; no diagonal cuts across blocked corners."""
        start = self.grid.world_to_cell(self.pose[:2])
        if not self.grid.in_bounds(start):
            return np.empty((0, 2))
        sx, sy = map(int, start)
        if not mask[sy, sx]:
            return np.empty((0, 2))
        h, w = mask.shape
        target_cell = None if target is None else self.grid.world_to_cell(target)
        goal_xy = None if self.goal is None else np.array([self.goal.x, self.goal.y])
        if target_cell is not None:
            if not self.grid.in_bounds(target_cell) or not mask[target_cell[1], target_cell[0]]:
                return np.empty((0, 2))
            if np.array_equal(target_cell, start):
                return np.array([self.pose[:2], target], dtype=float)
        distances = {(sx, sy): 0.}
        parents = {}
        queue = [(0., 0., sx, sy)]
        best_cell, best_objective = None, math.inf
        moves = ((1, 0, 1.), (-1, 0, 1.), (0, 1, 1.), (0, -1, 1.),
                 (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                 (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)))
        while queue:
            bound, cost, x, y = heapq.heappop(queue)
            if cost > distances.get((x, y), math.inf) + 1e-9:
                continue
            if bound >= best_objective:
                break
            if target_cell is not None and x == target_cell[0] and y == target_cell[1]:
                best_cell = (x, y)
                break
            if frontiers is not None and frontiers[y, x]:
                world = self.grid.cell_to_world([x, y])
                # Recently attempted frontiers receive a finite revisit cost.
                penalty = sum(2. * max(0., 1. - (now - t) / 30.)
                              for p, t in self._frontier_visits if np.linalg.norm(world - p) < .8)
                if goal_xy is None:
                    # Prefer views that continue the current camera direction,
                    # while allowing reachable side passages to win on cost.
                    dx, dy = world - self.pose[:2]
                    bearing = math.atan2(dy, dx)
                    goal_distance = .65 * (1 - math.cos(bearing - self.pose[2]))
                else:
                    goal_distance = np.linalg.norm(world - goal_xy)
                objective = cost + self.config.frontier_goal_weight * goal_distance + penalty
                if objective < best_objective:
                    best_cell, best_objective = (x, y), objective
            for dx, dy, length in moves:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h or not mask[ny, nx]:
                    continue
                if dx and dy and (not mask[y, nx] or not mask[ny, x]):
                    continue
                new_cost = cost + length * self.config.resolution
                if new_cost >= distances.get((nx, ny), math.inf) - 1e-9:
                    continue
                distances[(nx, ny)] = new_cost
                parents[(nx, ny)] = (x, y)
                if target_cell is not None:
                    heuristic = np.hypot(nx - target_cell[0], ny - target_cell[1]) * self.config.resolution
                else:
                    # Euclidean goal distance is a lower bound on the final
                    # path-length + weighted goal-distance frontier objective.
                    world = self.grid.cell_to_world([nx, ny])
                    heuristic = 0. if goal_xy is None else np.linalg.norm(world - goal_xy)
                heapq.heappush(queue, (new_cost + heuristic, new_cost, nx, ny))
        if best_cell is None:
            return np.empty((0, 2))
        cells = [best_cell]
        while cells[-1] != (sx, sy):
            cells.append(parents[cells[-1]])
        path = self.grid.cell_to_world(np.array(cells[::-1]))
        path[0] = self.pose[:2]
        if target is not None:
            path[-1] = target
        return path

    def _plan(self, now):
        c = self.config
        mask = self.grid.planning_mask(c.body_width / 2 + c.safety_margin)
        # Prefer enough centre clearance to turn the full rectangle. A width-
        # based fallback still permits straight travel through narrow passages.
        turning_radius = np.hypot(c.body_length / 2 + c.safety_margin,
                                  c.body_width / 2 + c.safety_margin)
        turning_mask = self.grid.planning_mask(turning_radius)
        self._last_plan = now
        if self._exploring:
            radius = max(1, round(.28 / c.resolution))
            start = self.grid.world_to_cell(self.pose[:2])
            for position, until in self._blocked_passages:
                if now >= until:
                    continue
                x, y = self.grid.world_to_cell(position)
                if np.max(np.abs(start - [x, y])) <= radius + 1:
                    continue
                square = (slice(max(0, y - radius), y + radius + 1),
                          slice(max(0, x - radius), x + radius + 1))
                mask[square] = False
                turning_mask[square] = False
        if self._recovery_target is not None and now < self._recovery_until:
            path = self._search(mask, target=self._recovery_target, now=now)
            if len(path):
                self.path, self._path_kind = path, "recovering"
                return
        goal_path = np.empty((0, 2))
        if self.goal is not None:
            goal = np.array([self.goal.x, self.goal.y])
            goal_path = self._search(turning_mask, target=goal, now=now)
            if not len(goal_path):
                goal_path = self._search(mask, target=goal, now=now)
        self.goal_path_m = (float(np.linalg.norm(np.diff(goal_path, axis=0), axis=1).sum())
                            if len(goal_path) else None)
        if len(goal_path) and not self._exploring:
            self.path, self._path_kind = goal_path, "navigating"
            return
        unknown = ~self.grid.observed
        neighbor_unknown = np.zeros(mask.shape, dtype=np.uint8)
        p = np.pad(unknown, 1, constant_values=True)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    neighbor_unknown += p[1 + dy:1 + dy + mask.shape[0], 1 + dx:1 + dx + mask.shape[1]]
        frontiers = mask & (neighbor_unknown >= 2)
        ys, xs = np.nonzero(frontiers)
        if len(xs):
            points = self.grid.cell_to_world(np.column_stack((xs, ys)))
            frontiers[ys[np.linalg.norm(points - self.pose[:2], axis=1) < .6],
                      xs[np.linalg.norm(points - self.pose[:2], axis=1) < .6]] = False
        if self._exploring:
            excluded = np.zeros(mask.shape, dtype=bool)
            radius = max(1, round(.9 / c.resolution))
            for position, until in self._blocked_viewpoints:
                if now < until:
                    x, y = self.grid.world_to_cell(position)
                    excluded[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = True
            frontiers &= ~excluded
        path = self._search(turning_mask, frontiers=frontiers & turning_mask, now=now)
        if not len(path):
            path = self._search(mask, frontiers=frontiers, now=now)
        if not len(path) and self._exploring:
            # The 360° scan may observe a whole room before the forward camera.
            # Sample additional reachable viewpoints away from the travelled trail.
            viewpoints = turning_mask & ~excluded
            spacing = max(1, round(.65 / c.resolution))
            radius = max(1, round(1.0 / c.resolution))
            for xy in self._trail:
                x, y = self.grid.world_to_cell(xy)
                viewpoints[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = False
            candidates = np.zeros_like(viewpoints)
            candidates[::spacing, ::spacing] = viewpoints[::spacing, ::spacing]
            path = self._search(turning_mask, frontiers=candidates, now=now)
        if not len(path) and len(goal_path):
            self.path, self._path_kind = goal_path, "navigating"
            return
        self.path, self._path_kind = path, "exploring"

    def _local_target(self):
        if not len(self.path):
            return None
        nearest = int(np.argmin(np.linalg.norm(self.path - self.pose[:2], axis=1)))
        remaining = self.path[nearest:]
        if len(remaining) < 2:
            return remaining[-1]
        lengths = np.cumsum(np.linalg.norm(np.diff(remaining, axis=0), axis=1))
        index = min(len(remaining) - 1, int(np.searchsorted(lengths, .65)) + 1)
        return remaining[index]

    def _dwa(self, target, reverse=False):
        c = self.config
        if target is None:
            return np.zeros(3), False
        bearing = _wrap(np.arctan2(target[1] - self.pose[1], target[0] - self.pose[0]) - self.pose[2])
        turns = np.unique(np.r_[np.linspace(-c.max_wz, c.max_wz, 9), np.clip(bearing * 1.5, -c.max_wz, c.max_wz)])
        speeds = [0., c.max_vx * .5, c.max_vx]
        if reverse:
            speeds += [c.min_vx, c.min_vx * .5]
        best_score, best_command = -math.inf, None
        initial_distance = np.linalg.norm(target - self.pose[:2])
        initial_violations = self._footprint_violations(self.pose, self._footprint)
        margin_escape = (reverse and initial_violations > 0 and
                         self._footprint_violations(self.pose, self._body_footprint) == 0)
        for vx in speeds:
            for wz in turns:
                p = self.pose.copy()
                safe = True
                for _ in range(max(1, int(np.ceil(c.dwa_horizon / c.control_dt)))):
                    dt = c.control_dt
                    mid_yaw = p[2] + wz * dt / 2
                    p[:2] += vx * dt * np.array([np.cos(mid_yaw), np.sin(mid_yaw)])
                    p[2] = _wrap(p[2] + wz * dt)
                    violations = self._footprint_violations(p, self._footprint)
                    if violations:
                        if (not margin_escape or
                                self._footprint_violations(p, self._body_footprint) > 0 or
                                violations > initial_violations):
                            safe = False
                            break
                if not safe:
                    continue
                if margin_escape and violations >= initial_violations:
                    continue
                final_distance = np.linalg.norm(target - p[:2])
                final_bearing = _wrap(np.arctan2(target[1] - p[1], target[0] - p[0]) - p[2])
                if vx < 0:
                    final_bearing = _wrap(final_bearing + np.pi)
                score = 3. * (initial_distance - final_distance) - .22 * abs(final_bearing) + .05 * abs(vx) / c.max_vx - .015 * abs(wz)
                if score > best_score:
                    best_score = score
                    best_command = np.array([vx, 0., wz])
        return (np.zeros(3), False) if best_command is None else (best_command, True)

    def _begin_recovery(self, now):
        if self._exploring and self._path_kind == "exploring" and len(self.path):
            self._blocked_viewpoints.append((self.path[-1].copy(), now + 30.))
            passage = self._local_target()
            if passage is not None and np.linalg.norm(passage - self.pose[:2]) > .4:
                self._blocked_passages.append((passage.copy(), now + 18.))
        if len(self.path):
            self._frontier_visits.append((self.path[-1].copy(), now))
        self._frontier_visits = [(p, t) for p, t in self._frontier_visits if now - t < 30.]
        self._recovery_until = now + self.config.recovery_s
        self._recovery_target = None
        for p in reversed(self._trail[:-1]):
            if np.linalg.norm(p - self.pose[:2]) >= .65:
                self._recovery_target = p.copy()
                break
        self._last_plan = -math.inf
        self._blocked_since = None
        self._history.clear()

    def _is_stuck(self, stamp):
        c = self.config
        return (len(self._history) > 2 and stamp - self._history[0][0] >= c.stuck_s - c.control_dt and
                np.linalg.norm(self.pose[:2] - self._history[0][1][:2]) < c.stuck_distance and
                abs(_wrap(self.pose[2] - self._history[0][1][2])) < .15 and
                sum(v > .02 for _, _, v in self._history) > len(self._history) / 2)

    def step(self, frame: SensorFrame, now_s: float | None = None) -> NavDecision:
        if self.goal is None and not self._exploring:
            raise RuntimeError("call reset(GoalSpec(...)) before step")
        if not isinstance(frame, SensorFrame):
            raise TypeError("step expects SensorFrame")
        ranges, valid = sanitize_scan(frame.lidar_m, frame.valid, self.config.max_range)
        hits = obstacle_mask(frame.obstacle_hit, valid)
        now = float(frame.stamp_s if now_s is None else now_s)
        stamp = float(frame.stamp_s)
        c = self.config
        if not np.isfinite([now, stamp, frame.gyro_z]).all():
            self.confidence = 0.
            return self._stop("invalid_sensor_time_or_gyro")
        if now - stamp > c.max_scan_age or stamp > now + 1e-6:
            return self._stop("stale_scan" if now >= stamp else "future_scan")
        if self._last_stamp is not None and stamp <= self._last_stamp:
            return self._stop("nonmonotonic_scan")
        valid = valid & np.isfinite(ranges) & (ranges >= .05)
        if valid.sum() < c.min_valid_beams:
            self.confidence = 0.
            self._last_stamp = stamp
            return self._stop("insufficient_valid_scan")
        if self._last_stamp is None:
            self.confidence = min(1., float(valid.sum()) / 48.) * .8
        else:
            dt = stamp - self._last_stamp
            if dt > c.max_scan_age + 1e-8:
                self._last_stamp = stamp
                self.confidence = 0.
                return self._stop("scan_gap_requires_relocalization")
            predicted = self.pose.copy()
            mid_yaw = predicted[2] + float(frame.gyro_z) * dt / 2
            if frame.body_velocity_mps is None:
                predicted[:2] += self._command[0] * dt * np.array([np.cos(mid_yaw), np.sin(mid_yaw)])
            else:
                velocity = np.asarray(frame.body_velocity_mps, dtype=float)
                if velocity.shape != (2,) or not np.isfinite(velocity).all():
                    self._last_stamp = stamp
                    self.confidence = 0.
                    return self._stop("invalid_body_odometry")
                cos_yaw, sin_yaw = math.cos(mid_yaw), math.sin(mid_yaw)
                predicted[:2] += dt * (velocity @ np.array([[cos_yaw, sin_yaw], [-sin_yaw, cos_yaw]]))
            predicted[2] = _wrap(predicted[2] + float(frame.gyro_z) * dt)
            matched, confidence = self._match(ranges, hits, predicted)
            # A failed match must not contaminate the map with its candidate.
            if confidence < c.min_confidence:
                self._last_stamp = stamp
                self.confidence = confidence
                return self._stop("low_confidence_scan_match")
            self.pose, self.confidence = matched, confidence
        self._last_stamp = stamp
        self.grid.integrate(self.pose, ranges, valid, self.angles, c.max_range, c.lidar_offset_xy, frame.obstacle_hit)
        if np.linalg.norm(self.pose[:2] - self._trail[-1]) >= .3:
            self._trail.append(self.pose[:2].copy())
        if self.goal is not None and not self._exploring and (
                np.linalg.norm(self.pose[:2] - [self.goal.x, self.goal.y]) <= c.goal_tolerance):
            if self._hold_start is None:
                self._hold_start = stamp
            held = stamp - self._hold_start
            status = "reached" if held + 1e-8 >= c.hold_s else "holding"
            return self._decision(np.zeros(3), status, f"estimated_goal_hold={held:.2f}s")
        self._hold_start = None
        self._history.append((stamp, self.pose.copy(), float(np.linalg.norm(self._command))))
        while len(self._history) > 1 and self._history[1][0] < stamp - c.stuck_s:
            self._history.popleft()
        stuck = self._is_stuck(stamp)
        if stuck and stamp >= self._recovery_until:
            self._begin_recovery(stamp)
        if stamp >= self._recovery_until:
            self._recovery_target = None
        if stamp - self._last_plan >= c.replan_s or not len(self.path):
            self._plan(stamp)
        reverse = stamp < self._recovery_until
        target = self._local_target()
        if reverse and target is None:
            target = self._recovery_target
            if target is None:
                target = self.pose[:2] - np.array([np.cos(self.pose[2]), np.sin(self.pose[2])])
        command, safe = self._dwa(target, reverse)
        if not safe or np.linalg.norm(command) < .01:
            if self._blocked_since is None:
                self._blocked_since = stamp
            if stamp - self._blocked_since >= 1.5 and not reverse:
                self._begin_recovery(stamp)
            return self._stop("backtrack_no_safe_trajectory" if reverse else "no_safe_trajectory",
                              "recovering" if reverse else "stopped")
        self._blocked_since = None
        return self._decision(command, "recovering" if reverse else self._path_kind,
                              "backtrack_known_free" if reverse else "online_known_free_path")
