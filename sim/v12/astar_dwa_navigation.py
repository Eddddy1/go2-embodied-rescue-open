# SPDX-License-Identifier: Apache-2.0
"""A* + holonomic DWA system prototype, NOT a single-ONNX submission.

All coordinates belong to the caller's *estimated* map frame. Inputs are an
estimated pose/velocity, observed occupancy and optionally classified rays.
No simulator, evaluator, task manifest, seed, or ground-truth access exists.

Map FREE means caller-supported clear/traversable evidence, not merely a long
height-filtered LiDAR range. UNKNOWN and out-of-map space are not drivable.
A reduced LiDAR hit defaults to UNKNOWN: never silently label it a wall or
replace a short return by infinity. Terrain endpoints require an explicit
caller traversability decision before being cleared.

Default footprint comes from final public Go2 nominal key0 collision AABB:
length .710816, width .328, center offset (-.015408, 0). Rounded .72 x .34 below
is a static development envelope, NOT a certified stepping/swept envelope.
Caller must supply footprint, uncertainty padding and calibrated dynamics.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum, Enum
import heapq
import math
from typing import Iterable, Sequence

import numpy as np

METADATA = {
    "status": "SYSTEM_PROTOTYPE_NOT_SUBMISSION",
    "runtime_inputs": "estimated pose/velocity + observed occupancy/classified scan only",
    "external_map_memory": True,
    "single_onnx_compliance": False,
    "dynamics": "2D kinematic development model; requires measured-velocity calibration",
    "footprint_scope": "nominal static public collision envelope, dynamic feet not certified",
}


class Cell(IntEnum):
    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 1


class EndpointClass(str, Enum):
    UNKNOWN = "unknown"
    WALL = "wall"
    TERRAIN = "terrain"
    FREE = "free"  # explicit clear/support evidence, not an unclassified max range


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float

    def array(self):
        return np.array((self.x, self.y, self.yaw), dtype=float)


@dataclass(frozen=True)
class Velocity2D:
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0

    def array(self):
        return np.array((self.vx, self.vy, self.yaw_rate), dtype=float)


@dataclass(frozen=True)
class Footprint:
    length: float = 0.72
    width: float = 0.34
    padding: float = 0.025
    center_offset_xy: tuple[float, float] = (-0.015408, 0.0)

    def __post_init__(self):
        if min(self.length, self.width) <= 0 or self.padding < 0:
            raise ValueError("positive footprint dimensions and nonnegative padding required")

    @property
    def half_size(self):
        return np.array((self.length / 2 + self.padding, self.width / 2 + self.padding))


@dataclass(frozen=True)
class Ray:
    angle_rad: float
    range_m: float
    endpoint_class: EndpointClass | str = EndpointClass.UNKNOWN
    valid: bool = True
    clear_ray: bool = False


@dataclass
class RayUpdate:
    free_updates: int = 0
    occupied_updates: int = 0
    uncertain_endpoints: int = 0
    invalid_rays: int = 0
    retained_occupied: int = 0


class ObservedGrid:
    def __init__(self, width: int, height: int, resolution: float = .1,
                 origin_xy=(0., 0.)):
        if width < 1 or height < 1 or resolution <= 0:
            raise ValueError("invalid grid dimensions")
        self.resolution = float(resolution)
        self.origin = np.asarray(origin_xy, dtype=float)
        self.data = np.full((height, width), Cell.UNKNOWN, np.int8)
        self.version = 0

    @property
    def shape(self):
        return self.data.shape

    def world_to_cell(self, xy):
        q = np.floor((np.asarray(xy) - self.origin) / self.resolution).astype(int)
        return int(q[0]), int(q[1])

    def cell_center(self, cell):
        return self.origin + (np.asarray(cell, dtype=float) + .5) * self.resolution

    def contains(self, cell):
        x, y = cell
        return 0 <= x < self.shape[1] and 0 <= y < self.shape[0]

    def at(self, cell):
        return Cell(int(self.data[cell[1], cell[0]])) if self.contains(cell) else Cell.UNKNOWN

    def fill(self, state: Cell):
        """Caller-provided occupancy/support evidence; never called automatically."""
        self.data.fill(int(state))
        self.version += 1

    def set_cell(self, cell, state: Cell, *, clear_occupied=False):
        if not self.contains(cell):
            return False
        x, y = cell
        if self.data[y, x] == Cell.OCCUPIED and state != Cell.OCCUPIED and not clear_occupied:
            return False
        if self.data[y, x] == int(state):
            return False
        self.data[y, x] = int(state)
        self.version += 1
        return True

    def update_rays(self, pose: Pose2D, rays: Iterable[Ray], *,
                    origin_offset_xy=(0., 0.), terrain_is_traversable=False):
        """Classified XY projection, NOT a terrain classifier or 3D LiDAR mapper.

        Ray.range_m is caller-projected planar distance. Reduced multi-elevation
        min ranges do not themselves identify a planar endpoint or support.
        clear_ray defaults False: it needs positive caller clearance/support
        evidence, not just air along a laser ray. When enabled it clears the
        *interior* only. UNKNOWN/TERRAIN endpoints stay
        uncertain unless caller explicitly accepts TERRAIN as traversable.
        Confirmed occupied cells are never erased by a single free ray. A caller
        with repeated, trusted clearing evidence can use set_cell(...,
        clear_occupied=True). This module never invents that evidence.
        """
        _finite(pose.array())
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        R = np.array(((c, -s), (s, c)))
        start = np.array((pose.x, pose.y)) + R @ np.asarray(origin_offset_xy)
        result = RayUpdate()
        for ray in rays:
            if not ray.valid or not math.isfinite(ray.range_m) or ray.range_m <= 0 or not math.isfinite(ray.angle_rad):
                result.invalid_rays += 1
                continue
            kind = EndpointClass(ray.endpoint_class)
            end = start + ray.range_m * np.array((math.cos(pose.yaw + ray.angle_rad),
                                                  math.sin(pose.yaw + ray.angle_rad)))
            cells = _line_cells(self.world_to_cell(start), self.world_to_cell(end))
            if ray.clear_ray:
                for cell in cells[:-1]:
                    if self.at(cell) == Cell.OCCUPIED:
                        result.retained_occupied += 1
                    result.free_updates += self.set_cell(cell, Cell.FREE)
            endpoint = cells[-1]
            if kind == EndpointClass.WALL:
                result.occupied_updates += self.set_cell(endpoint, Cell.OCCUPIED)
            elif kind == EndpointClass.FREE or (kind == EndpointClass.TERRAIN and terrain_is_traversable):
                result.free_updates += self.set_cell(endpoint, Cell.FREE)
            else:
                result.uncertain_endpoints += 1
        return result


def _finite(a):
    if not np.isfinite(a).all():
        raise ValueError("nonfinite estimated input")


def _line_cells(a, b):
    x, y = a
    ex, ey = b
    dx, dy = abs(ex-x), -abs(ey-y)
    sx, sy = (1 if x < ex else -1), (1 if y < ey else -1)
    error = dx + dy
    cells = []
    while True:
        cells.append((x, y))
        if (x, y) == (ex, ey):
            return cells
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


def footprint_status(grid: ObservedGrid, pose: Pose2D, footprint: Footprint):
    """Conservative rectangle-vs-cell SAT including cell area and current pose.

    Returns FREE only if every intersecting cell is known FREE. No inside0
    obstacle is discarded; unknown and occupied reasons remain distinct.
    """
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    R = np.array(((c, -s), (s, c)))
    center = np.array((pose.x, pose.y)) + R @ np.asarray(footprint.center_offset_xy)
    hx, hy = footprint.half_size
    extent = np.abs(R) @ np.array((hx, hy))
    low = grid.world_to_cell(center-extent)
    high = grid.world_to_cell(center+extent)
    xs, ys = np.meshgrid(np.arange(low[0], high[0]+1), np.arange(low[1], high[1]+1))
    flatx, flaty = xs.ravel(), ys.ravel()
    dx = grid.origin[0] + (flatx+.5)*grid.resolution-center[0]
    dy = grid.origin[1] + (flaty+.5)*grid.resolution-center[1]
    h = grid.resolution/2
    ac, ass = abs(c), abs(s)
    hit = ((abs(dx) <= ac*hx+ass*hy+h+1e-10) &
           (abs(dy) <= ass*hx+ac*hy+h+1e-10) &
           (abs(dx*c+dy*s) <= hx+h*(ac+ass)+1e-10) &
           (abs(-dx*s+dy*c) <= hy+h*(ac+ass)+1e-10))
    x, y = flatx[hit], flaty[hit]
    inside = (x >= 0) & (x < grid.shape[1]) & (y >= 0) & (y < grid.shape[0])
    state = np.full(len(x), Cell.UNKNOWN, np.int8)
    state[inside] = grid.data[y[inside], x[inside]]
    if np.any(state == Cell.OCCUPIED):
        return Cell.OCCUPIED
    if np.any(state != Cell.FREE):
        return Cell.UNKNOWN
    return Cell.FREE


@dataclass
class AStarResult:
    path: np.ndarray
    status: str
    expanded: int = 0


def astar(grid: ObservedGrid, start_xy, goal_xy, *, clearance_m=0., max_expansions=100000):
    """8-neighbor A*, known FREE only, no diagonal corner cutting.

    clearance is a center-path circular margin; full oriented-rectangle motion
    feasibility is checked by DWA, not asserted by this 2D global search.
    """
    start, goal = grid.world_to_cell(start_xy), grid.world_to_cell(goal_xy)
    cache = {}

    def free(cell):
        if cell in cache:
            return cache[cell]
        if grid.at(cell) != Cell.FREE:
            cache[cell] = False
            return False
        r = math.ceil(clearance_m/grid.resolution)
        good = True
        for dy in range(-r, r+1):
            for dx in range(-r, r+1):
                # Inflates blocked cell *area*, not just its center.
                distance = math.hypot(max(abs(dx)-.5, 0), max(abs(dy)-.5, 0))*grid.resolution
                if distance <= clearance_m and grid.at((cell[0]+dx, cell[1]+dy)) != Cell.FREE:
                    good = False
                    break
            if not good:
                break
        cache[cell] = good
        return good

    empty = np.empty((0, 2), dtype=float)
    if not free(start):
        return AStarResult(empty, "START_NOT_KNOWN_FREE")
    if not free(goal):
        return AStarResult(empty, "GOAL_NOT_KNOWN_FREE")
    queue = [(0., 0, start)]
    cost, parent = {start: 0.}, {}
    closed = set()
    serial = 0
    while queue and len(closed) < max_expansions:
        _, _, current = heapq.heappop(queue)
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            cells = [goal]
            while cells[-1] != start:
                cells.append(parent[cells[-1]])
            path = np.array([grid.cell_center(x) for x in cells[::-1]])
            # Keep exact caller endpoints without inventing a cross-cell shortcut.
            path = np.vstack((np.asarray(start_xy), path, np.asarray(goal_xy)))
            return AStarResult(path, "FOUND", len(closed))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nxt = (current[0]+dx, current[1]+dy)
            if not free(nxt):
                continue
            if dx and dy and not (free((current[0]+dx, current[1])) and free((current[0], current[1]+dy))):
                continue
            newcost = cost[current] + math.hypot(dx, dy)*grid.resolution
            if newcost >= cost.get(nxt, math.inf):
                continue
            cost[nxt], parent[nxt] = newcost, current
            serial += 1
            heuristic = math.hypot(nxt[0]-goal[0], nxt[1]-goal[1])*grid.resolution
            heapq.heappush(queue, (newcost+heuristic, serial, nxt))
    return AStarResult(empty, "NO_KNOWN_FREE_PATH" if queue == [] else "EXPANSION_LIMIT", len(closed))


@dataclass(frozen=True)
class DWAConfig:
    vx_limits: tuple = (-.15, .35)
    vy_limits: tuple = (-.15, .15)
    yaw_limits: tuple = (-.6, .6)
    acceleration: tuple = (.5, .5, 1.)
    braking_deceleration: tuple = (.6, .6, 1.2)
    samples: tuple = (5, 3, 7)
    control_dt: float = .1
    horizon: float = 1.7
    simulation_dt: float = .1
    goal_tolerance: float = .18
    no_progress_timeout: float = 2.5
    progress_distance: float = .04
    replan_interval: float = .4

    def __post_init__(self):
        values = (*self.acceleration, *self.braking_deceleration, self.control_dt,
                  self.horizon, self.simulation_dt, self.goal_tolerance,
                  self.no_progress_timeout, self.progress_distance, self.replan_interval)
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("positive finite dynamics/timing parameters required")
        if len(self.samples) != 3 or min(self.samples) < 2:
            raise ValueError("three velocity sample counts >=2 required")
        for bounds in (self.vx_limits, self.vy_limits, self.yaw_limits):
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError("invalid velocity limits")


@dataclass
class DWAResult:
    command: Velocity2D
    status: str
    trajectory: np.ndarray
    score: float = -math.inf
    diagnostics: dict = field(default_factory=dict)


def _project(point, path):
    if len(path) < 2:
        return 0., float(np.linalg.norm(np.asarray(point)-path[0]))
    starts, vectors = path[:-1], np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    t = np.clip(np.sum((np.asarray(point)-starts)*vectors, axis=1)/np.maximum(lengths**2, 1e-15), 0, 1)
    ds = np.linalg.norm(starts+t[:, None]*vectors-np.asarray(point), axis=1)
    i = int(np.argmin(ds))
    return float(lengths[:i].sum()+t[i]*lengths[i]), float(ds[i])


def _advance(pose, velocity, dt):
    vx, vy, w = velocity
    if abs(w) < 1e-10:
        local = np.array((vx*dt, vy*dt))
    else:
        a = w*dt
        local = np.array(((vx*math.sin(a)+vy*(math.cos(a)-1))/w,
                          (vx*(1-math.cos(a))+vy*math.sin(a))/w))
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return Pose2D(pose.x+c*local[0]-s*local[1], pose.y+s*local[0]+c*local[1], pose.yaw+w*dt)


def _rollout(grid, pose, measured, target, footprint, cfg):
    points = [pose.array()]
    v = measured.copy()
    t = 0.
    braking = False
    while True:
        if not braking and t >= cfg.horizon-1e-9:
            braking = True
        if braking and np.max(abs(v)) < 1e-7:
            return np.array(points), "SAFE"
        wanted = np.zeros(3) if braking else target
        a = np.asarray(cfg.braking_deceleration if braking else cfg.acceleration)
        bound_speed = max(np.linalg.norm(v[:2]), np.linalg.norm(wanted[:2])) + np.linalg.norm(footprint.half_size)*max(abs(v[2]), abs(wanted[2]))
        dt = min(cfg.simulation_dt, grid.resolution/(2*max(bound_speed, 1e-8)))
        if not braking:
            dt = min(dt, cfg.horizon-t)
        newv = v + np.clip(wanted-v, -a*dt, a*dt)
        pose = _advance(pose, (v+newv)/2, dt)
        state = footprint_status(grid, pose, footprint)
        points.append(pose.array())
        if state != Cell.FREE:
            return np.array(points), ("BRAKING_" if braking else "") + state.name
        v = newv
        t += dt
        if t > cfg.horizon+10:
            return np.array(points), "BRAKING_LIMIT"


def dwa(grid: ObservedGrid, pose: Pose2D, measured_velocity: Velocity2D,
        path: Sequence[Sequence[float]], footprint=Footprint(), config=DWAConfig(),
        *, failed_commands=(), rollout_fn=None):
    """Dynamic acceleration window, rectangular swept sampling + stop tail."""
    _finite(pose.array()); _finite(measured_velocity.array())
    rollout_fn = _rollout if rollout_fn is None else rollout_fn
    path = np.asarray(path, float)
    if path.ndim != 2 or path.shape[1:] != (2,) or not len(path):
        return DWAResult(Velocity2D(), "NO_PATH", np.empty((0, 3)))
    current = footprint_status(grid, pose, footprint)
    if current != Cell.FREE:
        return DWAResult(Velocity2D(), "CURRENT_FOOTPRINT_"+current.name, pose.array()[None],
                         diagnostics={"never_ignores_inside0": True})
    measured = measured_velocity.array()
    limits = np.array((config.vx_limits, config.vy_limits, config.yaw_limits), float)
    a = np.asarray(config.acceleration)*config.control_dt
    lower, upper = np.maximum(limits[:, 0], measured-a), np.minimum(limits[:, 1], measured+a)
    if np.any(lower > upper):
        return DWAResult(Velocity2D(), "VELOCITY_OUTSIDE_RECOVERABLE_WINDOW", pose.array()[None])
    axes = []
    for lo, hi, count in zip(lower, upper, config.samples):
        values = list(np.linspace(lo, hi, max(2, count)))
        if lo <= 0 <= hi:
            values.append(0.)
        axes.append(sorted(set(values)))
    initial_s, _ = _project((pose.x, pose.y), path)
    best = None
    rejected = {}
    evaluated = 0
    for vx in axes[0]:
        for vy in axes[1]:
            for w in axes[2]:
                target = np.array((vx, vy, w))
                trajectory, reason = rollout_fn(grid, pose, measured, target, footprint, config)
                evaluated += 1
                if reason != "SAFE":
                    rejected[reason] = rejected.get(reason, 0)+1
                    continue
                end = trajectory[-1]
                progress, distance = _project(end[:2], path)
                goal_delta = path[-1]-end[:2]
                heading = abs(math.atan2(math.sin(math.atan2(goal_delta[1], goal_delta[0])-end[2]),
                                         math.cos(math.atan2(goal_delta[1], goal_delta[0])-end[2])))
                penalty = sum(3. for cmd in failed_commands if np.linalg.norm(target[:2]-np.asarray(cmd)[:2]) < .035 and abs(w-np.asarray(cmd)[2]) < .12)
                score = 3*(progress-initial_s)-2*distance-.6*np.linalg.norm(goal_delta)-.12*heading-.04*abs(w)-.03*abs(vy)-penalty
                if best is None or score > best.score:
                    best = DWAResult(Velocity2D(*target), "TRACKING", trajectory, float(score))
    diagnostic = {"evaluated": evaluated, "rejected": rejected, "dynamic_window": [lower.tolist(), upper.tolist()],
                  "braking_tail_checked": True, "predicted_body_dynamics_not_a_contact_certificate": True}
    if best is None:
        # This is an emergency requested stop, not a claim that instantaneous
        # stopping is dynamically achievable from an already unsafe velocity.
        return DWAResult(Velocity2D(), "NO_ADMISSIBLE_BRAKING_TRAJECTORY", pose.array()[None], diagnostics=diagnostic)
    best.diagnostics.update(diagnostic)
    return best


@dataclass
class NavigationResult:
    command: Velocity2D
    status: str
    path: np.ndarray
    goal_index: int
    replan_requested: bool
    replan_reasons: tuple[str, ...] = ()
    diagnostics: dict = field(default_factory=dict)


class AStarDWAPlanner:
    """Sequential caller goals, no seed-dependent branch or evaluator cursor.

    Goal advancement and progress use *estimated* pose only. COMPLETE means
    the estimated waypoint list ended; it is not an official episode_end or H
    verification. Occupancy updates and localization are caller-owned.
    """
    metadata = METADATA

    def __init__(self, grid: ObservedGrid, waypoints_xy, footprint=Footprint(), config=DWAConfig(),
                 *, astar_clearance_m=None, local_planner=None):
        self.grid, self.footprint, self.config = grid, footprint, config
        self.local_planner = dwa if local_planner is None else local_planner
        self.goals = np.asarray(waypoints_xy, float).reshape(-1, 2)
        _finite(self.goals)
        self.goal_index = 0
        self.clearance = footprint.width/2+footprint.padding if astar_clearance_m is None else astar_clearance_m
        self.path = np.empty((0, 2))
        self.map_version = -1
        self.last_plan_time = -math.inf
        self.last_progress_time = None
        self.last_pose = None
        self.progress_accum = 0.
        self.last_command = np.zeros(3)
        self.failed = deque(maxlen=8)
        self._last_now = -math.inf

    def reset(self, *, clear_grid=True):
        """Reset episode memory; by default discard prior-episode map evidence."""
        self.goal_index = 0
        self.path = np.empty((0, 2))
        self.map_version = -1
        self.last_plan_time = -math.inf
        self.last_progress_time = None
        self.last_pose = None
        self.progress_accum = 0.
        self.last_command[:] = 0.
        self.failed.clear()
        self._last_now = -math.inf
        if clear_grid:
            self.grid.fill(Cell.UNKNOWN)

    def step(self, estimated_pose: Pose2D, measured_velocity: Velocity2D, now_s: float):
        _finite(estimated_pose.array()); _finite(measured_velocity.array())
        if not math.isfinite(now_s) or now_s < self._last_now:
            raise ValueError("finite monotonic timestamp required; reset between episodes")
        self._last_now = now_s
        xy = estimated_pose.array()[:2]
        if self.last_progress_time is None:
            self.last_progress_time = now_s
        while self.goal_index < len(self.goals) and np.linalg.norm(xy-self.goals[self.goal_index]) <= self.config.goal_tolerance:
            self.goal_index += 1
            self.path = np.empty((0, 2))
            self.last_progress_time = now_s
            self.progress_accum = 0.
        if self.goal_index == len(self.goals):
            return NavigationResult(Velocity2D(), "ESTIMATED_WAYPOINTS_COMPLETE", self.path, self.goal_index, False,
                                    diagnostics={"official_end_or_H_not_verified": True})
        reasons = []
        state = footprint_status(self.grid, estimated_pose, self.footprint)
        if state != Cell.FREE:
            return NavigationResult(Velocity2D(), "CURRENT_FOOTPRINT_"+state.name, self.path, self.goal_index, True,
                                    ("NEED_CLASSIFICATION_OR_LOCALIZATION_REVIEW",), {"never_ignores_inside0": True})
        if self.last_pose is not None and len(self.path):
            s0, _ = _project(self.last_pose.array()[:2], self.path)
            s1, _ = _project(xy, self.path)
            self.progress_accum += s1-s0
            if self.progress_accum >= self.config.progress_distance:
                self.last_progress_time = now_s
                self.progress_accum = 0.
        stagnant = now_s-self.last_progress_time >= self.config.no_progress_timeout
        if stagnant:
            reasons.append("NO_ESTIMATED_PATH_PROGRESS")
            if np.linalg.norm(self.last_command) > .01:
                self.failed.append((now_s, self.last_command.copy()))
        changed = self.grid.version != self.map_version
        if changed:
            reasons.append("OBSERVED_MAP_CHANGED")
        should_plan = not len(self.path) or ((changed or stagnant) and now_s-self.last_plan_time >= self.config.replan_interval)
        if should_plan:
            result = astar(self.grid, xy, self.goals[self.goal_index], clearance_m=self.clearance)
            self.last_plan_time, self.map_version = now_s, self.grid.version
            self.path = result.path
            if result.status != "FOUND":
                self.last_pose = estimated_pose
                self.last_command[:] = 0
                return NavigationResult(Velocity2D(), result.status, self.path, self.goal_index, True,
                                        tuple(reasons+[result.status]), {"astar_expanded": result.expanded,
                                        "unknown_is_not_free_or_proven_wall": True})
        recent = [cmd for t, cmd in self.failed if now_s-t <= self.config.no_progress_timeout]
        result = self.local_planner(self.grid, estimated_pose, measured_velocity, self.path, self.footprint, self.config,
                                    failed_commands=recent)
        self.last_pose = estimated_pose
        self.last_command = result.command.array()
        status = "REPLAN_NO_PROGRESS" if stagnant and result.status == "TRACKING" else result.status
        return NavigationResult(result.command, status, self.path, self.goal_index, should_plan,
                                tuple(reasons), result.diagnostics)
