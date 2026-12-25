# SPDX-License-Identifier: Apache-2.0
"""Separate terrain evidence and a conservative command gate.

This module does not infer terrain from the 72 aggregated LiDAR ranges. Those
ranges cannot certify support, slope or overhead clearance. A future perception
module must supply conservative evidence in the reset start frame, derived only
from legal observations. No simulator model, scene identifiers, true pose or
``sensor_meta`` geometry is accepted or inspected here. The evidence producer's
implementation still requires an independent information-flow audit: a source
name is an allowlist identifier, not proof that its implementation is legitimate.

``support_verified`` means the *whole cell* is supported and within the current
locomotion capability (including slope/roughness limits). ``clearance_lower_m``
is a conservative lower bound above that support over the whole cell, after
perception/localization uncertainty. Unknown/NaN values are never free terrain.
The local clearance setting is a design envelope, not an official robot spec.

There is currently no official perception producer for this contract. Default
operation therefore stops without evidence. ``assume_planar=True`` explicitly
opts into an unverified planar experiment; its outcomes are not evidence that
the terrain gate works on the competition course. Occupancy remains the wrapped
navigator's independent responsibility; terrain evidence never clears its map.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from .navigator import GoalSpec, NavDecision, Navigator, SensorFrame


@dataclass(frozen=True)
class TerrainEvidence:
    """A rectangular patch of whole-cell evidence, arrays indexed [y, x]."""

    stamp_s: float
    origin_xy: tuple[float, float]
    resolution_m: float
    support_verified: np.ndarray
    clearance_lower_m: np.ndarray
    confidence: np.ndarray
    source: str
    frame: str = "start"

    def __post_init__(self):
        if self.frame != "start" or not isinstance(self.source, str) or not self.source:
            raise ValueError("terrain evidence needs a named source and reset start frame")
        if (len(self.origin_xy) != 2 or
                not np.isfinite([self.stamp_s, *self.origin_xy, self.resolution_m]).all() or
                self.resolution_m <= 0):
            raise ValueError("invalid terrain timestamp or cell geometry")
        if np.asarray(self.support_verified).dtype != np.dtype(bool):
            raise ValueError("support_verified must be an explicit boolean mask; unknown is False")
        support = np.array(self.support_verified, dtype=bool, copy=True)
        clearance = np.array(self.clearance_lower_m, dtype=float, copy=True)
        confidence = np.array(self.confidence, dtype=float, copy=True)
        if support.ndim != 2 or not support.size or support.shape != clearance.shape or support.shape != confidence.shape:
            raise ValueError("terrain arrays must have identical nonempty [y, x] shapes")
        if np.any(np.isfinite(confidence) & ((confidence < 0) | (confidence > 1))):
            raise ValueError("finite confidence must be in [0, 1]")
        # NaN clearance/confidence explicitly encode unknown and fail closed.
        for name, value in (("support_verified", support), ("clearance_lower_m", clearance),
                            ("confidence", confidence)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "origin_xy", tuple(float(x) for x in self.origin_xy))


@dataclass(frozen=True)
class TerrainConfig:
    resolution_m: float = .1
    max_age_s: float = .3
    min_confidence: float = .8
    required_clearance_m: float = .5
    allowed_sources: tuple[str, ...] = ()
    max_cells: int = 200_000

    def __post_init__(self):
        if not isinstance(self.allowed_sources, (tuple, list)):
            raise ValueError("allowed_sources must be a tuple or list of source identifiers")
        if (isinstance(self.max_cells, (bool, np.bool_)) or
                not isinstance(self.max_cells, Integral) or self.max_cells < 1):
            raise ValueError("max_cells must be a positive integer, not bool or float")
        if (not np.isfinite([self.resolution_m, self.max_age_s, self.min_confidence,
                             self.required_clearance_m]).all() or
                min(self.resolution_m, self.max_age_s, self.required_clearance_m) <= 0 or
                not 0 <= self.min_confidence <= 1):
            raise ValueError("invalid terrain configuration")
        if any(not isinstance(x, str) or not x for x in self.allowed_sources):
            raise ValueError("allowed sources must be nonempty identifiers")
        object.__setattr__(self, "allowed_sources", tuple(self.allowed_sources))
        object.__setattr__(self, "max_cells", int(self.max_cells))


@dataclass(frozen=True)
class TerrainCheck:
    allowed: bool
    reason: str
    cell_count: int


class TerrainLayer:
    """Evidence in a start-frame grid, independent of occupancy log odds.

    Updates must align exactly with this grid. Older patches cannot resurrect
    expired evidence. Contradictory observations at the same timestamp are
    combined conservatively; a newer unknown/unsafe observation replaces safe
    evidence. Source trust, confidence and age are checked at command time.
    """

    def __init__(self, config: TerrainConfig | None = None):
        self.config = config or TerrainConfig()
        self.reset()

    def reset(self):
        self._cells = {}

    def update(self, evidence: TerrainEvidence):
        if not isinstance(evidence, TerrainEvidence):
            raise TypeError("update expects TerrainEvidence")
        c = self.config
        origin = np.asarray(evidence.origin_xy) / c.resolution_m
        if (not np.isclose(evidence.resolution_m, c.resolution_m, atol=1e-10, rtol=0) or
                not np.allclose(origin, np.rint(origin), atol=1e-8, rtol=0)):
            raise ValueError("terrain patch must align with the layer grid")
        yy, xx = np.indices(evidence.support_verified.shape)
        coords = np.column_stack((xx.ravel(), yy.ravel())) + np.rint(origin).astype(int)
        keys = [tuple(map(int, p)) for p in coords]
        if len(self._cells) + sum(key not in self._cells for key in keys) > c.max_cells:
            raise RuntimeError("terrain layer exceeds configured max_cells")
        for key, support, clearance, confidence in zip(keys, evidence.support_verified.ravel(),
                evidence.clearance_lower_m.ravel(), evidence.confidence.ravel()):
            value = (float(evidence.stamp_s), bool(support), float(clearance),
                     float(confidence), evidence.source)
            previous = self._cells.get(key)
            if previous is not None:
                if previous[0] > value[0]:
                    continue
                if previous[0] == value[0]:
                    value = (value[0], previous[1] and value[1],
                             float(np.minimum(previous[2], value[2])),
                             float(np.minimum(previous[3], value[3])),
                             value[4] if value[4] == previous[4] else "")
            self._cells[key] = value

    def check_cells(self, cells, now_s: float) -> TerrainCheck:
        cells = np.asarray(cells, dtype=int).reshape(-1, 2)
        count = len(cells)
        if not math.isfinite(now_s) or not count:
            return TerrainCheck(False, "terrain_invalid_time_or_sweep", count)
        c = self.config
        for cell in cells:
            value = self._cells.get(tuple(map(int, cell)))
            if value is None:
                return TerrainCheck(False, "terrain_unknown", count)
            stamp, supported, clearance, confidence, source = value
            if source not in c.allowed_sources:
                return TerrainCheck(False, "terrain_untrusted_source", count)
            if stamp > now_s + 1e-6:
                return TerrainCheck(False, "terrain_future_evidence", count)
            if now_s - stamp > c.max_age_s + 1e-9:
                return TerrainCheck(False, "terrain_stale_evidence", count)
            if not math.isfinite(confidence) or confidence < c.min_confidence:
                return TerrainCheck(False, "terrain_low_confidence", count)
            if not supported:
                return TerrainCheck(False, "terrain_support_unverified", count)
            if not math.isfinite(clearance) or clearance < c.required_clearance_m:
                return TerrainCheck(False, "terrain_clearance_unverified", count)
        return TerrainCheck(True, "terrain_verified", count)

    def swept_cells(self, pose, command, body_length, body_width, margin, horizon_s):
        """Rasterize a conservative constant-command swept rectangular footprint.

        Exact constant-twist poses are sampled; an extra margin bounds motion
        between samples. SAT intersection includes every grid cell touched by
        each enlarged rectangle, including cells merely touched at an edge.
        """
        pose, command = np.asarray(pose, float), np.asarray(command, float)
        if (pose.shape != (3,) or command.shape != (3,) or
                not np.isfinite([*pose, *command, body_length, body_width, margin, horizon_s]).all() or
                min(body_length, body_width, horizon_s) <= 0 or margin < 0):
            raise ValueError("invalid terrain sweep geometry or command")
        r = self.config.resolution_m
        hx, hy = body_length / 2 + margin, body_width / 2 + margin
        speed_bound = np.linalg.norm(command[:2]) + abs(command[2]) * math.hypot(hx, hy)
        intervals = max(1, int(math.ceil(speed_bound * horizon_s / (r * .25))))
        # A point on the swept rectangle is at most this far from its nearest
        # sample. Enlarging both local half-axes by it encloses that motion.
        pad = speed_bound * horizon_s / intervals / 2
        hx, hy = hx + pad, hy + pad
        result = set()
        initial_rotation = np.array([[math.cos(pose[2]), -math.sin(pose[2])],
                                     [math.sin(pose[2]), math.cos(pose[2])]])
        vx, vy, wz = command
        for t in np.linspace(0, horizon_s, intervals + 1):
            angle = wz * t
            if abs(wz) < 1e-12:
                translation = command[:2] * t
            else:
                translation = np.array([vx * math.sin(angle) + vy * (math.cos(angle) - 1),
                                        vx * (1 - math.cos(angle)) + vy * math.sin(angle)]) / wz
            xy = pose[:2] + initial_rotation @ translation
            yaw = pose[2] + angle
            co, si = math.cos(yaw), math.sin(yaw)
            extent = np.array([hx * abs(co) + hy * abs(si), hx * abs(si) + hy * abs(co)])
            # Include both sides of grid-aligned edges conservatively.
            lo = np.floor((xy - extent) / r - 1e-9).astype(int)
            hi = np.floor((xy + extent) / r + 1e-9).astype(int)
            xx, yy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
            cells = np.column_stack((xx.ravel(), yy.ravel()))
            d = (cells + .5) * r - xy
            half = r / 2
            hit = ((np.abs(d[:, 0]) <= extent[0] + half + 1e-10) &
                   (np.abs(d[:, 1]) <= extent[1] + half + 1e-10) &
                   (np.abs(co * d[:, 0] + si * d[:, 1]) <= hx + half * (abs(co) + abs(si)) + 1e-10) &
                   (np.abs(-si * d[:, 0] + co * d[:, 1]) <= hy + half * (abs(co) + abs(si)) + 1e-10))
            result.update(tuple(map(int, cell)) for cell in cells[hit])
        return np.asarray(sorted(result), dtype=int).reshape(-1, 2)


class GuardedNavigator:
    """Compose with any Navigator subclass, including the continuous matcher.

    The executor must execute the returned command. If another controller clips
    or overrides it, call ``set_executed_command`` with the execution time
    before the next sample. The
    wrapped command prior always receives the command that was actually allowed,
    so blocking a candidate never creates fictitious translation on the next
    update. Gyro/scan matching remain measurements and may still move the pose.
    """

    def __init__(self, navigator: Navigator | None = None, terrain: TerrainLayer | None = None,
                 *, assume_planar: bool = False):
        self.navigator = navigator if navigator is not None else Navigator()
        if not isinstance(self.navigator, Navigator):
            raise TypeError("GuardedNavigator expects a Navigator instance or subclass")
        self.terrain = terrain if terrain is not None else TerrainLayer()
        if not isinstance(assume_planar, bool):
            raise TypeError("assume_planar requires an explicit boolean")
        self.assume_planar = assume_planar
        self.last_check = None
        self._executed_command = np.zeros(3)

    @property
    def config(self):
        return self.navigator.config

    @property
    def grid(self):
        return self.navigator.grid

    @property
    def pose(self):
        return self.navigator.pose.copy()

    def reset(self, goal: GoalSpec | None):
        self.navigator.reset(goal)
        self.terrain.reset()
        self.last_check = None
        self.set_executed_command(np.zeros(3))

    def set_executed_command(self, command, *, now_s=None):
        command = np.asarray(command, dtype=float)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("executed command must be finite [vx, vy, wz]")
        # Charge the preceding interval before changing the command. A
        # motion-aware navigator handles missing/backward clock conservatively.
        account = getattr(self.navigator, "account_executed_until", None)
        if account is not None and (now_s is not None or not np.array_equal(command, self._executed_command)):
            account(now_s)
        self._executed_command = command.copy()
        # This deliberate integration point is confined to the wrapper so the
        # frozen navigation implementation and existing evaluations stay intact.
        self.navigator._command = command.copy()

    def step(self, frame: SensorFrame, now_s: float | None = None,
             evidence: TerrainEvidence | None = None) -> NavDecision:
        if evidence is not None:
            self.terrain.update(evidence)
        self.navigator._command = self._executed_command.copy()
        decision = self.navigator.step(frame, now_s=now_s)
        now = float(frame.stamp_s if now_s is None else now_s)
        if self.assume_planar:
            self.last_check = TerrainCheck(True, "terrain_assumed_planar_unverified", 0)
        else:
            c = self.navigator.config
            cells = self.terrain.swept_cells(decision.pose, decision.command,
                    c.body_length, c.body_width, c.safety_margin, c.dwa_horizon)
            self.last_check = self.terrain.check_cells(cells, now)
        if not self.last_check.allowed:
            self.set_executed_command(np.zeros(3), now_s=now)
            self.navigator._hold_start = None
            # A safety gate may suppress motion but must not hide a terminal
            # localization or recovery failure from the episode evaluator.
            terminal = decision.status == "failed"
            reason = (decision.reason + "; " + self.last_check.reason) if terminal else self.last_check.reason
            return NavDecision(np.zeros(3), "failed" if terminal else "stopped", decision.pose.copy(),
                               decision.confidence, decision.path.copy(), reason)
        self.set_executed_command(decision.command, now_s=now)
        return NavDecision(decision.command.copy(), decision.status, decision.pose.copy(),
                           decision.confidence, decision.path.copy(),
                           decision.reason + "; " + self.last_check.reason)
