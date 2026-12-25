# SPDX-License-Identifier: Apache-2.0
"""Stateful task-rule transitions for the Go2 reference task."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from sim.v9.task import TaskSpec


@dataclass(frozen=True)
class EpisodeStep:
    checkpoint: int
    checkpoint_reached: int | None
    at_goal: bool
    goal_hold_s: float
    fall_candidate: bool
    fall_hold_s: float
    fallen: bool
    in_legal_region: bool
    in_water_region: bool
    task_done: bool


@dataclass
class EpisodeTracker:
    task: TaskSpec
    checkpoint: int = 0
    hold_start: float | None = None
    fall_start: float | None = None
    fall_hold_s: float = 0.0
    fall_detected: bool = False
    illegal_region: bool = False
    water_region_entered: bool = False
    checkpoint_events: list[dict] = field(default_factory=list)

    def _inside_legal_region(self, xyz) -> bool:
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            return False
        for region in self.task.manifest["rules"].get("legal_regions", []):
            low = np.asarray(region["low"], dtype=float)
            high = np.asarray(region["high"], dtype=float)
            if np.all(xyz >= low) and np.all(xyz <= high):
                return True
        return False

    def _inside_water_region(self, xyz) -> bool:
        """Diagnostic base-centre check; platform contact semantics may differ."""
        xyz = np.asarray(xyz, dtype=float)
        for region in self.task.manifest["rules"].get("water_regions", []):
            low = np.asarray(region["low"], dtype=float)
            high = np.asarray(region["high"], dtype=float)
            if np.all(xyz >= low) and np.all(xyz <= high):
                return True
        return False

    def update(
        self,
        now_s: float,
        xyz,
        *,
        fall_candidate: bool,
    ) -> EpisodeStep:
        now_s = float(now_s)
        xyz = np.asarray(xyz, dtype=float)
        if not math.isfinite(now_s) or xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("episode state must contain finite time and XYZ")

        reached = None
        if self.checkpoint < len(self.task.route):
            target = np.asarray(self.task.route[self.checkpoint][:2], dtype=float)
            if np.linalg.norm(xyz[:2] - target) <= self.task.waypoint_radius_m:
                reached = self.checkpoint
                self.checkpoint_events.append({
                    "t": now_s,
                    "index": reached,
                    "position": xyz.tolist(),
                })
                self.checkpoint += 1

        legal = self._inside_legal_region(xyz)
        if not legal:
            self.illegal_region = True
        water = self._inside_water_region(xyz)
        self.water_region_entered |= water

        if fall_candidate:
            self.fall_start = now_s if self.fall_start is None else self.fall_start
            self.fall_hold_s = now_s - self.fall_start
        else:
            self.fall_start = None
            self.fall_hold_s = 0.0

        fall_hold_required = float(
            self.task.manifest.get("acceptance", {}).get("fall_hold_s", 0.1)
        )
        if self.fall_hold_s + 1e-9 >= fall_hold_required:
            self.fall_detected = True

        final = np.asarray(self.task.route[-1][:2], dtype=float)
        at_goal = (
            self.checkpoint == len(self.task.route)
            and np.linalg.norm(xyz[:2] - final) <= self.task.waypoint_radius_m
        )
        if at_goal:
            self.hold_start = now_s if self.hold_start is None else self.hold_start
        else:
            self.hold_start = None
        goal_hold_s = 0.0 if self.hold_start is None else now_s - self.hold_start
        goal_hold_required = float(self.task.manifest["rules"]["goal_hold_s"])

        return EpisodeStep(
            checkpoint=self.checkpoint,
            checkpoint_reached=reached,
            at_goal=at_goal,
            goal_hold_s=goal_hold_s,
            fall_candidate=bool(fall_candidate),
            fall_hold_s=self.fall_hold_s,
            fallen=self.fall_detected,
            in_legal_region=legal,
            in_water_region=water,
            task_done=at_goal and goal_hold_s + 1e-9 >= goal_hold_required,
        )
