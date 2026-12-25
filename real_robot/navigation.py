# SPDX-License-Identifier: Apache-2.0
"""Observed-map navigation with external measured localization, no simulation truth.

Upstream must supply a gravity-aligned traversability grid in one fixed map
frame. A 2D obstacle projection alone is not sufficient to mark ground FREE.
This wrapper neither estimates pose nor talks to a robot.
"""
from dataclasses import dataclass
import math

import numpy as np

from sim.v12.astar_dwa_navigation import (
    AStarDWAPlanner, DWAConfig, Footprint, ObservedGrid, Pose2D, Velocity2D,
)


@dataclass(frozen=True)
class NavigationInput:
    pose: Pose2D                 # map -> base pose, metres/radians
    velocity: Velocity2D         # measured base-frame vx, vy, yaw rate
    pose_stamp_s: float          # stamps and now_s share a monotonic time base
    map_stamp_s: float           # local evidence, not static-map file mtime
    localization_valid: bool
    terrain_valid: bool          # support/slope/clearance checked upstream


class NavigationModule:
    def __init__(self, grid: ObservedGrid, waypoints_xy, *,
                 max_pose_age_s=.2, max_map_age_s=.3,
                 footprint=Footprint(), config=DWAConfig(), local_planner=None,
                 astar_clearance_m=None):
        ages = (max_pose_age_s, max_map_age_s)
        if not all(math.isfinite(v) and v > 0 for v in ages):
            raise ValueError("positive finite freshness limits required")
        self.planner = AStarDWAPlanner(grid, waypoints_xy, footprint, config,
            local_planner=local_planner, astar_clearance_m=astar_clearance_m)
        self.max_pose_age_s, self.max_map_age_s = ages
        self.last_now = None

    def step(self, frame: NavigationInput, now_s: float):
        if not math.isfinite(now_s) or (self.last_now is not None and now_s <= self.last_now):
            raise ValueError("time must advance; create a new module after clock reset")
        self.last_now = now_s
        reason = None
        if frame.localization_valid is not True:
            reason = "LOCALIZATION_INVALID"
        elif frame.terrain_valid is not True:
            reason = "TERRAIN_UNVERIFIED"
        elif not np.isfinite([*frame.pose.array(), *frame.velocity.array()]).all():
            reason = "NONFINITE_STATE"
        else:
            for name, stamp, limit in (("POSE", frame.pose_stamp_s, self.max_pose_age_s),
                                        ("MAP", frame.map_stamp_s, self.max_map_age_s)):
                if not math.isfinite(stamp) or not 0 <= now_s-stamp <= limit:
                    reason = name+"_STALE_OR_FUTURE"
                    break
        if reason:
            return {"command": [0., 0., 0.], "status": reason, "path": [],
                    "claim": "OFFLINE_REQUESTED_STOP_NOT_PHYSICAL_STOP"}
        # Entering a positional tolerance once is not persistent completion.
        # Reacquire the last goal if stopping drift carries the measured pose
        # outside tolerance. Never count command-integrated progress as arrival.
        planner = self.planner
        if (len(planner.goals) and planner.goal_index == len(planner.goals)
                and np.linalg.norm(frame.pose.array()[:2]-planner.goals[-1]) > planner.config.goal_tolerance):
            planner.goal_index = len(planner.goals)-1
            planner.path = np.empty((0,2))
        result = self.planner.step(frame.pose, frame.velocity, now_s)
        return {"command": result.command.array().tolist(), "status": result.status,
                "path": result.path.tolist(), "goal_index": result.goal_index,
                "diagnostics": result.diagnostics, "claim": "OFFLINE_ESTIMATE_ONLY"}
