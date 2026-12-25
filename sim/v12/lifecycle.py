# SPDX-License-Identifier: Apache-2.0
"""Local implementation of the documented v2 episode-signal transitions.

The evaluator supplies the goal predicate and confirmed detection identities;
neither is an Agent input. This is a development implementation, not the
organizer's reference executor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LifecycleDecision:
    event: dict | None = None
    apply_action: bool = False
    reset_robot: bool = False
    finished: bool = False


class V12Lifecycle:
    """Handle one task's starts, resets, termination and target deduplication."""

    def __init__(self, time_limit_s: float):
        self.time_limit_s = float(time_limit_s)
        if not math.isfinite(self.time_limit_s) or self.time_limit_s <= 0:
            raise ValueError("time limit must be finite and positive")
        self.reset_task()

    def reset_task(self):
        """Start a new task, clearing the clock, events and confirmed targets."""
        self.phase = "waiting"
        self.start_time_s = None
        self.last_time_s = None
        self.events = []
        self.confirmed_targets = set()

    def _time(self, now_s):
        now = float(now_s)
        if not math.isfinite(now) or now < 0:
            raise ValueError("time must be finite and nonnegative")
        if self.last_time_s is not None and now < self.last_time_s - 1e-9:
            raise ValueError("time must not go backwards")
        self.last_time_s = now
        return now

    @staticmethod
    def _signal(value):
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("episode signals must be finite and in [0, 1]")
        return value >= .5

    def _emit(self, event):
        self.events.append(event)
        return event

    def advance(self, now_s, episode_start, episode_end, *, in_goal):
        """Apply one pair of model requests at cumulative local time ``now_s``."""
        if self.phase == "ended":
            raise RuntimeError("task has ended; reset it before advancing")
        start = self._signal(episode_start)
        end = self._signal(episode_end)
        now = self._time(now_s)

        if self.phase == "running":
            elapsed = now - self.start_time_s
            if elapsed >= self.time_limit_s - 1e-9:
                self.phase = "ended"
                event = self._emit({"event": "episode_end", "simulation_s": self.time_limit_s,
                                    "reason": "rule_time_limit_reached"})
                return LifecycleDecision(event=event, finished=True)
        else:
            elapsed = 0.0

        # Per-batch-element simultaneous requests are ignored, including while
        # waiting for the first start. Time-limit handling above has priority.
        if start and end:
            return LifecycleDecision(apply_action=self.phase == "running")
        if start:
            if self.phase == "waiting":
                self.phase = "running"
                self.start_time_s = now
                event = self._emit({"event": "episode_start", "simulation_s": 0.0})
                return LifecycleDecision(event=event, apply_action=True)
            event = self._emit({"event": "episode_reset", "simulation_s": elapsed})
            return LifecycleDecision(event=event, reset_robot=True)
        if end and self.phase == "running" and in_goal:
            self.phase = "ended"
            event = self._emit({"event": "episode_end", "simulation_s": elapsed, "reason": "completed"})
            return LifecycleDecision(event=event, finished=True)
        return LifecycleDecision(apply_action=self.phase == "running")

    def confirm_target(self, now_s, target_id, detection, *, frame=None):
        """Record an already confirmed evaluator-side target once per task."""
        now = self._time(now_s)
        if self.phase != "running" or now - self.start_time_s >= self.time_limit_s - 1e-9:
            return None
        try:
            hash(target_id)
        except TypeError as exc:
            raise ValueError("target identity must be hashable") from exc
        try:
            values = [float(value) for value in detection]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("confirmed detection must contain five finite values") from exc
        if (len(values) != 5 or not all(math.isfinite(value) and 0 <= value <= 1 for value in values)
                or values[1] > values[3] or values[2] > values[4]):
            raise ValueError("confirmed detection must be a valid [confidence,xmin,ymin,xmax,ymax]")
        if frame is not None and (not isinstance(frame, int) or isinstance(frame, bool) or frame < 0):
            raise ValueError("frame must be a nonnegative integer")
        if target_id in self.confirmed_targets:
            return None
        self.confirmed_targets.add(target_id)
        event = {"event": "target_detected", "simulation_s": now - self.start_time_s, "detection": values}
        if frame is not None:
            event["frame"] = frame
        return self._emit(event)
