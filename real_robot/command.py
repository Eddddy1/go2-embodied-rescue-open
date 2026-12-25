# SPDX-License-Identifier: Apache-2.0
"""Prepare Sport API intents without initializing DDS or publishing commands."""
import math
import numpy as np


class CommandPreparer:
    """Shadow watchdog and slew limiter. Call every tick, including input loss.

    Invalid data requests StopMove immediately. Limits are development values,
    not measured braking dynamics. A transport and independent watchdog are
    still required for live operation.
    """
    def __init__(self, limits=(.3, .15, .5), acceleration=(.4, .3, .8),
                 command_timeout_s=.2, state_timeout_s=.1):
        self.limits = np.asarray(limits, float)
        self.acceleration = np.asarray(acceleration, float)
        if (self.limits.shape != (3,) or self.acceleration.shape != (3,)
                or not np.isfinite([*self.limits, *self.acceleration]).all()
                or min(*self.limits, *self.acceleration) <= 0):
            raise ValueError("three positive finite limits and accelerations required")
        if not all(math.isfinite(v) and v > 0 for v in (command_timeout_s, state_timeout_s)):
            raise ValueError("positive finite timeouts required")
        self.command_timeout_s, self.state_timeout_s = command_timeout_s, state_timeout_s
        self.last_now = None
        self.previous = np.zeros(3)

    def step(self, velocity, *, now_s, command_stamp_s, state_stamp_s,
             permitted=False, localization_valid=False):
        if not math.isfinite(now_s) or (self.last_now is not None and now_s <= self.last_now):
            raise ValueError("strictly advancing finite monotonic time required")
        dt = 0. if self.last_now is None else now_s-self.last_now
        self.last_now = now_s
        reason = None
        try:
            target = np.asarray(velocity, float)
            if target.shape != (3,) or not np.isfinite(target).all():
                reason = "INVALID_COMMAND"
        except (ValueError, TypeError):
            target, reason = np.zeros(3), "INVALID_COMMAND"
        if permitted is not True or localization_valid is not True:
            reason = "NOT_PERMITTED_OR_LOCALIZED"
        for name, stamp, timeout in (("COMMAND", command_stamp_s, self.command_timeout_s),
                                     ("STATE", state_stamp_s, self.state_timeout_s)):
            if not math.isfinite(stamp) or not 0 <= now_s-stamp <= timeout:
                reason = name+"_STALE_OR_FUTURE"
        # A long scheduling gap requests stop rather than spending accumulated
        # wall time on a large catch-up acceleration.
        if dt > self.command_timeout_s:
            reason = "CONTROL_LOOP_GAP"
        if reason:
            self.previous[:] = 0.
            return {"operation": "StopMove", "velocity": [0., 0., 0.],
                    "reason": reason, "transport": "NONE_SHADOW_ONLY"}
        target = np.clip(target, -self.limits, self.limits)
        self.previous += np.clip(target-self.previous, -self.acceleration*dt,
                                 self.acceleration*dt)
        return {"operation": "Move", "velocity": self.previous.tolist(),
                "reason": "FILTERED_SHADOW_INTENT", "transport": "NONE_SHADOW_ONLY"}
