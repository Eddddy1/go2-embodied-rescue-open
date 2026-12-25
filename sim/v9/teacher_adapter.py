# SPDX-License-Identifier: Apache-2.0
"""Map the frozen legacy teacher into the v1.0.05 guide-PD contract."""
from __future__ import annotations

import numpy as np

from sim.competition_runtime import DEFAULT_POS as LEGACY_HOME, PolicyWorker

V9_HOME_LEGACY = np.array([0.0, .9, -1.8] * 4, dtype=np.float32)

OFFICIAL_TO_LEGACY = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
LEGACY_TO_OFFICIAL = np.argsort(OFFICIAL_TO_LEGACY)


class V9TeacherWorker:
    def __init__(self, *, legacy_worker=None):
        self.legacy_worker = legacy_worker or PolicyWorker("teacher")
        self.metadata = {
            "policy": "v9_legacy_teacher_adapter",
            "source": self.legacy_worker.metadata,
            "joint_mapping": "official FR,FL,RR,RL -> teacher FL,FR,RL,RR",
        }
        self.reset()

    def reset(self):
        self.legacy_worker.reset()
        self.previous_raw = np.zeros(12, dtype=np.float32)
        self.last_target = LEGACY_HOME.copy()

    def request(self, obs_official):
        q = np.asarray(obs_official["q"], dtype=np.float32)
        qd = np.asarray(obs_official["qd"], dtype=np.float32)
        previous = np.asarray(obs_official["previous_action"], dtype=np.float32)
        if any(value.shape != (12,) for value in (q, qd, previous)):
            raise ValueError("joint vectors must have 12 values")
        q_legacy = q[OFFICIAL_TO_LEGACY]
        qd_legacy = qd[OFFICIAL_TO_LEGACY]
        teacher_obs = {
            "gyro": np.asarray(obs_official["gyro"], dtype=np.float32).tolist(),
            "gravity": np.asarray(obs_official["gravity"], dtype=np.float32).tolist(),
            "command": np.asarray(obs_official["command"], dtype=np.float32).tolist(),
            "q": q_legacy.tolist(),
            "qd": qd_legacy.tolist(),
            "previous_action": self.previous_raw.copy().tolist(),
        }
        raw = np.clip(
            np.asarray(self.legacy_worker.request(teacher_obs)["action"], dtype=np.float32),
            -10.0,
            10.0,
        )
        target = LEGACY_HOME + .25 * raw
        target[3:6] = self.last_target[3:6] + .9 * (target[3:6] - self.last_target[3:6])
        self.last_target[:] = target
        self.previous_raw[:] = raw
        torque = 25.0 * (target - q_legacy) - .5 * qd_legacy
        guide_legacy = (q_legacy + (torque + 2.0 * qd_legacy) / 40.0 - V9_HOME_LEGACY) / .35
        guide_official = guide_legacy[LEGACY_TO_OFFICIAL]
        return np.clip(guide_official, -1.0, 1.0).astype(np.float32)

    def close(self):
        return self.legacy_worker.close()
