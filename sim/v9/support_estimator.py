# SPDX-License-Identifier: Apache-2.0
"""Proprioceptive foot-support estimate for the v9 phase controller."""
from __future__ import annotations

from pathlib import Path

import numpy as np


# The leading 45 values are the public proprioceptive block; 45:47 are phase.
# Exclude the three velocity command slots from the support predictor.
SUPPORT_FEATURES = np.r_[0:6, 9:47]


class SupportEstimator:
    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as source:
            self.mean, self.std, self.first_weight, self.first_bias, self.last_weight, self.last_bias = (
                np.asarray(source[key], dtype=np.float32)
                for key in ("mean", "std", "first_weight", "first_bias", "last_weight", "last_bias")
            )
        width = len(SUPPORT_FEATURES)
        hidden = self.first_bias.size
        if (self.mean.shape != (width,) or self.std.shape != (width,)
                or self.first_weight.shape != (width, hidden) or self.last_weight.shape != (hidden, 4)
                or self.first_bias.shape != (hidden,) or self.last_bias.shape != (4,)
                or np.any(self.std <= 0)
                or not all(np.isfinite(a).all() for a in (self.mean, self.std, self.first_weight,
                                                         self.first_bias, self.last_weight, self.last_bias))):
            raise ValueError(f"Invalid support estimator parameters in {self.path}")

    def predict(self, features, *, transition_width=0.0):
        observation = (features[SUPPORT_FEATURES] - self.mean) / self.std
        hidden = np.maximum(observation @ self.first_weight + self.first_bias, 0.0)
        logits = hidden @ self.last_weight + self.last_bias
        if transition_width > 0:
            return np.clip(0.5 + logits / transition_width, 0, 1)
        return logits >= 0
