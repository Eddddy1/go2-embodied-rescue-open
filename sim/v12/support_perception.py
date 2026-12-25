# SPDX-License-Identifier: Apache-2.0
"""Small RGB + reduced-LiDAR support classifier, suitable for graph composition."""
from __future__ import annotations

import torch
from torch import nn


class SupportPerception(nn.Module):
    """Three independently classified corridors: right, centre, left.

    Logits per corridor are unsafe/supported/unobserved. The model sees only
    camera, measured range/validity and projected gravity, not world geometry.
    """

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.ReLU(),
                                   nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
                                   nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
                                   nn.AvgPool2d(2), nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU())
        self.sensor = nn.Sequential(nn.Linear(147, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 9))
        selector = torch.zeros(189, 147)
        selector[45:189, :144] = torch.eye(144)
        selector[3:6, 144:147] = torch.eye(3)
        self.register_buffer("selector", selector)
        for name, indices in (("safe_logits", (1, 4, 7)), ("unsafe_logits", (0, 3, 6)),
                              ("unknown_logits", (2, 5, 8))):
            projection = torch.zeros(9, 3)
            for i, index in enumerate(indices):
                projection[index, i] = 1
            self.register_buffer(name, projection)

    def forward(self, obs, rgb):
        sensory = obs @ self.selector
        return self.head(torch.cat((self.image(rgb), self.sensor(sensory)), dim=1))

    def support_margin(self, obs, rgb):
        logits = self(obs, rgb)
        unsafe, unknown = logits @ self.unsafe_logits, logits @ self.unknown_logits
        maximum = unknown + torch.relu(unsafe - unknown)
        return logits @ self.safe_logits - maximum
