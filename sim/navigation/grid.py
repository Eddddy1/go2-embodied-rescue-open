# SPDX-License-Identifier: Apache-2.0
"""A growing log-odds map. All array rows increase with world y.

This implementation is original code. No third-party source was copied.
"""

from __future__ import annotations

import numpy as np

from .scan_contract import obstacle_mask, sanitize_scan


class OccupancyGrid:
    """Unknown cells stay unknown until traversed by a valid measured ray.

    ``as_array()`` returns -1/0/100 for unknown/free/occupied, in [y, x]
    order. Render it with ``origin='lower', extent=grid.extent``. Cells
    with inconclusive log odds are conservatively returned as occupied.
    ``origin_xy`` is the lower-left cell edge, not a cell centre.
    """

    def __init__(self, resolution: float = .1, initial_size: int = 201, max_size: int = 1601):
        if resolution <= 0 or initial_size < 3 or max_size < initial_size:
            raise ValueError("invalid map dimensions")
        self.resolution = float(resolution)
        self.max_size = int(max_size)
        self.origin_xy = np.full(2, -(initial_size // 2 + .5) * resolution)
        self.log_odds = np.zeros((initial_size, initial_size), dtype=np.float32)
        self.observed = np.zeros_like(self.log_odds, dtype=bool)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        h, w = self.log_odds.shape
        return (float(self.origin_xy[0]), float(self.origin_xy[0] + w * self.resolution),
                float(self.origin_xy[1]), float(self.origin_xy[1] + h * self.resolution))

    def world_to_cell(self, points):
        return np.floor((np.asarray(points) - self.origin_xy) / self.resolution).astype(np.int64)

    def cell_to_world(self, cells):
        return self.origin_xy + (np.asarray(cells) + .5) * self.resolution

    def in_bounds(self, cells):
        c = np.asarray(cells)
        return ((c[..., 0] >= 0) & (c[..., 0] < self.log_odds.shape[1]) &
                (c[..., 1] >= 0) & (c[..., 1] < self.log_odds.shape[0]))

    def ensure_contains(self, points):
        c = self.world_to_cell(points).reshape(-1, 2)
        low = np.maximum(0, -c.min(axis=0) + 2)
        high = np.maximum(0, c.max(axis=0) + 3 - np.array(self.log_odds.shape[::-1]))
        if not np.any(low + high):
            return
        # Chunked growth keeps world coordinates invariant across padding.
        low = ((low + 63) // 64) * 64
        high = ((high + 63) // 64) * 64
        shape = np.array(self.log_odds.shape[::-1]) + low + high
        if np.any(shape > self.max_size):
            raise RuntimeError("online map extent exceeds configured max_size")
        pads = ((int(low[1]), int(high[1])), (int(low[0]), int(high[0])))
        self.log_odds = np.pad(self.log_odds, pads)
        self.observed = np.pad(self.observed, pads)
        self.origin_xy -= low * self.resolution

    def known_free(self):
        return self.observed & (self.log_odds < -.2)

    def occupied(self):
        return self.observed & (self.log_odds >= -.2)

    def as_array(self):
        out = np.full(self.log_odds.shape, -1, dtype=np.int8)
        out[self.observed] = 100
        out[self.known_free()] = 0
        return out

    def display_array(self):
        """Keep weak/conflicting returns distinct from repeatedly observed hits."""
        out = np.full(self.log_odds.shape, -1, dtype=np.int8)
        out[self.observed] = 50
        out[self.observed & (self.log_odds < -.65)] = 0
        out[self.observed & (self.log_odds >= 1.6)] = 100
        return out

    def cells_free(self, points):
        c = self.world_to_cell(points)
        inside = self.in_bounds(c)
        result = np.zeros(c.shape[:-1], dtype=bool)
        good = c[inside]
        result[inside] = self.observed[good[:, 1], good[:, 0]] & (self.log_odds[good[:, 1], good[:, 0]] < -.2)
        return result

    def integrate(self, pose, distances, valid, angles, max_range, sensor_offset_xy=(0., 0.), endpoint_hits=None):
        """Insert planar rays; valid max-range returns clear without a hit.

        Invalid/NaN/too-short measurements never clear any cells. This is a
        planar interpretation of the height-aggregated competition scan;
        it does not establish terrain height or overhead clearance.
        """
        d, good = sanitize_scan(distances, valid, max_range)
        is_hit = obstacle_mask(endpoint_hits, good)[good]
        if not np.any(good):
            return
        ranges = np.minimum(d[good], max_range)
        theta = angles[good] + pose[2]
        co, si = np.cos(pose[2]), np.sin(pose[2])
        ray_origin = pose[:2] + np.array([[co, -si], [si, co]]) @ np.asarray(sensor_offset_xy)
        ends = ray_origin + ranges[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
        self.ensure_contains(np.vstack((ray_origin, ends)))
        start = self.world_to_cell(ray_origin)
        end_cells = self.world_to_cell(ends)
        hit_cells = []
        free_cells = []
        for i, end in enumerate(end_cells):
            delta = end - start
            # Half-cell samples include cells along each measured beam.
            steps = max(1, int(np.max(np.abs(delta))) * 2)
            cells = np.floor(start + .5 + np.linspace(0, 1, steps + 1)[:, None] * delta).astype(np.int64)
            hit = is_hit[i] and ranges[i] < max_range - 1e-3
            if hit:
                cells = cells[np.any(cells != end, axis=1)]
                hit_cells.append(end)
            free_cells.append(cells)
        free = np.unique(np.concatenate(free_cells), axis=0)
        if hit_cells:
            hits = np.unique(hit_cells, axis=0)
            # An occupied endpoint wins over a crossing beam in this frame.
            free_ids = free[:, 1] * self.log_odds.shape[1] + free[:, 0]
            hit_ids = hits[:, 1] * self.log_odds.shape[1] + hits[:, 0]
            free = free[~np.isin(free_ids, hit_ids)]
        else:
            hits = np.empty((0, 2), dtype=int)
        self.log_odds[free[:, 1], free[:, 0]] -= .65
        self.observed[free[:, 1], free[:, 0]] = True
        if len(hits):
            self.log_odds[hits[:, 1], hits[:, 0]] += 1.0
            self.observed[hits[:, 1], hits[:, 0]] = True
        np.clip(self.log_odds, -4, 4, out=self.log_odds)

    def match_likelihood(self):
        """Small, NumPy-only occupied-distance approximation for matching."""
        occ = self.occupied()
        p = np.pad(occ, 3)
        h, w = occ.shape
        result = np.zeros_like(self.log_odds)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                weight = np.exp(-.5 * (dx * dx + dy * dy) / 1.2**2)
                view = p[3 + dy:3 + dy + h, 3 + dx:3 + dx + w]
                np.maximum(result, view * weight, out=result)
        return result

    def planning_mask(self, clearance):
        """Known-free centres with a width-based occupied-cell margin."""
        occ = self.occupied()
        n = int(np.ceil(clearance / self.resolution))
        p = np.pad(occ, n)
        blocked = np.zeros_like(occ)
        h, w = occ.shape
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                if np.hypot(dx, dy) * self.resolution <= clearance + self.resolution * .5:
                    blocked |= p[n + dy:n + dy + h, n + dx:n + dx + w]
        return self.known_free() & ~blocked
