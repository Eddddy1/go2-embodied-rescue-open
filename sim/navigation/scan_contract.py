# SPDX-License-Identifier: Apache-2.0
"""Strict local 72-beam scan validation, independent of navigator state.

This is an input adapter; it does not define unresolved official sensor semantics.
In particular, missing and out-of-range returns never imply clear space.
"""

from __future__ import annotations

import numbers

import numpy as np


def sanitize_scan(ranges, valid, max_range, min_range=.05):
    """Return detached ``(distances, validity)`` arrays with shape ``(72,)``.

    Distances must be finite and lie within the inclusive local range interval.
    A mask value is true only when it is Boolean true or the finite real number
    one. Zero means false; NaN, infinity, other numbers, and nonnumeric values
    mean false. Invalid distances are replaced by NaN, never a clear ray.

    Shape and invalid interval parameters raise ``ValueError``. Nonnumeric
    distance arrays raise ``ValueError`` through NumPy's numeric conversion.
    Neither input is mutated and returned arrays never alias either input.
    """
    try:
        lo, hi = float(min_range), float(max_range)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scan range limits must be finite positive real numbers") from exc
    if not np.isfinite([lo, hi]).all() or not 0 < lo <= hi:
        raise ValueError("scan range limits must satisfy 0 < min_range <= max_range")

    if np.iscomplexobj(ranges):
        raise ValueError("LiDAR distances must be real numbers")
    distances = np.array(ranges, dtype=float, copy=True)
    mask = np.asarray(valid)
    if distances.shape != (72,) or mask.shape != (72,):
        raise ValueError("LiDAR distances and validity must each have shape (72,)")

    if mask.dtype.kind == "b":
        accepted = mask.copy()
    elif mask.dtype.kind in "iuf":
        accepted = np.isfinite(mask) & (mask == 1)
    elif mask.dtype.kind == "O":
        # Do not let truthy strings or arbitrary objects declare free space.
        accepted = np.array([
            isinstance(value, (numbers.Real, np.bool_)) and value == 1 and np.isfinite(value)
            for value in mask
        ], dtype=bool)
    else:
        accepted = np.zeros(72, dtype=bool)

    accepted &= np.isfinite(distances) & (distances >= lo) & (distances <= hi)
    distances[~accepted] = np.nan
    return distances, accepted


def obstacle_mask(endpoint_hits, valid):
    """Optional local finite-free-ray extension, absent in the official input.

    With no extension every finite below-max return keeps its original hit
    interpretation. An explicit mask must be Boolean; malformed masks cannot
    silently turn obstacle returns into free-space evidence.
    """
    valid = np.asarray(valid, dtype=bool)
    if endpoint_hits is None:
        return valid.copy()
    hits = np.asarray(endpoint_hits)
    if hits.shape != (72,) or hits.dtype != np.dtype(bool):
        raise ValueError('local obstacle_hit must be an explicit Boolean (72,) mask')
    return hits & valid
