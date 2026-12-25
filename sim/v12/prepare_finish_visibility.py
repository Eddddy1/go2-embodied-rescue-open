# SPDX-License-Identifier: Apache-2.0
"""Prepare sector-split H visibility labels from an offline GLB depth mask."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    registration = json.loads((a.data / "registration.json").read_text())
    goal = np.asarray(registration["goal_xy_evaluator_only"])
    with np.load(a.data / "plan.npz", allow_pickle=False) as f:
        qpos, distance = f["qpos_evaluator_only"].copy(), f["finish_distance_evaluator_only"].copy()
    with np.load(a.masks, allow_pickle=False) as f:
        masks, pixel_counts = f["mask_evaluator_only"].copy(), f["pixel_count"].copy()
    if len(qpos) != len(masks):
        raise ValueError("mask and pose counts differ")
    angle = np.arctan2(qpos[:, 1] - goal[1], qpos[:, 0] - goal[0])
    sector = np.clip(np.floor((angle + np.pi) / (2 * np.pi) * 8).astype(int), 0, 7)
    labels = np.zeros(len(masks), np.uint8)
    for i, mask in enumerate(masks):
        if pixel_counts[i] < 4:
            continue
        _, x = np.where(mask)
        u = (float(x.mean()) + .5) / mask.shape[1]
        labels[i] = 1 if u < .35 else 2 if u <= .65 else 3
    images = []
    for i in range(len(labels)):
        with np.load(a.data / "frames" / f"{i:05}.npz", allow_pickle=False) as f:
            rgb = f["rgb"]
            if rgb.shape != (3, 64, 64) or not np.isfinite(rgb).all():
                raise ValueError(f"bad RGB {i}")
            images.append(np.clip(np.rint(rgb*255), 0, 255).astype(np.uint8))
    images = np.stack(images)
    groups = {"train": [0, 3, 4, 7], "validation": [1, 5], "test": [2, 6]}
    summary = {}
    for name, allowed in groups.items():
        ids = np.flatnonzero(np.isin(sector, allowed))
        out = a.output / f"{name}.npz"
        np.savez_compressed(out, rgb=images[ids], label=labels[ids], source_frame=ids.astype(np.int32),
                            distance_evaluator_only=distance[ids], sector_evaluator_only=sector[ids])
        summary[name] = {"frames": len(ids), "sectors": allowed,
                         "label_counts_none_left_center_right": np.bincount(labels[ids], minlength=4).tolist(),
                         "sha256": sha256(out)}
    result = {"scope": "one public scene; offline approximate marker-visibility and visible-pixel direction labels, not arrival or official segmentation",
              "plan_sha256": sha256(a.data / "plan.npz"), "masks_sha256": sha256(a.masks),
              "pixel_threshold": 4, "groups": summary,
              "limitations": "OSMesa mask omits robot/dynamic objects; RGB64 may drop tiny mask pixels; visible-pixel centroid need not equal marker centre; same scene and known H location"}
    (a.output / "registration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
