# SPDX-License-Identifier: Apache-2.0
"""Validate and pack selected partitions of PBR football detection data."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--partitions", nargs="+", choices=("train", "validation", "test"), required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    registration = json.loads((a.data / "registration.json").read_text())
    codes = {"train": 0, "validation": 1, "test": 2}
    report = {"scope": "static PBR data quality audit, one known scene and existing trajectory; evaluator masks provide labels, not model inputs",
              "registration_sha256": sha256(a.data / "registration.json"), "partitions": {}}
    sample_views = []
    with np.load(a.data / "plan.npz", allow_pickle=False) as plan:
        split = plan["split"].copy()
    for name in a.partitions:
        indices = np.flatnonzero(split == codes[name])
        rgbs, labels, all_boxes, source, filenames = [], [], [], [], []
        visible_hist, requested_hist, widths = Counter(), Counter(), []
        zero_target_visible = 0
        quantization_max = 0.
        for index in indices:
            file = a.data / "frames" / f"{index:05}.npz"
            with np.load(file, allow_pickle=False) as f:
                rgb = f["rgb"].astype(np.float32)
                boxes = f["boxes_evaluator_only"].astype(np.float32)
                requested = int(f["requested_targets"])
                source_frame = int(f["trajectory_frame"])
                actual_split = int(f["split"])
            if rgb.shape != (3, 64, 64) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
                raise ValueError(f"invalid RGB: {file}")
            if boxes.shape != (2, 5) or not np.isfinite(boxes).all() or np.any((boxes < 0) | (boxes > 1)):
                raise ValueError(f"invalid boxes: {file}")
            present = boxes[:, 0] > .5
            if np.any(boxes[present, 1] >= boxes[present, 3]) or np.any(boxes[present, 2] >= boxes[present, 4]):
                raise ValueError(f"non-positive box: {file}")
            if actual_split != codes[name]:
                raise ValueError(f"split mismatch: {file}")
            visible = int(present.sum())
            visible_hist[visible] += 1
            requested_hist[requested] += 1
            zero_target_visible += int(requested == 0 and visible > 0)
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2]) * present
            target = boxes[int(np.argmax(area))].copy() if visible else np.zeros(5, dtype=np.float32)
            if visible:
                widths.extend(((boxes[present, 3] - boxes[present, 1]) * 64).tolist())
            pixels = np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)
            quantization_max = max(quantization_max, float(np.max(np.abs(pixels.astype(np.float32) / 255 - rgb))))
            rgbs.append(pixels)
            labels.append(target)
            all_boxes.append(boxes)
            source.append(source_frame)
            filenames.append(index)
            if name in ("train", "validation") and visible and len(sample_views) < 24:
                sample_views.append((name, int(index), pixels, boxes))
        out = a.output / f"{name}.npz"
        np.savez_compressed(out, rgb=np.stack(rgbs), target=np.stack(labels),
                            boxes_evaluator_only=np.stack(all_boxes), source_frame=np.asarray(source, np.int32),
                            sample_id=np.asarray(filenames, np.int32))
        report["partitions"][name] = {"frames": len(indices), "visible_target_count_histogram": dict(visible_hist),
                                      "requested_target_count_histogram": dict(requested_hist),
                                      "unexpected_visible_with_zero_requested": zero_target_visible,
                                      "distinct_trajectory_frames": len(set(source)),
                                      "visible_box_width_rgb64_px_quantiles_10_50_90": np.percentile(widths, [10, 50, 90]).tolist() if widths else None,
                                      "max_rgb_quantization_error": quantization_max, "sha256": sha256(out)}
    if sample_views:
        tile, columns = 160, 4
        rows = (len(sample_views) + columns - 1) // columns
        canvas = Image.new("RGB", (tile * columns, (tile + 20) * rows), "white")
        draw = ImageDraw.Draw(canvas)
        for i, (name, index, rgb, boxes) in enumerate(sample_views):
            x, y = (i % columns) * tile, (i // columns) * (tile + 20)
            im = Image.fromarray(rgb.transpose(1, 2, 0)).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(im, (x, y))
            for box in boxes:
                if box[0]:
                    draw.rectangle((x + box[1] * tile, y + box[2] * tile, x + box[3] * tile, y + box[4] * tile),
                                   outline="lime", width=2)
            draw.text((x + 3, y + tile + 2), f"{name} #{index}", fill="black")
        canvas.save(a.output / "label_audit.png")
    (a.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
