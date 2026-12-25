# SPDX-License-Identifier: Apache-2.0
"""Train the compact finish-marker (H/ring) direction head on PBR frames."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class FinishPerception(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
            nn.Linear(64, 4))

    def forward(self, rgb):
        return self.image(rgb)


def metrics(model, rgb, labels):
    with torch.no_grad():
        logits = model(rgb)
    prediction = logits.argmax(dim=1)
    none_logit = logits[:, 0:1]
    score = logits[:, 1:].max(dim=1).values - none_logit[:, 0]
    visible = labels != 0
    detected = prediction != 0
    out = {"frames": int(len(labels)), "visible": int(visible.sum()),
           "none": int((~visible).sum()), "accuracy": float((prediction == labels).float().mean()),
           "detected_visible": int((detected & visible).sum()),
           "false_visible": int((detected & ~visible).sum()),
           "direction_correct": int(((prediction == labels) & visible).sum()),
           "center_seen": int((labels[labels == 2]).numel()),
           "center_correct": int((prediction[labels == 2] == 2).sum()),
           "score_quantiles": np.percentile(score.numpy(), [10, 50, 90]).round(2).tolist()}
    return out, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=120801)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--extra-negative", type=Path,
                        help="PBR course frames far from the finish, added as none-class negatives")
    parser.add_argument("--negative-radius", type=float, default=4.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    with np.load(args.data, allow_pickle=False) as data:
        rgb = torch.from_numpy(data["rgb"].astype(np.float32) / 255)
        label = torch.from_numpy(data["label"].astype(np.int64))
        distance = data["distance"].astype(np.float32)
    if args.extra_negative:
        with np.load(args.extra_negative, allow_pickle=False) as data:
            xy = data["xy"]
            far = np.linalg.norm(xy - np.array([10.95, 8.95]), axis=1) > args.negative_radius
            extra = torch.from_numpy(data["rgb"][far].astype(np.float32) / 255)
            rgb = torch.cat((rgb, extra))
            label = torch.cat((label, torch.zeros(len(extra), dtype=torch.int64)))
            distance = np.concatenate((distance, np.full(len(extra), 99., np.float32)))
    holdout = (distance >= 1.6) & (distance < 2.3)
    train_index = np.where(~holdout)[0]
    hold_index = np.where(holdout)[0]
    model = FinishPerception()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    counts = torch.bincount(label[train_index], minlength=4).float()
    weights = torch.sqrt(counts.sum() / counts.clamp_min(1))
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    history = []
    start = time.monotonic()
    for step in range(args.steps):
        index = train_index[torch.randint(len(train_index), (args.batch,), generator=generator).numpy()]
        batch, targets = rgb[index], label[index]
        gain = .7 + .6 * torch.rand(args.batch, 3, 1, 1, generator=generator)
        offset = (torch.rand(args.batch, 1, 1, 1, generator=generator) - .5) * .08
        batch = (batch * gain + offset).clamp(0, 1)
        model.train()
        loss = loss_fn(model(batch), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        for group in optimizer.param_groups:
            group["lr"] = .0001 + .0009 * (1 + math.cos(math.pi * step / args.steps)) / 2
        optimizer.step()
        if step == 0 or (step + 1) % 1000 == 0:
            row = {"step": step + 1, "loss": float(loss.detach()), "seconds": time.monotonic() - start}
            history.append(row)
            print(json.dumps(row), flush=True)
    model.eval()
    report = {"steps": args.steps, "seed": args.seed, "parameters": sum(p.numel() for p in model.parameters()),
              "history": history, "train_frames": int(len(train_index)), "holdout_frames": int(len(hold_index)),
              "holdout_rule": "distance in [1.6, 2.3) m", "training_seconds": time.monotonic() - start}
    train_metrics, _ = metrics(model, rgb[train_index], label[train_index])
    hold_metrics, hold_score = metrics(model, rgb[hold_index], label[hold_index])
    report["train"] = train_metrics
    report["holdout"] = hold_metrics
    # threshold sweep on the held-out margin
    for threshold in (0., .5, 1., 2.):
        detected = hold_score >= threshold
        visible = label[hold_index] != 0
        report.setdefault("holdout_thresholds", {})[str(threshold)] = {
            "detected_visible": int((detected & visible).sum()),
            "visible": int(visible.sum()),
            "false_visible": int((detected & ~visible).sum()),
            "none": int((~visible).sum())}
    checkpoint = args.output / "finish.pt"
    torch.save({"model": model.state_dict(), "seed": args.seed, "steps": args.steps}, checkpoint)
    report["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"train": train_metrics, "holdout": hold_metrics,
                      "thresholds": report["holdout_thresholds"]}, indent=2))


if __name__ == "__main__":
    main()
