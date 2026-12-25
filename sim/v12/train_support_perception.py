# SPDX-License-Identifier: Apache-2.0
"""Fit a compact perception component; independently report unsafe false accepts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from sim.v12.support_perception import SupportPerception


def load(path):
    with np.load(path, allow_pickle=False) as data:
        obs = np.zeros((len(data["rgb"]), 189), np.float32)
        obs[:, 45:117], obs[:, 117:189], obs[:, 3:6] = data["lidar"], data["valid"], data["gravity"]
        return (torch.from_numpy(obs), torch.from_numpy(data["rgb"].astype(np.float32) / 255),
                torch.from_numpy(data["label"].astype(np.int64)))


def metrics(model, values, margin=3.):
    obs, rgb, labels = values
    logits = []
    with torch.no_grad():
        for start in range(0, len(obs), 128):
            logits.append(model(obs[start:start + 128], rgb[start:start + 128]))
    scores = torch.cat(logits).reshape(-1, 3, 3)
    prediction = scores.argmax(dim=2)
    other = torch.maximum(scores[:, :, 0], scores[:, :, 2])
    accepted = scores[:, :, 1] - other >= margin
    safe, unsafe = labels == 1, labels != 1
    confusion = np.zeros((3, 3), np.int64)
    for actual, pred in zip(labels.flatten().numpy(), prediction.flatten().numpy()):
        confusion[actual, pred] += 1
    return {"accuracy": float((prediction == labels).float().mean()), "margin": margin,
            "confusion_actual_by_predicted": confusion.tolist(),
            "false_supported": int((accepted & unsafe).sum()), "unsafe_or_unknown": int(unsafe.sum()),
            "supported_recall": float((accepted & safe).sum() / max(int(safe.sum()), 1)),
            "supported_count": int(safe.sum())}, scores.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=120301)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--extra-evaluation", type=Path)
    parser.add_argument("--extra-train", type=Path, action="append", default=[])
    parser.add_argument("--extra-stride", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    train, val = load(args.data / "train.npz"), load(args.data / "validation.npz")
    if args.extra_stride < 1:
        parser.error("extra stride must be positive")
    for path in args.extra_train:
        extra = tuple(value[::args.extra_stride] for value in load(path))
        train = tuple(torch.cat((a, b), dim=0) for a, b in zip(train, extra))
    model = SupportPerception()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    counts = torch.bincount(train[2].flatten(), minlength=3).float()
    weights = torch.sqrt(counts.sum() / counts.clamp_min(1))
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    history = []
    start_time = time.monotonic()
    for step in range(args.steps):
        indices = torch.randint(len(train[0]), (args.batch,), generator=generator)
        obs, rgb, targets = train[0][indices], train[1][indices], train[2][indices]
        gain = .7 + .6 * torch.rand(args.batch, 3, 1, 1, generator=generator)
        offset = (torch.rand(args.batch, 1, 1, 1, generator=generator) - .5) * .08
        rgb = (rgb * gain + offset).clamp(0, 1)
        model.train()
        logits = model(obs, rgb)
        loss = loss_fn(logits.reshape(-1, 3), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        for group in optimizer.param_groups:
            group["lr"] = .0001 + .0009 * (1 + math.cos(math.pi * step / args.steps)) / 2
        optimizer.step()
        if step == 0 or (step + 1) % 200 == 0:
            row = {"step": step + 1, "batch_loss": float(loss.detach()), "seconds": time.monotonic() - start_time}
            history.append(row)
            print(json.dumps(row), flush=True)
    model.eval()
    validation, scores = metrics(model, val)
    np.savez_compressed(args.output / "validation_predictions.npz", logits=scores, labels=val[2].numpy())
    checkpoint = args.output / "perception.pt"
    torch.save({"model": model.state_dict(), "seed": args.seed, "steps": args.steps,
                "data": str(args.data.resolve())}, checkpoint)
    report = {"scope": "perception development only; not a physical exploration result", "seed": args.seed,
              "steps": args.steps, "batch": args.batch, "parameters": sum(p.numel() for p in model.parameters()),
              "training_seconds": time.monotonic() - start_time, "history": history, "validation": validation,
              "train_sha256": hashlib.sha256((args.data / "train.npz").read_bytes()).hexdigest(),
              "validation_sha256": hashlib.sha256((args.data / "validation.npz").read_bytes()).hexdigest(),
              "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    if args.extra_train:
        report["extra_training_data"] = [{"path": str(path.resolve()), "stride": args.extra_stride,
                                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                         for path in args.extra_train]
    if args.extra_evaluation:
        extra, extra_scores = metrics(model, load(args.extra_evaluation))
        report["extra_evaluation"] = {"path": str(args.extra_evaluation.resolve()), **extra}
        np.savez_compressed(args.output / "extra_predictions.npz", logits=extra_scores)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
