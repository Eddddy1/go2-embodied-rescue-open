# SPDX-License-Identifier: Apache-2.0
"""Train and export a small, standard-operator RGB64 football detector."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F


class FootballDetector(nn.Module):
    grid_size = 16
    offset_scale = 1.
    center_weight = 20.
    center_sigma = .62

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(40, 48, 3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 40, 3, padding=1), nn.ReLU(),
        )
        self.center = nn.Conv2d(40, 1, 1)
        self.box_heads = nn.ModuleList(nn.Conv2d(40, 1, 1) for _ in range(4))
        nn.init.constant_(self.center.bias, -3.)
        for head in self.box_heads[2:]:
            nn.init.constant_(head.bias, -2.)
        indices = (torch.arange(self.grid_size, dtype=torch.float32) + .5) / self.grid_size
        gy, gx = torch.meshgrid(indices, indices, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(-1, 1))
        self.register_buffer("grid_y", gy.reshape(-1, 1))
        self.register_buffer("sum_cells", torch.ones((self.grid_size ** 2, 1)))

    def fields(self, obs):
        features = self.features(obs)
        return self.center(features), [torch.sigmoid(head(features)).flatten(1) for head in self.box_heads]

    def decode(self, center_logits, boxes):
        score = torch.sigmoid(center_logits)
        confidence = F.max_pool2d(score, self.grid_size).flatten(1)
        score = score.flatten(1)
        weights = score * score
        weights = weights * weights
        weights = weights * weights
        total = weights @ self.sum_cells + 1e-12
        offset_x, offset_y, width, height = boxes
        x = (weights @ self.grid_x + ((weights * (offset_x - .5)) @ self.sum_cells) / self.grid_size) / total
        y = (weights @ self.grid_y + ((weights * (offset_y - .5)) @ self.sum_cells) / self.grid_size) / total
        rx = .5 * ((weights * width) @ self.sum_cells) / total
        ry = .5 * ((weights * height) @ self.sum_cells) / total
        return torch.cat((confidence, torch.clamp(x - rx, 0, 1), torch.clamp(y - ry, 0, 1),
                          torch.clamp(x + rx, 0, 1), torch.clamp(y + ry, 0, 1)), dim=1)

    def forward(self, obs):
        return self.decode(*self.fields(obs))


class DenseFootballDetector(FootballDetector):
    """Sample small objects at two pixel intervals and decode one local peak."""

    grid_size = 32
    offset_scale = 2.
    center_weight = 44.
    center_sigma = .80

    def __init__(self):
        super().__init__()
        self.features[4].stride = (1, 1)
        for index in (6, 8, 10):
            self.features[index].dilation = (2, 2)
            self.features[index].padding = (2, 2)

    def decode(self, center_logits, boxes):
        score = torch.sigmoid(center_logits)
        peak = F.max_pool2d(score, self.grid_size)
        present_peak = torch.clamp(1. + 1024. * (score - peak), 0., 1.)
        vicinity = F.max_pool2d(present_peak, 5, stride=1, padding=2).flatten(1)
        flattened = score.flatten(1)
        weight = flattened * flattened
        weight = weight * weight
        weight = weight * weight * vicinity
        mass = weight @ self.sum_cells + 1e-12
        offset_x, offset_y, width, height = boxes
        offset_factor = self.offset_scale / self.grid_size
        x = (weight @ self.grid_x + offset_factor * ((weight*(offset_x-.5)) @ self.sum_cells)) / mass
        y = (weight @ self.grid_y + offset_factor * ((weight*(offset_y-.5)) @ self.sum_cells)) / mass
        rx = .5 * ((weight * width) @ self.sum_cells) / mass
        ry = .5 * ((weight * height) @ self.sum_cells) / mass
        return torch.cat((peak.flatten(1), torch.clamp(x-rx, 0, 1), torch.clamp(y-ry, 0, 1),
                          torch.clamp(x+rx, 0, 1), torch.clamp(y+ry, 0, 1)), dim=1)


def load_split(path, device):
    with np.load(path, allow_pickle=False) as data:
        rgb = torch.from_numpy(data["rgb"]).to(device)
        labels = torch.from_numpy(data["target"]).to(device)
        scene = data["scene"].copy()
    return rgb, labels, scene


def train_loss(model, rgb, target, *, decode_boxes, hard_max_weight=0., relative_box_weight=0.):
    target = target.float()
    center_logits, boxes = model.fields(rgb)
    visible = target[:, 0]
    cx = (target[:, 1] + target[:, 3]) * .5
    cy = (target[:, 2] + target[:, 4]) * .5
    width, height = target[:, 3] - target[:, 1], target[:, 4] - target[:, 2]
    gx, gy = model.grid_x[:, 0], model.grid_y[:, 0]
    ix = torch.clamp(torch.floor(cx * model.grid_size).long(), 0, model.grid_size - 1)
    iy = torch.clamp(torch.floor(cy * model.grid_size).long(), 0, model.grid_size - 1)
    cell = iy * model.grid_size + ix
    positions = torch.arange(len(target), device=target.device)
    dx = (gx[None, :] - gx[cell, None]) * model.grid_size
    dy = (gy[None, :] - gy[cell, None]) * model.grid_size
    heat_target = torch.exp(-.5 * (dx.square() + dy.square()) / model.center_sigma ** 2) * visible[:, None]
    heat_loss = F.binary_cross_entropy_with_logits(center_logits.flatten(1), heat_target, reduction="none")
    heat_loss = ((1 + model.center_weight * heat_target) * heat_loss).mean()
    estimate = torch.stack([part[positions, cell] for part in boxes], dim=1)
    cell_to_offset = model.grid_size / model.offset_scale
    desired = torch.stack((.5 + (cx - gx[cell]) * cell_to_offset,
                           .5 + (cy - gy[cell]) * cell_to_offset, width, height), dim=1)
    box_loss = F.smooth_l1_loss(estimate, desired, reduction="none", beta=.055)
    box_loss = ((box_loss * visible[:, None]) * target.new_tensor([.35, .35, 2., 2.])).sum()
    box_loss = box_loss / (visible.sum() + 1e-6)
    loss = heat_loss + box_loss
    if hard_max_weight:
        logits = center_logits.flatten(1)
        negative = 1 - visible
        worst_background = F.softplus(logits.max(dim=1).values + .7)
        background_loss = (negative * worst_background).sum() / (negative.sum() + 1e-6)
        true_center = F.softplus(1. - logits[positions, cell])
        center_loss = (visible * true_center).sum() / (visible.sum() + 1e-6)
        loss = loss + hard_max_weight * (background_loss + .30 * center_loss)
    if decode_boxes:
        decoded = model.decode(center_logits, boxes)[:, 1:]
        error = F.smooth_l1_loss(decoded, target[:, 1:], reduction="none", beta=.025)
        loss = loss + .8 * (error * visible[:, None]).sum() / (visible.sum() + 1e-6)
        if relative_box_weight:
            dimensions = torch.stack((width, height, width, height), dim=1)
            normalized = (decoded - target[:, 1:]) / torch.clamp(dimensions, min=.028)
            relative = F.smooth_l1_loss(normalized, torch.zeros_like(normalized), reduction="none", beta=.15)
            loss = loss + relative_box_weight * (relative * visible[:, None]).sum() / (visible.sum() + 1e-6)
    return loss


def metrics(prediction, target, scene):
    a, b = prediction[:, 1:], target[:, 1:]
    intersection = np.maximum(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0).prod(axis=1)
    area_a, area_b = (a[:, 2:] - a[:, :2]).prod(axis=1), (b[:, 2:] - b[:, :2]).prod(axis=1)
    iou = intersection / np.maximum(area_a + area_b - intersection, 1e-9)
    valid = target[:, 0] > .5
    report = prediction[:, 0] >= .5
    hit = valid & report & (iou >= .5)
    false_alarm = report & ~hit
    missed = valid & ~hit

    def subset(mask):
        tp, fp, fn = [int(np.sum(value & mask)) for value in (hit, false_alarm, missed)]
        return {"frames": int(mask.sum()), "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}
    return {**subset(np.full(len(scene), True)), "independent_scene": subset(scene == 0), "course_scene": subset(scene == 1)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--contract", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=1200)
    cli.add_argument("--seed", type=int, default=23119)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--initialize", type=Path)
    cli.add_argument("--course-negatives", type=Path)
    cli.add_argument("--near-edge-data", type=Path)
    cli.add_argument("--learning-rate", type=float, default=.0015)
    cli.add_argument("--hard-max-weight", type=float, default=0.)
    cli.add_argument("--relative-box-weight", type=float, default=0.)
    cli.add_argument("--freeze-first-convolutions", type=int, default=0)
    cli.add_argument("--dense", action="store_true")
    args = cli.parse_args()
    if args.steps <= 0:
        cli.error("steps must be positive")
    if not 0 <= args.freeze_first_convolutions <= 6 or (args.freeze_first_convolutions and not args.initialize):
        cli.error("freezing requires pretrained weights and between one and six convolutional layers")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rgb, labels, _ = load_split(args.data / "train.npz", args.device)
    vrgb, vlabels, scene = load_split(args.data / "validation.npz", args.device)
    neg = None
    extra_validation = 0
    edge = None
    edge_validation = 0
    if args.near_edge_data:
        edge, edge_labels, _ = load_split(args.near_edge_data / "train.npz", args.device)
    if args.course_negatives:
        neg, neg_labels, _ = load_split(args.course_negatives / "train.npz", args.device)
        extra, extra_labels, extra_scene = load_split(args.course_negatives / "validation.npz", args.device)
        extra_validation = len(extra)
        vrgb = torch.cat((vrgb, extra))
        vlabels = torch.cat((vlabels, extra_labels))
        scene = np.concatenate((scene, extra_scene))
    if args.near_edge_data:
        near_val, near_labels, near_scene = load_split(args.near_edge_data / "validation.npz", args.device)
        edge_validation = len(near_val)
        vrgb = torch.cat((vrgb, near_val))
        vlabels = torch.cat((vlabels, near_labels))
        scene = np.concatenate((scene, near_scene))
    model = (DenseFootballDetector() if args.dense else FootballDetector()).to(args.device)
    if args.initialize:
        checkpoint = torch.load(args.initialize, map_location=args.device, weights_only=True)
        for name in ("grid_x", "grid_y", "sum_cells"):
            checkpoint[name] = getattr(model, name)
        model.load_state_dict(checkpoint)
    for layer in model.features[:2 * args.freeze_first_convolutions]:
        layer.requires_grad_(False)
    optimized = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(optimized, lr=args.learning_rate, weight_decay=.0004)
    start = time.monotonic()
    history, best = [], None
    best_score = -1.
    for step in range(1, args.steps + 1):
        negative_count = 14 if neg is not None else 0
        edge_count = 14 if edge is not None else 0
        ids = torch.randint(len(rgb), (64 - negative_count - edge_count,), device=args.device)
        images, target = rgb[ids], labels[ids]
        if neg is not None:
            hard = torch.randint(len(neg), (negative_count,), device=args.device)
            images = torch.cat((images, neg[hard]))
            target = torch.cat((target, neg_labels[hard]))
        if edge is not None:
            close = torch.randint(len(edge), (edge_count,), device=args.device)
            images = torch.cat((images, edge[close]))
            target = torch.cat((target, edge_labels[close]))
        loss = train_loss(model, images.float() / 255, target,
                          decode_boxes=step >= 150 or args.initialize is not None, hard_max_weight=args.hard_max_weight,
                          relative_box_weight=args.relative_box_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == int(.67 * args.steps):
            optimizer.param_groups[0]["lr"] *= .5
        if step == 1 or step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                prediction = np.concatenate([model(rows.float() / 255).cpu().numpy() for rows in vrgb.split(96)])
            result = {"step": step, "loss": float(loss.item()), **metrics(prediction, vlabels.cpu().numpy(), scene)}
            if extra_validation:
                finish = len(prediction) - edge_validation
                result["new_course_negative_fps"] = int(np.count_nonzero(prediction[finish - extra_validation:finish, 0] >= .5))
            if edge_validation:
                result["near_edge_validation"] = metrics(prediction[-edge_validation:],
                                                          vlabels[-edge_validation:].cpu().numpy(),
                                                          scene[-edge_validation:])
            score = min(result["precision"], result["recall"],
                        result["independent_scene"]["recall"], result["course_scene"]["recall"])
            if extra_validation:
                score -= (1.25 if args.hard_max_weight else .5) * result["new_course_negative_fps"] / extra_validation
            if edge_validation:
                score -= .15 * (1 - result["near_edge_validation"]["recall"])
            if score > best_score:
                best_score = score
                best = copy.deepcopy(model.state_dict())
                best_result = result
            history.append(result)
            print(json.dumps(result), flush=True)
    model.load_state_dict(best)
    model.cpu().eval()
    torch.save(model.state_dict(), args.output / "detector.pt")
    path = args.output / "detector.onnx"
    torch.onnx.export(model, torch.zeros((1, 3, 64, 64)), path, input_names=["obs"], output_names=["actions"],
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, opset_version=17, dynamo=False)
    graph = onnx.load(path)
    contract = json.loads(args.contract.read_text())
    entry = graph.metadata_props.add()
    entry.key = "go2_contract"
    entry.value = json.dumps(contract, separators=(",", ":"))
    onnx.save(graph, path)
    from sim.v9.export_corridor_agent import promote_tensor_constants
    promote_tensor_constants(path)
    report = {"seed": args.seed, "steps": args.steps, "batch": 64, "device": args.device,
              "optimizer": "AdamW", "lr": [args.learning_rate, args.learning_rate * .5], "weight_decay": .0004,
              "train_frames": len(rgb), "validation_frames": len(vrgb),
              "additional_course_negatives": len(neg) if neg is not None else 0,
              "additional_near_edge_frames": len(edge) if edge is not None else 0,
              "hard_max_weight": args.hard_max_weight,
              "relative_box_weight": args.relative_box_weight,
              "grid_size": model.grid_size,
              "frozen_first_convolutions": args.freeze_first_convolutions,
              "initialized_from": str(args.initialize.resolve()) if args.initialize else None,
              "seconds": time.monotonic() - start, "best": best_result, "history": history}
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
