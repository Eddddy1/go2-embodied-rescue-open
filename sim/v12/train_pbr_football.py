# SPDX-License-Identifier: Apache-2.0
"""One bounded PBR-domain fine tune of the existing single-box detector."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnx
import torch

from sim.v9.train_football_detector import DenseFootballDetector, train_loss


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_predictions(pred, boxes):
    presence = boxes[:, :, 0] > .5
    truth = boxes[:, :, 1:]
    pred_box = pred[:, None, 1:]
    intersection = np.maximum(np.minimum(pred_box[:, :, 2:], truth[:, :, 2:]) -
                              np.maximum(pred_box[:, :, :2], truth[:, :, :2]), 0).prod(axis=2)
    area_p = np.maximum(pred_box[:, :, 2:] - pred_box[:, :, :2], 0).prod(axis=2)
    area_t = np.maximum(truth[:, :, 2:] - truth[:, :, :2], 0).prod(axis=2)
    overlaps = np.where(presence, intersection / np.maximum(area_p + area_t - intersection, 1e-9), 0)
    matched = (pred[:, 0] >= .5) & (overlaps.max(axis=1) >= .5)
    visible = presence.any(axis=1)
    predicted = pred[:, 0] >= .5
    tp = int(matched.sum())
    fp = int((predicted & ~matched).sum())
    fn = int((visible & ~matched).sum())
    return {"tp_frames": tp, "fp_frames": fp, "fn_frames": fn,
            "visible_frames": int(visible.sum()), "visible_targets": int(presence.sum()),
            "precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--initialize", type=Path, required=True)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=27112711)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--learning-rate", type=float, default=.00025)
    p.add_argument("--decay-at", type=int, default=400)
    p.add_argument("--tiny-fraction", type=float, default=0., help="fraction of positive samples drawn from targets under 4 RGB64 pixels")
    p.add_argument("--monitor-data", type=Path, help="in-sample diagnostic screen, never used for checkpoint selection")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument('--box-head-only',action='store_true',help='freeze all feature/objectness weights; update the four existing box readouts only')
    p.add_argument('--width-multiplier',type=int,default=1,help='full-network channel expansion; requires a matching initialization checkpoint')
    p.add_argument('--training-channel-dropout',type=float,default=.05)
    a = p.parse_args()
    if a.steps <= 0 or a.batch < 2 or a.learning_rate <= 0 or a.decay_at <= 0 or not 0 <= a.tiny_fraction <= 1:
        p.error("invalid steps or batch size")
    if a.width_multiplier<1 or not 0<=a.training_channel_dropout<1:p.error('invalid expansion or dropout')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rng = np.random.default_rng(a.seed)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with np.load(a.data / "train.npz", allow_pickle=False) as f:
        train_x = torch.from_numpy(f["rgb"].copy()).to(a.device)
        train_y = torch.from_numpy(f["target"].copy()).to(a.device)
    with np.load(a.data / "validation.npz", allow_pickle=False) as f:
        val_x = torch.from_numpy(f["rgb"].copy()).to(a.device)
        val_boxes = f["boxes_evaluator_only"].copy()
    monitor_x=monitor_boxes=None
    if a.monitor_data:
        with np.load(a.monitor_data,allow_pickle=False) as f:
            monitor_x=torch.from_numpy(f["rgb"].copy()).to(a.device)
            monitor_boxes=f["boxes_evaluator_only"].copy()
    def unit(x):
        return x.float()/255 if x.dtype==torch.uint8 else x.float()
    positive = torch.where(train_y[:, 0] > .5)[0]
    negative = torch.where(train_y[:, 0] <= .5)[0]
    short=torch.minimum(train_y[:,3]-train_y[:,1],train_y[:,4]-train_y[:,2])*64
    tiny_positive=torch.where((train_y[:,0]>.5)&(short<4))[0]
    if not len(positive) or not len(negative):
        raise ValueError("training data requires visible and negative frames")
    if a.tiny_fraction and not len(tiny_positive):
        raise ValueError("tiny sampling requested but no tiny positives exist")
    if a.width_multiplier==1:model=DenseFootballDetector()
    else:
        from sim.v12.wide_dense_detector import WideDenseFootballDetector
        model=WideDenseFootballDetector(a.width_multiplier,dropout=a.training_channel_dropout)
    model=model.to(a.device)
    model.load_state_dict(torch.load(a.initialize, map_location=a.device, weights_only=True))
    frozen_reference={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('box_heads.')}
    if a.box_head_only:
        model.requires_grad_(False);model.box_heads.requires_grad_(True)
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=a.learning_rate, weight_decay=.0004)
    steps = sorted(set([0, min(100, a.steps), min(200, a.steps), min(400, a.steps), a.steps]))
    history, best, best_rank, best_step = [], None, None, None
    started = time.monotonic()

    def validate(step, last_loss):
        nonlocal best, best_rank, best_step
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([model(unit(x)).cpu().numpy() for x in val_x.split(64)])
        result = {"step": step, "loss": last_loss, "elapsed_s": round(time.monotonic() - started, 3),
                  **score_predictions(pred, val_boxes)}
        if monitor_x is not None:
            with torch.no_grad():
                mp=np.concatenate([model(unit(x)).cpu().numpy() for x in monitor_x.split(64)])
            tiny=((monitor_boxes[:,:,0]>.5)&(np.minimum(monitor_boxes[:,:,3]-monitor_boxes[:,:,1],
                                                      monitor_boxes[:,:,4]-monitor_boxes[:,:,2])*64<4)).any(1)
            result["in_sample_monitor"]=score_predictions(mp,monitor_boxes)
            result["in_sample_tiny"]=score_predictions(mp[tiny],monitor_boxes[tiny]) if tiny.any() else None
        # Select only on predeclared P/R objective; never use the sealed test.
        rank = (min(result["precision"], result["recall"]), result["tp_frames"], result["precision"])
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(state, a.output / f"step_{step:04}.pt")
        if best_rank is None or rank > best_rank:
            best_rank, best, best_step = rank, copy.deepcopy(state), step
        history.append(result)
        print(json.dumps(result), flush=True)

    validate(0, None)
    last_loss = None
    for step in range(1, a.steps + 1):
        model.train()
        n_pos = a.batch // 2
        n_tiny=round(n_pos*a.tiny_fraction)
        pos_ids=torch.cat((tiny_positive[torch.randint(len(tiny_positive),(n_tiny,),device=a.device)],
                           positive[torch.randint(len(positive),(n_pos-n_tiny,),device=a.device)]))
        ids = torch.cat((pos_ids,
                         negative[torch.randint(len(negative), (a.batch - n_pos,), device=a.device)]))
        batch = unit(train_x[ids])
        labels = train_y[ids].clone()
        flip = torch.rand(len(ids), device=a.device) < .5
        if flip.any():
            batch[flip] = batch[flip].flip(-1)
            left, right = labels[flip, 1].clone(), labels[flip, 3].clone()
            labels[flip, 1], labels[flip, 3] = 1 - right, 1 - left
        gain = .9 + .2 * torch.rand(len(ids), 3, 1, 1, device=a.device)
        offset = (torch.rand(len(ids), 1, 1, 1, device=a.device) - .5) * .05
        batch = (batch * gain + offset).clamp(0, 1)
        loss = train_loss(model, batch, labels, decode_boxes=True, hard_max_weight=.15, relative_box_weight=.1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step == a.decay_at:
            optimizer.param_groups[0]["lr"] = a.learning_rate * .5
        last_loss = float(loss.detach())
        if step in steps:
            validate(step, last_loss)
    model.load_state_dict(best)
    frozen_exact=all(torch.equal(v.detach().cpu(),frozen_reference[k]) for k,v in model.state_dict().items() if k in frozen_reference)
    if a.box_head_only and not frozen_exact:raise AssertionError('frozen feature/objectness tensors changed')
    model.cpu().eval()
    torch.save(best, a.output / "detector.pt")
    onnx_path = a.output / "detector.onnx"
    torch.onnx.export(model, torch.zeros((1, 3, 64, 64)), onnx_path, input_names=["obs"],
                      output_names=["actions"], dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
                      opset_version=17, dynamo=False)
    graph = onnx.load(onnx_path)
    entry = graph.metadata_props.add()
    entry.key = "go2_contract"
    entry.value = json.dumps(json.loads(a.contract.read_text()), separators=(",", ":"))
    onnx.save(graph, onnx_path)
    from sim.v9.export_corridor_agent import promote_tensor_constants
    promote_tensor_constants(onnx_path)
    report = {"scope": "single bounded development fine tune; selected on static PBR validation data, sealed test untouched",
              "seed": a.seed, "steps": a.steps, "batch": a.batch, "device": a.device,
              'box_head_only':a.box_head_only,'trainable_parameters':sum(v.numel() for v in model.parameters() if v.requires_grad),
              'width_multiplier':a.width_multiplier,'training_channel_dropout':a.training_channel_dropout if a.width_multiplier>1 else 0.,
              'frozen_feature_and_confidence_tensors_exact':frozen_exact if a.box_head_only else None,'precision':'FP32, TF32 disabled',
              "device_name": torch.cuda.get_device_name(0) if a.device == "cuda" else "CPU",
              "torch": torch.__version__, "optimizer": "AdamW", "initial_lr": a.learning_rate,
              "decay_at_step": a.decay_at if a.decay_at <= a.steps else None,
              "lr_after_decay": a.learning_rate * .5 if a.decay_at <= a.steps else a.learning_rate,
              "weight_decay": .0004, "gradient_clip_norm": 2.,
              "sampling": "half visible and half negative", "augmentations": "50% horizontal flip, per-channel gain 0.9-1.1, offset -0.025 to 0.025",
              "tiny_positive_fraction":a.tiny_fraction,"tiny_positive_pool":len(tiny_positive),
              "monitor_data":str(a.monitor_data.resolve()) if a.monitor_data else None,
              "monitor_sha256":digest(a.monitor_data) if a.monitor_data else None,
              "monitor_scope":"in-sample only, excluded from checkpoint selection" if a.monitor_data else None,
              "loss": "existing dense heatmap and box loss, hard_max=0.15, relative_box=0.1",
              "train_frames": len(train_x), "validation_frames": len(val_x),
              "train_sha256": digest(a.data / "train.npz"), "validation_sha256": digest(a.data / "validation.npz"),
              "initialized_from": str(a.initialize.resolve()), "initialize_sha256": digest(a.initialize),
              "selected_step": best_step, "selection": "maximize min(frame precision, frame recall) on validation; tie-break matched frames then precision",
              "history": history, "training_seconds": round(time.monotonic() - started, 3),
              "detector_onnx_sha256": digest(onnx_path)}
    (a.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_step": best_step, "sha256": report["detector_onnx_sha256"],
                      "training_seconds": report["training_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
