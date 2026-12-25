# SPDX-License-Identifier: Apache-2.0
"""Train and export a standard-operator 32-state Agent from v9 segments."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn


class StandardAgent(nn.Module):
    def __init__(self, hidden=31, width=128):
        super().__init__()
        self.input_state = nn.Linear(189, hidden, bias=True)
        self.state_state = nn.Linear(32, hidden, bias=False)
        self.actor = nn.Sequential(
            nn.Linear(189 + hidden, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, 12),
            nn.Tanh(),
        )
        self.register_buffer("rgb_zero_weight", torch.zeros((3, 1)))
        self.register_buffer("meta_zero_weight", torch.zeros((8, 1)))
        keep_time = torch.zeros((32, 32))
        keep_time[0, 0] = 1.0
        self.register_buffer("keep_time", keep_time)
        time_increment = torch.zeros((8, 32))
        time_increment[6, 0] = 1e-4
        self.register_buffer("time_increment", time_increment)
        pad_hidden = torch.zeros((hidden, 32))
        for index in range(hidden):
            pad_hidden[index, index + 1] = 1.0
        self.register_buffer("pad_hidden", pad_hidden)

    def policy_step(self, obs, state, sensor_meta):
        hidden = torch.tanh(
            self.input_state(obs)
            + self.state_state(state)
        )
        actions = self.actor(torch.cat((obs, hidden), dim=1))
        next_state = (
            state @ self.keep_time
            + sensor_meta @ self.time_increment
            + hidden @ self.pad_hidden
        )
        return actions, next_state

    def forward(self, obs, rgb, state, sensor_meta):
        actions, next_state = self.policy_step(obs, state, sensor_meta)
        unused_zero = (
            torch.mean(rgb, dim=(2, 3)) @ self.rgb_zero_weight
            + sensor_meta @ self.meta_zero_weight
        )
        actions = actions + unused_zero
        return actions, next_state


def load_segments(path):
    data = np.load(path, allow_pickle=False)
    observations = data["observations"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    segment_ids = data["segment_ids"].astype(np.int16)
    successes = data["successes"].astype(bool)
    segments = {}
    for segment, success in enumerate(successes):
        if not success:
            continue
        mask = segment_ids == segment
        if mask.any():
            segments[segment] = (
                torch.from_numpy(observations[mask]),
                torch.from_numpy(actions[mask]),
            )
    return segments


def sequence_loss(model, obs, target):
    state = torch.zeros((1, 32), dtype=torch.float32)
    rgb = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    meta = torch.zeros((1, 8), dtype=torch.float32)
    meta[0, 6] = 1.0
    meta[0, 7] = 1.0
    predictions = []
    for index in range(len(obs)):
        action, state = model(obs[index:index + 1], rgb, state, meta)
        predictions.append(action)
        if (index + 1) % 64 == 0:
            state = state.detach()
    prediction = torch.cat(predictions, dim=0)
    error = prediction - target
    return torch.mean(error.square()) + .1 * torch.mean(torch.abs(error))


def export_agent(model, contract_path, onnx_path):
    import onnx

    examples = (torch.zeros((1, 189)), torch.zeros((1, 3, 64, 64)),
                torch.zeros((1, 32)), torch.zeros((1, 8)))
    inputs = ("obs", "rgb", "state", "sensor_meta")
    outputs = ("actions", "next_state")
    torch.onnx.export(
        model, examples, onnx_path,
        input_names=list(inputs), output_names=list(outputs),
        dynamic_axes={name: {0: "batch"} for name in (*inputs, *outputs)},
        opset_version=17, dynamo=False,
    )
    proto = onnx.load(str(onnx_path))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    entry = proto.metadata_props.add()
    entry.key = "go2_contract"
    entry.value = json.dumps(contract, separators=(",", ":"))
    onnx.save(proto, onnx_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--train-all", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    segments = load_segments(args.data)
    if not segments:
        raise ValueError("no successful segments")
    validation = set() if args.train_all else {segment for segment in segments if segment % 5 == 0}
    train = [segment for segment in segments if segment not in validation]
    if not validation or not train:
        if args.train_all:
            train = list(segments)
        else:
            validation = {next(iter(segments))}
            train = [segment for segment in segments if segment not in validation]
    model = StandardAgent()
    if args.initialize is not None:
        checkpoint = torch.load(args.initialize, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        segment = train[(step - 1) % len(train)]
        obs, target = segments[segment]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = sequence_loss(model, obs, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                train_losses = [float(sequence_loss(model, *segments[i])) for i in train]
                val_losses = ([float(sequence_loss(model, *segments[i])) for i in validation]
                              if validation else [float("nan")])
            row = {
                "step": step,
                "batch_loss": float(loss),
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": float(np.mean(val_losses)) if validation else None,
                "elapsed_s": time.monotonic() - start,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
    model.eval()
    onnx_path = args.output / "agent_candidate.onnx"
    export_agent(model, args.contract, onnx_path)
    checkpoint = args.output / "agent_candidate.pt"
    torch.save({
        "model": model.state_dict(),
        "seed": args.seed,
        "data": str(args.data.resolve()),
    }, checkpoint)
    report = {
        "schema": "go2-v9-standard-agent-training/1",
        "status": "CANDIDATE_NOT_SUBMISSION",
        "seed": args.seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "threads": args.threads,
        "successful_segments": sorted(segments),
        "train_segments": train,
        "validation_segments": sorted(validation),
        "frames": int(sum(len(value[0]) for value in segments.values())),
        "history": history,
        "onnx": str(onnx_path.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "scope": "offline segment imitation; full continuous task not established",
    }
    (args.output / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
