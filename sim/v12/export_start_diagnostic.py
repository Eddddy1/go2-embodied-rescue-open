# SPDX-License-Identifier: Apache-2.0
"""Wrap a v1 Agent with a v2 start pulse for local lifecycle diagnostics.

The result deliberately never requests episode_end and cannot complete a v2
task. It is a development fixture, not a finished competition submission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


def _session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def _feeds(seed, probes):
    rng = np.random.default_rng(seed)
    for batch in (1, 2):
        for index in range(probes):
            obs = rng.normal(0, .15, (batch, 189)).astype(np.float32)
            obs[:, 5] = -1
            obs[:, 45:117] = rng.uniform(0, 1, (batch, 72))
            obs[:, 117:189] = rng.integers(0, 2, (batch, 72))
            rgb = rng.uniform(0, 1, (batch, 3, 64, 64)).astype(np.float32)
            state = rng.uniform(-2, 2, (batch, 32)).astype(np.float32)
            meta = np.tile(np.array([0, 0, 1, .8, 0, 0, 1, 1], np.float32), (batch, 1))
            if index == 0:
                obs.fill(0)
                rgb.fill(0)
                state.fill(0)
                meta.fill(0)
            yield {"obs": obs, "rgb": rgb, "state": state, "sensor_meta": meta}


def export_start_only(source_path, contract_path, output_path, *, seed=1201, probes=8):
    source_path, contract_path, output_path = map(Path, (source_path, contract_path, output_path))
    manifest_path = output_path.with_suffix(".manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("output or manifest already exists")
    if probes < 2:
        raise ValueError("at least two probes are required")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if not isinstance(contract, dict) or contract.get("id") != "go2-agent-v2":
        raise ValueError("a go2-agent-v2 contract is required")
    model = onnx.load(str(source_path))
    onnx.checker.check_model(model)
    if tuple(x.name for x in model.graph.input) != ("obs", "rgb", "state", "sensor_meta"):
        raise ValueError("unexpected source inputs")
    if tuple(x.name for x in model.graph.output) != ("actions", "next_state"):
        raise ValueError("source must have the two v1 outputs")
    metadata = {item.key: item.value for item in model.metadata_props}
    try:
        source_contract = json.loads(metadata["go2_contract"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("source lacks valid contract metadata") from exc
    if not isinstance(source_contract, dict) or source_contract.get("id") != "go2-agent-v1":
        raise ValueError("source must have go2-agent-v1 metadata")
    source_session = _session(str(source_path))
    cases = list(_feeds(seed, probes))
    source_outputs = []
    max_slot = 0.
    for feed in cases:
        action, state = source_session.run(None, feed)
        if (action.shape != (len(feed["obs"]), 12) or state.shape != (len(feed["obs"]), 32)
                or not np.isfinite(action).all() or not np.isfinite(state).all()):
            raise ValueError("source produced invalid control outputs")
        max_slot = max(max_slot, float(np.max(np.abs(state[:, 31]))))
        source_outputs.append((action, state))
    if max_slot > 1e-7:
        raise ValueError(f"source state slot 31 is not unused in probes (max {max_slot})")

    prefix = "v12_start_diagnostic/"
    used = {name for node in model.graph.node for name in (*node.input, *node.output)}
    used.update(value.name for value in (*model.graph.input, *model.graph.output, *model.graph.value_info))
    used.update(value.name for value in model.graph.initializer)
    if any(name.startswith(prefix) for name in used):
        raise ValueError("reserved ONNX name prefix already in use")
    for node in model.graph.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                if name == "next_state":
                    names[i] = prefix + "legacy_state"
    selector = np.zeros((32, 1), np.float32)
    selector[31, 0] = 1
    latch = np.zeros((1, 32), np.float32)
    latch[0, 31] = 1
    for name, value in (("selector", selector), ("latch", latch),
                        ("zero", np.array([0], np.float32)), ("one", np.array([1], np.float32))):
        model.graph.initializer.append(numpy_helper.from_array(value, prefix + name))
    model.graph.node.extend([
        helper.make_node("Gemm", ["state", prefix + "selector"], [prefix + "prior_latch"]),
        helper.make_node("Clip", [prefix + "prior_latch", prefix + "zero", prefix + "one"], [prefix + "bounded_latch"]),
        helper.make_node("Sub", [prefix + "one", prefix + "bounded_latch"], ["episode_start"]),
        helper.make_node("Mul", ["episode_start", prefix + "zero"], ["episode_end"]),
        helper.make_node("Add", [prefix + "legacy_state", prefix + "latch"], ["next_state"]),
    ])
    model.graph.output.extend([
        helper.make_tensor_value_info("episode_start", TensorProto.FLOAT, ["batch", 1]),
        helper.make_tensor_value_info("episode_end", TensorProto.FLOAT, ["batch", 1]),
    ])
    metadata["go2_contract"] = json.dumps(contract, separators=(",", ":"))
    metadata["diagnostic_status"] = "START_ONLY_END_ALWAYS_ZERO_NOT_FOR_SUBMISSION"
    helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    serialized = model.SerializeToString()
    wrapped_session = _session(serialized)
    max_action_diff = max_state_diff = 0.
    for feed, (old_action, old_state) in zip(cases, source_outputs):
        action, state, start, end = wrapped_session.run(None, feed)
        max_action_diff = max(max_action_diff, float(np.max(np.abs(action - old_action))))
        max_state_diff = max(max_state_diff, float(np.max(np.abs(state[:, :31] - old_state[:, :31]))))
        expected_start = 1 - np.clip(feed["state"][:, 31:32], 0, 1)
        if (not np.allclose(start, expected_start, atol=1e-7, rtol=0)
                or np.any(end != 0) or not np.allclose(state[:, 31], 1, atol=1e-7, rtol=0)):
            raise ValueError("wrapped lifecycle outputs differ from the diagnostic specification")
    if max_action_diff > 1e-6 or max_state_diff > 1e-6:
        raise ValueError("wrapped model changed the source controls or recurrent state")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as stream:
        stream.write(serialized)
    report = {"status": "DIAGNOSTIC_START_ONLY_END_ALWAYS_ZERO_NOT_FOR_SUBMISSION",
              "source": str(source_path.resolve()), "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
              "model": str(output_path.resolve()), "sha256": hashlib.sha256(serialized).hexdigest(),
              "contract_id": contract["id"], "nodes": len(model.graph.node), "state_slot": 31,
              "probe_seed": seed, "probes_per_batch": probes, "max_source_slot31_abs": max_slot,
              "max_action_abs_diff": max_action_diff, "max_state_prefix_abs_diff": max_state_diff,
              "start": "one pulse from zero state, then zero while the latch is retained",
              "end": "always zero; finish recognition and reset-loop handling are not implemented"}
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--probes", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(export_start_only(args.source, args.contract, args.output, seed=args.seed, probes=args.probes), indent=2))


if __name__ == "__main__":
    main()
