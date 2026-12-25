# SPDX-License-Identifier: Apache-2.0
"""CPU ONNX runner for the documented go2-agent-v2 tensor interface."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np


@dataclass(frozen=True)
class AgentOutput:
    action: np.ndarray
    episode_start: float
    episode_end: float


class V12AgentWorker:
    def __init__(self, model_path, *, memory_enabled=True):
        import onnxruntime as ort

        self.model_path = Path(model_path).resolve()
        self.memory_enabled = bool(memory_enabled)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs = {"obs": (189,), "rgb": (3, 64, 64), "state": (32,), "sensor_meta": (8,)}
        outputs = {"actions": (12,), "next_state": (32,), "episode_start": (1,), "episode_end": (1,)}
        for actual, expected in ((self.session.get_inputs(), inputs), (self.session.get_outputs(), outputs)):
            if tuple(item.name for item in actual) != tuple(expected):
                raise ValueError(f"unexpected Agent tensor order: {tuple(item.name for item in actual)}")
            for item in actual:
                if (item.type != "tensor(float)" or len(item.shape) != len(expected[item.name]) + 1
                        or isinstance(item.shape[0], int) or tuple(item.shape[1:]) != expected[item.name]):
                    raise ValueError(f"unexpected Agent tensor type or shape: {item.name}")
        try:
            contract = json.loads(self.session.get_modelmeta().custom_metadata_map["go2_contract"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("Agent lacks valid contract metadata") from exc
        if not isinstance(contract, dict) or contract.get("id") != "go2-agent-v2":
            raise ValueError("go2-agent-v2 contract metadata is required")
        self.metadata = {"policy": "v12_agent_onnx", "path": str(self.model_path),
                         "sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
                         "size_bytes": self.model_path.stat().st_size, "memory_enabled": self.memory_enabled,
                         "contract_id": contract["id"], "onnxruntime": ort.__version__}
        self.times_ms = []
        self.reset()

    def reset(self):
        self.state = np.zeros((1, 32), dtype=np.float32)

    def request(self, obs, rgb, sensor_meta):
        obs, rgb, sensor_meta = (np.asarray(value, dtype=np.float32) for value in (obs, rgb, sensor_meta))
        if obs.shape != (1, 189) or rgb.shape != (1, 3, 64, 64) or sensor_meta.shape != (1, 8):
            raise ValueError("Agent inputs have unexpected shapes")
        if not all(np.isfinite(value).all() for value in (obs, rgb, sensor_meta)):
            raise ValueError("Agent inputs must be finite")
        begin = time.perf_counter()
        action, next_state, start, end = self.session.run(
            None, {"obs": obs, "rgb": rgb, "state": self.state, "sensor_meta": sensor_meta})
        self.times_ms.append((time.perf_counter() - begin) * 1000.0)
        values = tuple(np.asarray(value, dtype=np.float32) for value in (action, next_state, start, end))
        if tuple(value.shape for value in values) != ((1, 12), (1, 32), (1, 1), (1, 1)):
            raise ValueError("Agent outputs have unexpected shapes")
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError("Agent outputs must be finite")
        action, next_state, start, end = values
        if not (0 <= start[0, 0] <= 1 and 0 <= end[0, 0] <= 1):
            raise ValueError("episode signals must be in [0, 1]")
        self.state = (np.clip(next_state, -100, 100).astype(np.float32, copy=True)
                      if self.memory_enabled else np.zeros((1, 32), dtype=np.float32))
        return AgentOutput(np.clip(action[0], -1, 1), float(start[0, 0]), float(end[0, 0]))

    def timing_summary(self):
        values = np.asarray(self.times_ms, dtype=float)
        if not len(values):
            return {"count": 0}
        return {"count": len(values), "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)), "max_ms": float(values.max())}

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
