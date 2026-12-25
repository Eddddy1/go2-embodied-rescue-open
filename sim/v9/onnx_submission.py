# SPDX-License-Identifier: Apache-2.0
"""Strict local checker for the Go2 v1.0.05 reference loader rules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort


MAX_FILE_BYTES = 104_857_600
MAX_NODES = 256
MAX_TENSOR_ELEMENTS = 1_000_000
MAX_TOTAL_ELEMENTS = 2_000_000
MAX_ACTIVATION_ELEMENTS = 2_000_000
MAX_TOTAL_ACTIVATIONS = 8_000_000
MAX_DIMENSION = 4096
ALLOWED_OPS = {
    "Gemm", "MatMul", "Add", "Sub", "Mul", "Div", "Elu", "Relu", "Tanh",
    "Clip", "Identity", "Constant", "Conv", "GlobalAveragePool", "Flatten",
    "AveragePool", "MaxPool", "ReduceMean", "Concat", "Sigmoid",
}


def _dtype(value):
    names = {
        TensorProto.FLOAT: np.float32,
        TensorProto.DOUBLE: np.float64,
        TensorProto.FLOAT16: np.float16,
    }
    return names.get(value)


def _contains_subgraph(node):
    return any(attribute.type == onnx.AttributeProto.GRAPH or
               attribute.type == onnx.AttributeProto.GRAPHS for attribute in node.attribute)


def _known_elements(shape):
    total = 1
    for index, dimension in enumerate(shape):
        if isinstance(dimension, int):
            if dimension > MAX_DIMENSION:
                raise ValueError(f"dimension {dimension} exceeds {MAX_DIMENSION}")
            total *= dimension
        elif index == 0:
            continue
        else:
            return None
    return total


def audit_submission_model(model_path, role, contract_path):
    model_path = Path(model_path).resolve()
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    errors = []
    result = {
        "schema": "go2-v9-submission-audit/1",
        "role": role,
        "model": str(model_path),
        "contract": str(Path(contract_path).resolve()),
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "size_bytes": model_path.stat().st_size,
        "errors": errors,
        "checks": {},
        "submission_ready": False,
        "scope": "local reference-loader compatibility; not platform acceptance",
    }
    if model_path.suffix.lower() != ".onnx" or not model_path.is_file():
        raise ValueError("existing .onnx model required")
    if result["size_bytes"] >= MAX_FILE_BYTES:
        errors.append("file must be strictly smaller than 100 MiB")
    try:
        proto = onnx.load(str(model_path), load_external_data=False)
        onnx.checker.check_model(proto)
        result["checks"]["onnx_checker"] = True
    except Exception as exc:
        result["checks"]["onnx_checker"] = False
        errors.append(f"ONNX checker: {type(exc).__name__}: {exc}")
        return result
    metadata = {item.key: item.value for item in proto.metadata_props}
    try:
        encoded_contract = json.loads(metadata["go2_contract"])
        if encoded_contract != contract:
            errors.append("go2_contract metadata does not exactly match task contract")
        result["checks"]["contract_metadata"] = encoded_contract == contract
    except Exception as exc:
        errors.append(f"go2_contract metadata invalid: {type(exc).__name__}: {exc}")
        result["checks"]["contract_metadata"] = False
    graph = proto.graph
    result["node_count"] = len(graph.node)
    if len(graph.node) > MAX_NODES:
        errors.append(f"graph has {len(graph.node)} nodes; limit is {MAX_NODES}")
    unsupported = sorted({node.op_type for node in graph.node} - ALLOWED_OPS)
    if unsupported:
        errors.append(f"unsupported operators: {unsupported}")
    if any(node.domain not in ("", "ai.onnx") for node in graph.node):
        errors.append("custom operator domains are not allowed")
    if any(_contains_subgraph(node) for node in graph.node):
        errors.append("graph attributes and subgraphs are not allowed")
    if len(proto.functions):
        errors.append("local ONNX functions are not allowed")
    if any(tensor.data_location == TensorProto.EXTERNAL for tensor in proto.graph.initializer):
        errors.append("external tensor data is not allowed")
    tensor_count = 0
    total_elements = 0
    for tensor in graph.initializer:
        array = numpy_helper.to_array(tensor)
        if array.size > MAX_TENSOR_ELEMENTS:
            errors.append(f"initializer {tensor.name} exceeds tensor element limit")
        total_elements += int(array.size)
        tensor_count += int(array.size)
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            errors.append(f"initializer {tensor.name} contains non-finite values")
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.TENSOR:
                array = numpy_helper.to_array(attribute.t)
                if array.size > MAX_TENSOR_ELEMENTS:
                    errors.append(f"constant {node.name} exceeds tensor element limit")
                total_elements += int(array.size)
                tensor_count += int(array.size)
                if array.dtype.kind == "f" and not np.isfinite(array).all():
                    errors.append(f"constant {node.name} contains non-finite values")
    if total_elements > MAX_TOTAL_ELEMENTS:
        errors.append(f"initializer/constant elements {total_elements} exceed {MAX_TOTAL_ELEMENTS}")
    result["tensor_elements"] = total_elements
    try:
        inferred = onnx.shape_inference.infer_shapes(proto, strict_mode=True)
        activation_total = 0
        activation_count = 0
        for value in list(inferred.graph.value_info):
            shape = [dimension.dim_value if dimension.HasField("dim_value") else None
                     for dimension in value.type.tensor_type.shape.dim]
            elements = _known_elements(shape)
            if elements is None:
                continue
            if elements > MAX_ACTIVATION_ELEMENTS:
                errors.append(f"activation {value.name} exceeds element limit")
            activation_total += elements
            activation_count += elements
        if activation_total > MAX_TOTAL_ACTIVATIONS:
            errors.append(f"activation elements {activation_total} exceed {MAX_TOTAL_ACTIVATIONS}")
        result["activation_elements_known"] = activation_total
        result["checks"]["shape_inference"] = True
    except Exception as exc:
        result["checks"]["shape_inference"] = False
        errors.append(f"strict shape inference: {type(exc).__name__}: {exc}")
    try:
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        input_spec = contract["inputs"]
        output_spec = contract["outputs"]
        actual_inputs = session.get_inputs()
        actual_outputs = session.get_outputs()
        if tuple(item.name for item in actual_inputs) != tuple(input_spec):
            errors.append("Agent input order differs from contract")
        if tuple(item.name for item in actual_outputs) != tuple(output_spec):
            errors.append("output order differs from contract")
        for item in actual_inputs + actual_outputs:
            if item.type != "tensor(float)":
                errors.append(f"{item.name} is not float32")
            if not isinstance(item.shape, list) or len(item.shape) < 2:
                errors.append(f"{item.name} has invalid rank")
                continue
            if isinstance(item.shape[0], int):
                errors.append(f"{item.name} batch dimension is not dynamic")
            expected = list(input_spec.get(item.name, output_spec.get(item.name, [])))
            actual_tail = item.shape[1:]
            if actual_tail != expected and not (
                role == "detector" and item.name == "actions" and
                len(actual_tail) == 1 and actual_tail[0] == 5
            ):
                errors.append(f"{item.name} shape {actual_tail} differs from {expected}")
        feed = {}
        for item in actual_inputs:
            shape = [2 if index == 0 else int(dimension)
                     for index, dimension in enumerate(item.shape)]
            feed[item.name] = np.zeros(shape, dtype=np.float32)
        outputs = session.run(None, feed)
        for item, value in zip(actual_outputs, outputs):
            value = np.asarray(value)
            if value.dtype != np.float32 or not np.isfinite(value).all():
                errors.append(f"{item.name} all-zero output is invalid")
            expected_shape = [2] + list(output_spec.get(item.name, []))
            if list(value.shape) != expected_shape:
                errors.append(f"{item.name} all-zero shape {value.shape} differs from {expected_shape}")
        if role == "agent" and "actions" in output_spec:
            action = np.asarray(outputs[actual_outputs.index(next(
                item for item in actual_outputs if item.name == "actions"
            ))])
            if np.any(np.abs(action) > 1 + 1e-6):
                errors.append("all-zero Agent actions exceed [-1,1]")
        result["checks"]["cpu_all_zero_batch2"] = True
    except Exception as exc:
        result["checks"]["cpu_all_zero_batch2"] = False
        errors.append(f"ORT CPU all-zero batch2: {type(exc).__name__}: {exc}")
    result["submission_ready"] = not errors
    return result
