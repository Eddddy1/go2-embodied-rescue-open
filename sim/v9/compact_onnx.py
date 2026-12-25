# SPDX-License-Identifier: Apache-2.0
"""Pack the Agent's rank-two affine chains into standard ONNX operators."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import helper, numpy_helper


@dataclass
class Affine:
    bias: np.ndarray
    terms: dict[str, np.ndarray]

    @property
    def width(self):
        return self.bias.size

    def matrix(self, weight):
        return Affine(self.bias @ weight, {name: value @ weight for name, value in self.terms.items()})

    def scale(self, value):
        return Affine(self.bias * value, {name: weight * value for name, weight in self.terms.items()})

    def __add__(self, other):
        width = max(self.width, other.width)
        terms = {}
        for name in dict.fromkeys((*self.terms, *other.terms)):
            left, right = self.terms.get(name), other.terms.get(name)
            if left is None or right is None:
                present = right if left is None else left
                terms[name] = np.broadcast_to(present, (present.shape[0], width))
            else:
                terms[name] = left + right
        return Affine(self.bias + other.bias, terms)


def trim_unused_projection_inputs(model):
    """Drop whole Concat inputs with zero weights in every consuming Gemm."""
    graph = model.graph
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    widths = {
        value.name: value.type.tensor_type.shape.dim[1].dim_value
        for value in (*inferred.input, *inferred.value_info)
        if len(value.type.tensor_type.shape.dim) == 2
    }
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    consumers = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            consumers[name].append(node)
    outputs = {value.name for value in graph.output}

    for node in graph.node:
        if node.op_type != "Concat" or node.output[0] in outputs:
            continue
        axis = next(attr.i for attr in node.attribute if attr.name == "axis")
        sizes = [widths.get(name, 0) for name in node.input]
        projections = consumers[node.output[0]]
        if axis != 1 or not all(sizes) or not projections:
            continue
        if any(gemm.op_type != "Gemm" or gemm.attribute or gemm.input[0] != node.output[0]
               or gemm.input[1] not in initializers or len(consumers[gemm.input[1]]) != 1
               for gemm in projections):
            continue
        tensors = [initializers[gemm.input[1]] for gemm in projections]
        matrices = [numpy_helper.to_array(tensor) for tensor in tensors]
        edges = np.r_[0, np.cumsum(sizes)]
        used = [any(np.any(matrix[start:end]) for matrix in matrices)
                for start, end in zip(edges, edges[1:])]
        if all(used) or not any(used):
            continue
        kept = [name for name, needed in zip(node.input, used) if needed]
        del node.input[:]
        node.input.extend(kept)
        mask = np.repeat(used, sizes)
        for tensor, matrix in zip(tensors, matrices):
            tensor.CopyFrom(numpy_helper.from_array(matrix[mask].copy(), tensor.name))
    onnx.checker.check_model(model)
    return model


def compact_affine_graph(model, *, pack_elementwise=True, shared_projections=True, normalize_clips=True,
                         square_products=False, relu_clip_limit=None, combine_projections=False,
                         projection_bank_limit=95_000):
    """Fold float32 affine changes offline and pack independent nonlinearities.

    Callers validate the float32 rounding changes on recorded observations and in
    closed loop. Non-rank-two tensors and learned Gemm layers remain explicit.
    """
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    widths = {}
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        dims = value.type.tensor_type.shape.dim
        if len(dims) == 2 and dims[1].HasField("dim_value"):
            widths[value.name] = dims[1].dim_value
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    affine = {
        name: Affine(np.zeros(width, np.float32), {name: np.eye(width, dtype=np.float32)})
        for name, width in widths.items() if any(value.name == name for value in graph.input)
    }
    producers = {}
    operations = []
    float_scalar = np.dtype(np.float32)

    def constant_vector(name):
        array = constants.get(name)
        if array is not None and array.dtype == float_scalar and array.ndim <= 2:
            if array.ndim < 2 or array.shape[0] == 1:
                return array.ravel()
        return None

    def concat(parts):
        terms = {}
        for name in dict.fromkeys(name for part in parts for name in part.terms):
            rows = next(part.terms[name].shape[0] for part in parts if name in part.terms)
            terms[name] = np.concatenate([
                part.terms.get(name, np.zeros((rows, part.width), np.float32))
                for part in parts
            ], axis=1)
        return Affine(np.concatenate([part.bias for part in parts]), terms)

    def fold(node):
        op, names = node.op_type, node.input
        if op == "Identity":
            return affine.get(names[0])
        if op == "Neg" and names[0] in affine:
            return affine[names[0]].scale(-1)
        if op == "MatMul" and names[0] in affine and names[1] in constants:
            weight = constants[names[1]]
            if weight.ndim == 2 and weight.dtype == float_scalar:
                return affine[names[0]].matrix(weight)
        if op == "Slice" and names[0] in affine and all(name in constants for name in names[1:]):
            starts, ends = (constants[name].ravel() for name in names[1:3])
            axes = constants[names[3]].ravel() if len(names) > 3 else np.arange(len(starts))
            steps = constants[names[4]].ravel() if len(names) > 4 else np.ones(len(starts), dtype=int)
            if len(axes) == 1 and axes[0] in (1, -1):
                value = affine[names[0]]
                columns = slice(int(starts[0]), int(ends[0]), int(steps[0]))
                return Affine(value.bias[columns], {
                    name: weight[:, columns] for name, weight in value.terms.items()
                })
        if op == "ReduceSum" and names[0] in affine and len(names) == 2 and names[1] in constants:
            axes = constants[names[1]].ravel()
            if len(axes) == 1 and axes[0] in (1, -1):
                value = affine[names[0]]
                return value.matrix(np.ones((value.width, 1), np.float32))
        if op == "Concat" and all(name in affine for name in names):
            axis = next(attr.i for attr in node.attribute if attr.name == "axis")
            if axis in (1, -1):
                return concat([affine[name] for name in names])
        if op in ("Add", "Sub", "Mul", "Div"):
            left, right = names
            if left in affine and right in affine:
                if op in ("Add", "Sub"):
                    return affine[left] + affine[right].scale(1 if op == "Add" else -1)
                return None
            left_c, right_c = constant_vector(left), constant_vector(right)
            if left in affine and right_c is not None:
                if op in ("Add", "Sub"):
                    return affine[left] + Affine(right_c if op == "Add" else -right_c, {})
                if op == "Mul":
                    return affine[left].scale(right_c)
                if np.all(right_c != 0):
                    return affine[left].scale(1 / right_c)
            if right in affine and left_c is not None:
                if op in ("Add", "Sub"):
                    return Affine(left_c, {}) + affine[right].scale(1 if op == "Add" else -1)
                if op == "Mul":
                    return affine[right].scale(left_c)
        return None

    for node in graph.node:
        output, = node.output
        if node.op_type == "Identity" and node.input[0] in constants:
            # Torch aliases identical registered buffers with Identity. Their
            # fixed leading dimension is not a batch axis and must never enter
            # a bank of dynamic-batch activations.
            constants[output] = constants[node.input[0]]
            continue
        if node.op_type == "Constant":
            tensor = next((a.t for a in node.attribute if a.name == "value"), None)
            if tensor is not None:
                constants[output] = numpy_helper.to_array(tensor)
                continue
        value = fold(node) if output in widths else None
        if value is not None:
            affine[output] = value
            continue
        dependencies = set()
        for name in node.input:
            upstream = affine[name].terms if name in affine else (name,)
            dependencies.update(producers[key] for key in upstream if key in producers)
        producers[output] = len(operations)
        operations.append((node, dependencies))
        if output in widths:
            width = widths[output]
            affine[output] = Affine(np.zeros(width, np.float32), {output: np.eye(width, dtype=np.float32)})

    emitted = []
    packed_views = {}
    known_widths = dict(widths)
    initializers = {}
    constant_names = {}
    concat_names = {}
    materialized = {}
    projection_bank = ()

    def add_initializer(array, name=None):
        array = np.asarray(array)
        signature = array.dtype.str, array.shape, array.tobytes()
        if signature not in constant_names:
            name = name or f"packed_parameter_{len(initializers)}"
            initializers[name] = numpy_helper.from_array(array, name)
            constant_names[signature] = name
        return constant_names[signature]

    def emit(op, inputs, **attributes):
        name = f"packed_value_{len(emitted)}"
        emitted.append(helper.make_node(op, inputs, [name], name=name, **attributes))
        return name

    def project(value):
        terms = {}
        bias = value.bias.copy()
        for name, weights in value.terms.items():
            if not weights.any():
                continue
            default_view = (name, ((0, 1.),), 0.)
            source, segments, shift = packed_views.get(name, default_view)
            width = known_widths[source]
            if source not in terms:
                terms[source] = np.zeros((width, value.width), np.float32)
            for first, scale in segments:
                terms[source][first:first + weights.shape[0]] += scale * weights
            if shift:
                bias += shift * weights.sum(axis=0)
        if not terms:
            # Keep the batch dimension even when all coefficients cancel.
            terms["obs"] = np.zeros((widths["obs"], value.width), np.float32)
        sources = tuple(sorted(terms))
        weight = np.concatenate([terms[name] for name in sources], axis=0)
        if len(sources) == 1 and not bias.any() and weight.shape[0] == weight.shape[1]:
            if np.array_equal(weight, np.eye(weight.shape[0], dtype=np.float32)):
                return sources[0]
        if len(sources) > 1 and projection_bank and set(sources).issubset(projection_bank):
            bank_width = sum(known_widths[name] for name in projection_bank)
            if bank_width * value.width <= projection_bank_limit:
                sources = projection_bank
                weight = np.concatenate([
                    terms.get(name, np.zeros((known_widths[name], value.width), np.float32))
                    for name in sources
                ], axis=0)
        lookup = sources, weight.shape, weight.tobytes(), bias.tobytes()
        if lookup in materialized:
            return materialized[lookup]
        if len(sources) == 1:
            source = sources[0]
        else:
            if sources not in concat_names:
                concat_names[sources] = emit("Concat", sources, axis=1)
            source = concat_names[sources]
        inputs = [source, add_initializer(weight)]
        if bias.any():
            inputs.append(add_initializer(bias))
        result = emit("Gemm", inputs)
        materialized[lookup] = result
        return result

    def argument(name):
        if name in affine:
            return project(affine[name])
        if name in constants:
            return add_initializer(constants[name], name)
        return name

    def bounds(node):
        if node.op_type == "Relu" and relu_clip_limit is not None:
            return 0., relu_clip_limit
        if node.op_type != "Clip" or any(name and name not in constants for name in node.input[1:]):
            return None
        lower, upper = -np.inf, np.inf
        if len(node.input) > 1 and node.input[1]:
            lower = float(constants[node.input[1]].item())
        if len(node.input) > 2 and node.input[2]:
            upper = float(constants[node.input[2]].item())
        if relu_clip_limit is not None:
            lower = max(lower, -relu_clip_limit)
            upper = min(upper, relu_clip_limit)
        return lower, upper

    def group_key(node):
        if not pack_elementwise or node.output[0] not in widths or node.input[0] not in affine:
            return None
        limits = bounds(node)
        if normalize_clips and limits and np.isfinite(limits).all() and limits[1] > limits[0]:
            return ("Clip", "normalize")
        if node.op_type == "Relu":
            return ("Relu",)
        if node.op_type == "Clip" and all(name in constants for name in node.input[1:]):
            return ("Clip", *limits)
        if node.op_type in ("Mul", "Div") and all(name in affine for name in node.input):
            return (node.op_type,)
        return None

    def operand(node, index):
        part = affine[node.input[index]]
        width = widths[node.output[0]]
        if width != part.width:
            part = part.matrix(np.ones((1, width), np.float32))
        return part

    def normalized_clip(node):
        part = operand(node, 0)
        lower, upper = bounds(node)
        return (part + Affine(np.full(part.width, -lower, np.float32), {})).scale(1 / (upper - lower))

    def square_planes(group):
        pairs = [(operand(node, 0), operand(node, 1)) for _, node in group]
        return [a + b for a, b in pairs] + [a + b.scale(-1) for a, b in pairs]

    def combined(groups):
        """Apply independent nonlinearities to different columns of one projection."""
        plans = []
        columns = []
        offset = 0
        for key, group in groups.items():
            if key == ("Clip", "normalize"):
                parts = [normalized_clip(node) for _, node in group]
            elif key == ("Mul",):
                parts = square_planes(group)
            elif key == ("Relu",):
                parts = [operand(node, 0) for _, node in group]
            else:
                continue
            plans.append((key, group, offset))
            columns.extend(parts)
            offset += sum(part.width for part in parts)
        if len(plans) < 2:
            return set()
        expression = concat(columns)
        anchors = {packed_views.get(name, (name,))[0] for name in expression.terms}
        if offset > 4096 or offset * sum(known_widths[name] for name in anchors) > 700_000:
            return set()
        shared = project(expression)
        for key, group, first in plans:
            op = key[0]
            if op == "Clip":
                inputs = [shared, add_initializer(np.float32(0)), add_initializer(np.float32(1))]
            elif op == "Mul":
                inputs = [shared, shared]
            else:
                inputs = [shared]
            name = emit(op, inputs)
            known_widths[name] = offset
            width = sum(widths[node.output[0]] for _, node in group)
            for _, node in group:
                output = node.output[0]
                if op == "Clip":
                    lower, upper = bounds(node)
                    packed_views[output] = name, ((first, upper - lower),), lower
                elif op == "Mul":
                    packed_views[output] = name, ((first, .25), (first + width, -.25)), 0.
                else:
                    packed_views[output] = name, ((first, 1.),), 0.
                first += widths[output]
        return {key for key, _, _ in plans}

    complete = set()
    remaining = dict(enumerate(operations))
    while remaining:
        ready = defaultdict(list)
        for index, (node, dependencies) in remaining.items():
            if dependencies <= complete:
                ready[group_key(node) or (index,)].append((index, node))
        if not ready:
            raise ValueError("unable to resolve affine graph dependencies")
        if shared_projections:
            anchors = set()
            for group in ready.values():
                for _, node in group:
                    for name in node.input:
                        if name in affine and affine[name].width < 256:
                            anchors.update(packed_views.get(term, (term,))[0] for term in affine[name].terms)
            projection_bank = tuple(sorted(anchors))
        together = combined(ready) if combine_projections and square_products else set()
        for key, group in ready.items():
            squares = square_products and key == ("Mul",)
            if key in together:
                pass
            elif len(group) == 1 and not squares:
                _, node = group[0]
                inputs = [argument(name) for name in node.input]
                emitted.append(helper.make_node(
                    node.op_type, inputs, node.output, name=node.name,
                    **{attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute},
                ))
            else:
                op = key[0]
                offset = 0
                inputs = []
                normalized = key == ("Clip", "normalize")
                operand_parts = []
                for index in range(2 if op in ("Mul", "Div") else 1):
                    parts = []
                    for _, node in group:
                        part = normalized_clip(node) if normalized else operand(node, index)
                        parts.append(part)
                    operand_parts.append(parts)
                if squares:
                    sums = [first + second for first, second in zip(*operand_parts)]
                    differences = [first + second.scale(-1) for first, second in zip(*operand_parts)]
                    projected = project(concat(sums + differences))
                    inputs = [projected, projected]
                else:
                    inputs = [project(concat(parts)) for parts in operand_parts]
                if op == "Clip":
                    if normalized:
                        inputs.extend(add_initializer(np.float32(value)) for value in (0, 1))
                    else:
                        inputs.extend(argument(name) for name in group[0][1].input[1:])
                name = emit(op, inputs)
                group_width = sum(widths[node.output[0]] for _, node in group)
                for _, node in group:
                    output = node.output[0]
                    if normalized:
                        lower, upper = bounds(node)
                    else:
                        lower, upper = 0., 1.
                    segments = ((offset, .25), (offset + group_width, -.25)) if squares else ((offset, upper - lower),)
                    packed_views[output] = name, segments, lower
                    offset += widths[output]
                known_widths[name] = 2 * offset if squares else offset
            for index, _ in group:
                complete.add(index)
                del remaining[index]

    aliases = {}
    for output in graph.output:
        name = argument(output.name)
        if name != output.name:
            if name not in aliases and any(name in node.output for node in emitted):
                aliases[name] = output.name
            else:
                emitted.append(helper.make_node("Identity", [name], [output.name]))
    for node in emitted:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = aliases.get(name, name)
    live = {value.name for value in graph.output}
    kept = []
    for node in reversed(emitted):
        if live.intersection(node.output):
            live.update(node.input)
            kept.append(node)
    selected = [tensor for name, tensor in initializers.items() if name in live]
    result = onnx.ModelProto()
    result.CopyFrom(model)
    result.graph.CopyFrom(helper.make_graph(
        kept[::-1], graph.name, graph.input, graph.output, selected,
    ))
    onnx.checker.check_model(result)
    return result
