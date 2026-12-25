# SPDX-License-Identifier: Apache-2.0
"""Official ONNX IR pure sharing passes; no arithmetic or neural pruning.

The source model is retained separately. Only identical tensor values and
identical deterministic expressions are shared. CPU parity is still required.
"""
import onnx
import onnx_ir as ir
from onnx_ir.passes import common


def share_identical_expressions(proto):
    before_nodes=len(proto.graph.node);before_tensors=len(proto.graph.initializer)
    model=ir.from_proto(proto)
    common.DeduplicateInitializersPass(size_limit=1_000_000)(model)
    common.CommonSubexpressionEliminationPass()(model)
    result=ir.to_proto(model);onnx.checker.check_model(result)
    return result,{'implementation':'official onnx_ir '+ir.__version__,'nodes_before':before_nodes,'nodes_after':len(result.graph.node),
        'identical_initializers_shared':before_tensors-len(result.graph.initializer),'no_neural_layer_or_precision_change':True}
