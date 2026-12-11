"""SimAM spatial-statistics folding and the NPU-friendly reciprocal.

The exported SimAM block is a chain of ``ReduceMean`` / ``Pow`` / ``ReduceSum``
/ ``Div`` nodes that RKNN either rejects or quantises badly.  Two passes fix
that without changing the arithmetic:

``fold_spatial_statistics``
    Replaces the global reductions by ``GlobalAveragePool`` (which the NPU
    executes natively), turns ``Pow(x, 2)`` into ``Mul(x, x)`` and rewrites the
    two divisions as one ``Reciprocal`` plus one ``Mul``.  Every touched block
    is recorded so that it can be kept in FP16 during hybrid quantisation.

``approximate_reciprocal``
    Replaces ``Reciprocal`` by a 24-segment piecewise-linear approximation
    implemented with two 1x1 convolutions, followed by two Newton iterations.
    INT8 division collapses the SimAM gate, so the whole expression is kept on
    the NPU but evaluated without a division operator.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .common import add_tensor, constant_map, infer_shapes, node_map, replace_nodes


def fold_spatial_statistics(
    model: onnx.ModelProto, neck_blocks: tuple[int, ...]
) -> tuple[onnx.ModelProto, list[list[str]]]:
    """Rewrite every SimAM block into pooling-only form.

    Returns the rewritten model and one ``[first_tensor, last_tensor]`` pair per
    block; the pairs are the FP16 islands handed to ``hybrid_quantization``.
    """
    model = infer_shapes(model)
    nodes = node_map(model.graph)
    shapes = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
              for value in model.graph.value_info}
    constants = constant_map(model.graph)

    replacements: dict[str, list[onnx.NodeProto]] = {}
    added_inputs: list[onnx.TensorProto] = []
    fp16_blocks: list[list[str]] = []

    for index in neck_blocks:
        prefix = f"/model.{index}"
        mean, sub, square, total, scale, divide, end = (
            nodes[prefix + suffix]
            for suffix in (
                "/ReduceMean",
                "/Sub",
                "/Pow",
                "/ReduceSum",
                "/Div",
                "/Div_1",
                "/Mul_1",
            )
        )
        if (
            mean.op_type, sub.op_type, square.op_type, total.op_type,
            scale.op_type, divide.op_type, end.op_type,
        ) != ("ReduceMean", "Sub", "Pow", "ReduceSum", "Div", "Div", "Mul"):
            raise ValueError(f"Unexpected SimAM operators in {prefix}")

        attributes = {a.name: helper.get_attribute_value(a) for a in mean.attribute}
        if attributes.get("axes") != [2, 3] or attributes.get("keepdims", 1) != 1:
            raise ValueError(f"Unexpected mean reduction in {prefix}")
        if list(constants[total.input[1]]) != [2, 3] or float(constants[square.input[1]]) != 2:
            raise ValueError(f"Unexpected variance reduction in {prefix}")

        _, _, height, width = shapes[mean.input[0]]
        divisor = float(constants[scale.input[1]])
        # Some static exports lose the intermediate spatial dimensions at Resize;
        # those exporters have already materialised the spatial divisor.
        if not height or not width:
            shape = model.graph.input[0].type.tensor_type.shape
            if not all(dim.dim_value > 0 for dim in shape.dim) or not divisor.is_integer():
                raise ValueError(f"Cannot recover the fixed SimAM area in {prefix}")
            area = int(divisor) + 1
        else:
            area = height * width
        if area <= 1 or divisor != area - 1:
            raise ValueError(f"Unexpected variance divisor in {prefix}")
        if total.input[0] != square.output[0] or scale.input[0] != total.output[0]:
            raise ValueError(f"Unexpected variance data flow in {prefix}")
        if sum(total.output[0] in node.input for node in model.graph.node) != 1:
            raise ValueError(f"Spatial sum has additional consumers in {prefix}")

        factor = prefix + "/variance_pool_correction"
        reciprocal = prefix + "/channel_reciprocal_output"
        pooled = prefix + "/variance_pool_output"
        added_inputs.append(
            numpy_helper.from_array(np.asarray(area / (area - 1), dtype=np.float32), factor)
        )
        replacements[mean.name] = [
            helper.make_node(
                "GlobalAveragePool", list(mean.input), list(mean.output), name=mean.name + "/pool"
            )
        ]
        replacements[square.name] = [
            helper.make_node(
                "Mul", [sub.output[0], sub.output[0]], list(square.output), name=square.name + "/square"
            )
        ]
        replacements[total.name] = []
        replacements[scale.name] = [
            helper.make_node(
                "GlobalAveragePool", [square.output[0]], [pooled], name=scale.name + "/pool"
            ),
            helper.make_node(
                "Mul", [pooled, factor], list(scale.output), name=scale.name + "/correction"
            ),
        ]
        replacements[divide.name] = [
            helper.make_node(
                "Reciprocal", [divide.input[1]], [reciprocal], name=divide.name + "/channel_inverse"
            ),
            helper.make_node(
                "Mul", [divide.input[0], reciprocal], list(divide.output), name=divide.name + "/scale"
            ),
        ]
        fp16_blocks.append([mean.input[0], end.output[0]])

    replace_nodes(model, replacements)
    model.graph.initializer.extend(added_inputs)
    onnx.checker.check_model(model)
    return model, fp16_blocks


def approximate_reciprocal(
    graph: onnx.GraphProto, reciprocal: onnx.NodeProto, segments: int = 24
) -> list[onnx.NodeProto]:
    """Build a division-free ``1/x`` for a positive, narrow-range denominator.

    The approximation is exact at every breakpoint and linear in between; two
    Newton iterations then remove most of the interpolation error.  ``segments``
    is the number of interpolation intervals (25 breakpoints by default).
    """
    name = reciprocal.name + "/npu"
    limits = np.float64(4e-4) * np.exp2(np.arange(segments + 1))
    widths = np.diff(limits)
    add_tensor(graph, name + "/slopes", (-1.0 / widths).reshape(-1, 1, 1, 1), np.float32)
    add_tensor(graph, name + "/offsets", limits[1:] / widths, np.float32)
    gains = add_tensor(
        graph, name + "/gains", (1.0 / limits[:-1] - 1.0 / limits[1:]).reshape(1, -1, 1, 1), np.float32
    )
    add_tensor(graph, name + "/base", [1.0 / limits[-1]], np.float32)
    flat = add_tensor(graph, name + "/flat_shape", [1, 1, 1, 256], np.int64)
    channel_shape = add_tensor(graph, name + "/channel_shape", [1, 256, 1, 1], np.int64)
    zero = add_tensor(graph, name + "/zero", 0, np.float32)
    one = add_tensor(graph, name + "/one", 1, np.float32)
    two = add_tensor(graph, name + "/two", 2, np.float32)

    def node(op: str, inputs: list[str], output: str, **attributes) -> onnx.NodeProto:
        return helper.make_node(op, inputs, [output], name=output, **attributes)

    x, ramps, clipped = (name + suffix for suffix in ("/x", "/ramps", "/clipped"))
    estimate = name + "/estimate"
    nodes = [
        node("Reshape", [reciprocal.input[0], flat], x),
        node("Conv", [x, name + "/slopes", name + "/offsets"], ramps, kernel_shape=[1, 1]),
        node("Clip", [ramps, zero, one], clipped),
        node("Conv", [clipped, gains, name + "/base"], estimate, kernel_shape=[1, 1]),
    ]
    for iteration in range(2):
        product = f"{name}/product_{iteration}"
        correction = f"{name}/correction_{iteration}"
        refined = f"{name}/refined_{iteration}"
        nodes.extend(
            [
                node("Mul", [x, estimate], product),
                node("Sub", [two, product], correction),
                node("Mul", [estimate, correction], refined),
            ]
        )
        estimate = refined
    nodes.append(node("Reshape", [estimate, channel_shape], reciprocal.output[0]))
    return nodes


__all__ = ["approximate_reciprocal", "fold_spatial_statistics"]
