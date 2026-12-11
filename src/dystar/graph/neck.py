"""Neck-side graph rewrites and the backbone/neck cut (Model A).

Three passes are applied to the full export before it is compiled:

``project_before_upsample``
    Splits each top-down 1x1 projection of 512 channels into a 256-channel
    projection on the low-resolution branch (executed *before* the nearest
    upsample) and a 256-channel lateral projection, combined by an ``Add``.
    This removes a 256+256 ``Concat`` followed by a 512-channel convolution,
    which RKNN maps to a badly packed NC1HWC2 layout.

``split_p2_projection``
    The P2 pointwise projection consumes a 640-channel concatenation
    (256 + 4x128).  It is accumulated as five per-branch 1x1 convolutions, so
    the 640-channel tensor never materialises.

``cut_prefix``
    Applies both passes plus the SimAM folding and extracts the four neck
    outputs into a standalone ONNX model.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .common import add_tensor, constant_map, infer_shapes, node_map, replace_nodes, tensor_shape
from .simam import approximate_reciprocal, fold_spatial_statistics
from .spec import VISDRONE, ModelSpec

RECIPROCAL_MODES = ("channel", "direct", "npu", "p2-npu")


def project_before_upsample(graph: onnx.GraphProto, spec: ModelSpec) -> dict[str, list[onnx.NodeProto]]:
    """Move the low-resolution half of each top-down 1x1 projection before resize."""
    nodes = node_map(graph)
    weights = {tensor.name: tensor for tensor in graph.initializer}
    replacements: dict[str, list[onnx.NodeProto]] = {}
    for upsample, merge, project in spec.top_down_fusions:
        resize = nodes[f"/model.{upsample}/Resize"]
        concat = nodes[f"/model.{merge}/Concat"]
        conv = nodes[f"/model.{project}/cv1/conv/Conv"]
        kernel = numpy_helper.to_array(weights[conv.input[1]])
        resize_attrs = {a.name: helper.get_attribute_value(a) for a in resize.attribute}
        conv_attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        concat_attrs = {a.name: helper.get_attribute_value(a) for a in concat.attribute}
        if (
            resize.op_type != "Resize"
            or resize_attrs.get("mode") != b"nearest"
            or concat.op_type != "Concat"
            or len(concat.input) != 2
            or concat_attrs.get("axis") != 1
            or concat.input[0] != resize.output[0]
            or conv.op_type != "Conv"
            or conv.input[0] != concat.output[0]
            or kernel.shape != (spec.channels, 2 * spec.channels, 1, 1)
            or conv_attrs.get("group", 1) != 1
            or conv_attrs.get("strides") != [1, 1]
            or conv_attrs.get("pads") != [0, 0, 0, 0]
        ):
            raise ValueError(f"Unexpected top-down neck fusion at {concat.name}")
        prefix = f"/model.{project}/rknn_top_down"
        low_weight = add_tensor(graph, prefix + "/low_weight", kernel[:, : spec.channels], kernel.dtype)
        lateral_weight = add_tensor(
            graph, prefix + "/lateral_weight", kernel[:, spec.channels:], kernel.dtype
        )
        low = prefix + "/low_projection"
        low_resized = prefix + "/low_resized"
        lateral = prefix + "/lateral_projection"
        replacements[conv.name] = [
            helper.make_node("Conv", [resize.input[0], low_weight], [low],
                             name=prefix + "/project_low", **conv_attrs),
            helper.make_node("Resize", [low, *resize.input[1:]], [low_resized],
                             name=prefix + "/upsample_projection", **resize_attrs),
            helper.make_node("Conv", [concat.input[1], lateral_weight, *conv.input[2:]],
                             [lateral], name=prefix + "/project_lateral", **conv_attrs),
            helper.make_node("Add", [low_resized, lateral], list(conv.output),
                             name=prefix + "/combine"),
        ]
    return replacements


def split_p2_projection(graph: onnx.GraphProto, spec: ModelSpec) -> dict[str, list[onnx.NodeProto]]:
    """Accumulate the P2 pointwise projection without materialising its concat."""
    nodes = node_map(graph)
    constants = constant_map(graph)
    required = (
        "/model.15/Concat",
        "/model.15/cv2/conv/Conv",
        "/model.15/Slice",
        "/model.15/Slice_1",
    )
    missing = [name for name in required if name not in nodes]
    if missing:
        raise ValueError(
            f"P2 projection split needs {missing}; this export dropped the sliced P2 "
            "concat (only the export used for the shipped artefact keeps it)"
        )
    concat = nodes["/model.15/Concat"]
    conv = nodes["/model.15/cv2/conv/Conv"]
    first, second = nodes["/model.15/Slice"], nodes["/model.15/Slice_1"]
    weight = constants[conv.input[1]]
    attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
    concat_attrs = {a.name: helper.get_attribute_value(a) for a in concat.attribute}
    if (
        conv.op_type != "Conv"
        or concat.op_type != "Concat"
        or concat_attrs.get("axis") != 1
        or conv.input[0] != concat.output[0]
        or weight.shape != (spec.channels, 640, 1, 1)
        or len(concat.input) != 5
        or first.op_type != "Slice"
        or second.op_type != "Slice"
        or list(concat.input[:2]) != [first.output[0], second.output[0]]
        or first.input[0] != second.input[0]
        or attrs.get("group", 1) != 1
        or attrs.get("strides", [1, 1]) != [1, 1]
        or attrs.get("pads", [0, 0, 0, 0]) != [0, 0, 0, 0]
    ):
        raise ValueError("Unexpected P2 pointwise projection")

    shape, count, rounding, half, middle, end = (
        nodes[f"/model.15/{name}"]
        for name in ("Shape", "Gather", "Add", "Div", "Mul", "Mul_1")
    )
    part = first.input[0]
    widths = {
        value.name: value.type.tensor_type.shape.dim[1].dim_value
        for value in graph.value_info
        if len(value.type.tensor_type.shape.dim) == 4
    }
    if (
        widths.get(part) != spec.channels
        or any(widths.get(value) != 128 for value in concat.input[2:])
        or shape.op_type != "Shape"
        or list(shape.input) != [part]
        or count.op_type != "Gather"
        or count.input[0] != shape.output[0]
        or constants[count.input[1]].tolist() != [1]
        or rounding.op_type != "Add"
        or rounding.input[0] != count.output[0]
        or constants[rounding.input[1]].tolist() != [1]
        or half.op_type != "Div"
        or half.input[0] != rounding.output[0]
        or constants[half.input[1]].tolist() != [2]
        or middle.op_type != "Mul"
        or middle.input[0] != half.output[0]
        or constants[middle.input[1]].tolist() != [1]
        or end.op_type != "Mul"
        or end.input[0] != half.output[0]
        or constants[end.input[1]].tolist() != [2]
        or len(first.input) != 4
        or len(second.input) != 4
        or constants[first.input[1]].tolist() != [0]
        or first.input[2] != middle.output[0]
        or second.input[1] != middle.output[0]
        or second.input[2] != end.output[0]
        or constants[first.input[3]].tolist() != [1]
        or constants[second.input[3]].tolist() != [1]
    ):
        raise ValueError("Expected two complementary half-channel slices in the P2 projection")

    prefix = "/model.15/rknn_partial_projection"
    partials: list[onnx.NodeProto] = []
    branches = [first.input[0], *concat.input[2:]]
    limits = (0, spec.channels, 384, 512, 640)
    accumulated: str | None = None
    for index, feature in enumerate(branches):
        name = f"{prefix}/branch_{index}"
        kernel = add_tensor(
            graph, name + "/weight", weight[:, limits[index]:limits[index + 1]], weight.dtype
        )
        partial = name + "/output"
        inputs = [feature, kernel]
        if index == 0:
            inputs.extend(conv.input[2:])  # bias only on the first branch
        partials.append(helper.make_node("Conv", inputs, [partial], name=name, **attrs))
        if accumulated is None:
            accumulated = partial
            continue
        output = conv.output[0] if index == len(branches) - 1 else f"{prefix}/sum_{index}"
        partials.append(
            helper.make_node("Add", [accumulated, partial], [output], name=f"{prefix}/sum_{index}")
        )
        accumulated = output
    return {conv.name: partials}


def _rewrite_reciprocals(
    graph: onnx.GraphProto, replacements: dict[str, list[onnx.NodeProto]],
    spec: ModelSpec, mode: str,
) -> None:
    """Replace the six SimAM reciprocals by an NPU approximation or a real division."""
    inverses = [
        node for node in graph.node
        if node.op_type == "Reciprocal" and node.name.endswith("/Div_1/channel_inverse")
    ]
    if len(inverses) != len(spec.neck_blocks):
        raise ValueError(
            f"Expected {len(spec.neck_blocks)} SimAM reciprocals, found {len(inverses)}"
        )
    consumers = {
        node.input[1]: node
        for node in graph.node
        if node.op_type == "Mul" and node.name.endswith("/Div_1/scale")
    }
    for inverse in inverses:
        if mode == "npu" or (mode == "p2-npu" and inverse.name.startswith("/model.16/")):
            replacements[inverse.name] = approximate_reciprocal(graph, inverse)
            continue
        multiply = consumers[inverse.output[0]]
        replacements[inverse.name] = []
        replacements[multiply.name] = [
            helper.make_node(
                "Div", [multiply.input[0], inverse.input[0]], list(multiply.output),
                name=multiply.name.removesuffix("/scale"),
            )
        ]


def cut_prefix(
    model: onnx.ModelProto,
    spec: ModelSpec | None = None,
    *,
    reciprocal: str = "channel",
    split_p2: bool = False,
) -> tuple[onnx.ModelProto, list[list[str]]]:
    """Return the standalone Model A graph and its FP16 SimAM islands."""
    spec = spec or VISDRONE
    if reciprocal not in RECIPROCAL_MODES:
        raise ValueError(f"reciprocal must be one of {RECIPROCAL_MODES}")

    model, fp16_blocks = fold_spatial_statistics(model, spec.neck_blocks)
    graph = model.graph
    replacements = project_before_upsample(graph, spec)
    if split_p2:
        replacements.update(split_p2_projection(graph, spec))
    if reciprocal != "channel":
        _rewrite_reciprocals(graph, replacements, spec, reciprocal)
    replace_nodes(model, replacements)

    model = infer_shapes(model, data_prop=True)
    inferred = {value.name: value for value in model.graph.value_info}
    for name, size in zip(spec.frontier, spec.feature_sizes, strict=True):
        inferred[name].CopyFrom(
            helper.make_tensor_value_info(
                name, TensorProto.FLOAT, [1, spec.channels, size, size]
            )
        )
    prefix = onnx.utils.Extractor(model).extract_model([model.graph.input[0].name], spec.frontier)
    onnx.checker.check_model(prefix)
    _assert_input_shape(prefix, spec)
    return prefix, fp16_blocks


def _assert_input_shape(model: onnx.ModelProto, spec: ModelSpec) -> None:
    shape = tensor_shape(model.graph.input[0])
    if shape != spec.input_shape:
        raise ValueError(f"Unexpected Model A input shape {shape}, expected {spec.input_shape}")


__all__ = ["RECIPROCAL_MODES", "cut_prefix", "project_before_upsample", "split_p2_projection"]
