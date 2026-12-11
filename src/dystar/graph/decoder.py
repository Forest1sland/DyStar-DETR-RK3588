"""Decoder-side rewrites and the neck/decoder cut (Model B).

The RT-DETR decoder is the dominant cost of the pipeline.  Three rewrites are
provided; only ``reference`` is applied to the shipped artefact, the other two
were validated on a 150-query export (see docs/03-graph-rewrite.md).

``reference``
    Plain extraction: four neck features in, ``pred_logits`` out.  GridSample
    stays in the graph and is dispatched to the Mali GPU by RKNN.

``per-scale``
    Each layer's ``value_proj`` GEMM becomes one 1x1 convolution per feature
    scale, so the four scales never share a projection.

``folded``
    Additionally folds the pointwise ``input_proj`` of every scale into that
    convolution (``w @ w_prev``), removing one projection layer per scale.

``fold_box_logit``
    Collapses the inverse-sigmoid chain of the bounding-box head into a single
    symmetric ``Clip``.
"""

from __future__ import annotations

import re

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .common import add_tensor, infer_shapes, node_map, replace_nodes, tensor_shape
from .spec import VISDRONE, ModelSpec

DECODER_MODES = ("reference", "per-scale", "folded")
_POINTWISE = (1, 1)


def _attribute(node: onnx.NodeProto, name: str):
    return next(
        (helper.get_attribute_value(a) for a in node.attribute if a.name == name), None
    )


def _producers(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    return {output: node for node in graph.node for output in node.output}


def _graded_layers(nodes: dict[str, onnx.NodeProto], spec: ModelSpec) -> list[int]:
    """Return the decoder layer indices that carry a ``value_proj`` GEMM."""
    pattern = re.compile(
        re.escape(f"{spec.decoder_prefix}/decoder/layers.") + r"(\d+)/cross_attn/value_proj/Gemm"
    )
    layers = sorted(int(match.group(1)) for name in nodes if (match := pattern.fullmatch(name)))
    if not layers or layers != list(range(len(layers))):
        raise ValueError(f"Unexpected decoder layer indices: {layers}")
    return layers


def _rewrite_value_projection(
    graph: onnx.GraphProto,
    spec: ModelSpec,
    layer: int,
    mode: str,
    replacements: dict[str, list[onnx.NodeProto]],
) -> None:
    """Replace the sampled value path of one layer by per-scale 1x1 convolutions."""
    nodes = node_map(graph)
    producers = _producers(graph)
    weights = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    cross = f"{spec.decoder_prefix}/decoder/layers.{layer}/cross_attn"
    projection = nodes[cross + "/value_proj/Gemm"]
    if (
        projection.op_type != "Gemm"
        or _attribute(projection, "transB") != 1
        or _attribute(projection, "alpha") != 1
        or _attribute(projection, "beta") != 1
    ):
        raise ValueError(f"Unexpected value projection {projection.name}")
    weight = weights[projection.input[1]]
    bias = weights[projection.input[2]]
    if weight.shape != (spec.channels, spec.channels) or bias.shape != (spec.channels,):
        raise ValueError(f"Unexpected projection shape {projection.name}")

    kernel = None if mode == "folded" else add_tensor(
        graph, cross + "/rknn_value_kernel", weight[:, :, None, None], np.float32
    )
    input_projections = [
        nodes[f"{spec.decoder_prefix}/input_proj.{i}/input_proj.{i}.0/Conv"]
        for i in range(len(spec.feature_sizes))
    ]
    for level, (size, input_projection) in enumerate(
        zip(spec.feature_sizes, input_projections, strict=True)
    ):
        suffix = "" if level == 0 else f"_{level}"
        sample = nodes[cross + "/GridSample" + suffix]
        restore = producers[sample.input[0]]
        split = producers[restore.input[0]]
        if sample.op_type != "GridSample" or restore.op_type != "Reshape" or split.op_type != "Slice":
            raise ValueError(f"Unexpected sampler value path {sample.name}")

        name = f"{cross}/rknn_level_{level}"
        features = input_projection.output[0]
        conv_weight, conv_bias = kernel, projection.input[2]
        if mode == "folded":
            previous = weights[input_projection.input[1]]
            if previous.shape[2:] != _POINTWISE:
                raise ValueError(f"Expected a pointwise input projection at {input_projection.name}")
            features = input_projection.input[0]
            folded = weight.astype(np.float64) @ previous[:, :, 0, 0]
            conv_weight = add_tensor(graph, name + "/folded_weight", folded[:, :, None, None], np.float32)
            conv_bias = add_tensor(
                graph,
                name + "/folded_bias",
                weight.astype(np.float64) @ weights[input_projection.input[2]] + bias,
                np.float32,
            )
        head_shape = add_tensor(
            graph,
            name + "/head_shape",
            [spec.heads, spec.channels // spec.heads, size, size],
            np.int64,
        )
        conv = helper.make_node(
            "Conv", [features, conv_weight, conv_bias], [name + "/project"],
            name=name + "/project", kernel_shape=[1, 1],
        )
        packed = helper.make_node(
            "Reshape", [conv.output[0], head_shape], [restore.output[0]], name=name + "/heads"
        )
        replacements[restore.name] = [conv, packed]


def _fold_box_logit(
    nodes: dict[str, onnx.NodeProto],
    graph: onnx.GraphProto,
    spec: ModelSpec,
    layers: list[int],
    replacements: dict[str, list[onnx.NodeProto]],
) -> None:
    """Collapse ``log(p / (1 - p))`` into a bounded ``Clip`` on the logits."""
    producers = _producers(graph)
    for layer in layers:
        suffix = "" if layer == 0 else f"_{layer}"
        log = nodes[f"{spec.decoder_prefix}/decoder/Log{suffix}"]
        divide = producers[log.input[0]]
        numerator, denominator = (producers[x] for x in divide.input)
        clamp = producers[numerator.input[0]]
        inverse = producers[denominator.input[0]]
        probability = producers[clamp.input[0]]
        if (
            log.op_type != "Log"
            or divide.op_type != "Div"
            or numerator.op_type != "Clip"
            or denominator.op_type != "Clip"
            or clamp.op_type != "Clip"
            or inverse.op_type != "Sub"
            or inverse.input[1] != clamp.output[0]
            or probability.op_type != "Sigmoid"
        ):
            raise ValueError(f"Unexpected bounding-box logit flow at {log.name}")
        eps = float(numpy_helper.to_array(_attribute(producers[numerator.input[1]], "value")).item())
        other = float(numpy_helper.to_array(_attribute(producers[denominator.input[1]], "value")).item())
        if eps != other or not 0 < eps < 0.5:
            raise ValueError(f"Unexpected bounding-box precision floor at {log.name}")
        # Away from the two clipping tails the inverse sigmoid is the logit
        # itself; bounding the tails changes the value by at most -log(1 - eps).
        bound = float(np.log((1 - eps) / eps))
        lower = add_tensor(graph, log.name + "/lower", -bound, np.float32)
        upper = add_tensor(graph, log.name + "/upper", bound, np.float32)
        replacements[log.name] = [
            helper.make_node(
                "Clip", [probability.input[0], lower, upper], list(log.output),
                name=log.name + "/bounded_logit",
            )
        ]


def _resolve_output(graph: onnx.GraphProto, spec: ModelSpec) -> str:
    """Return the detection tensor name, tolerating a renamed single output."""
    names = [value.name for value in graph.output]
    if spec.output_name in names:
        return spec.output_name
    if len(names) == 1:
        return names[0]
    raise ValueError(f"cannot locate {spec.output_name!r} among outputs {names}")


def cut_decoder(
    source: onnx.ModelProto,
    spec: ModelSpec | None = None,
    *,
    mode: str = "reference",
    fold_box_logit: bool = False,
) -> onnx.ModelProto:
    """Extract Model B from the full export, optionally rewriting its value path."""
    spec = spec or VISDRONE
    if mode not in DECODER_MODES:
        raise ValueError(f"mode must be one of {DECODER_MODES}")

    output_name = _resolve_output(source.graph, spec)
    model = infer_shapes(source, data_prop=True)
    graph = model.graph
    values = {value.name: value for value in graph.value_info}
    for name, size in zip(spec.frontier, spec.feature_sizes, strict=True):
        values[name].CopyFrom(
            helper.make_tensor_value_info(
                name, TensorProto.FLOAT, [1, spec.channels, size, size]
            )
        )

    nodes = node_map(graph)
    layers = (
        _graded_layers(nodes, spec)
        if mode != "reference" or fold_box_logit
        else []
    )
    replacements: dict[str, list[onnx.NodeProto]] = {}
    if mode != "reference":
        for layer in layers:
            _rewrite_value_projection(graph, spec, layer, mode, replacements)
    if fold_box_logit:
        _fold_box_logit(nodes, graph, spec, layers, replacements)
    if replacements:
        replace_nodes(model, replacements)

    decoder = onnx.utils.Extractor(model).extract_model(
        list(spec.frontier), [output_name]
    )
    onnx.checker.check_model(decoder)
    expected = spec.output_shape
    actual = tensor_shape(decoder.graph.output[0])
    if actual != expected:
        raise ValueError(f"Unexpected Model B output shape {actual}, expected {expected}")
    return decoder


__all__ = ["DECODER_MODES", "cut_decoder"]
