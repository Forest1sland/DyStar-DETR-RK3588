"""Re-pack the four-scale cross-attention of the RT-DETR decoder.

The exported decoder slices the stacked multi-scale value tensor once per scale
and transposes each slice back to channel-first form, producing four large
``Transpose(0, 2, 1)`` operators per layer.  RKNN lowers every one of them to a
separate DMA pass over 256xHxW floats.

``repack_attention`` moves a single ``Transpose(0, 2, 3, 1)`` in front of the
four slices, so the transposes become one and the slices become contiguous.
It additionally folds the ``Mul(0.5)`` / ``Div(4)`` of the sampling-offset
expression into the surrounding constants, and can replace the four-scale
weighted sum by one reduction per scale.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .common import add_tensor, infer_shapes, node_map, replace_nodes
from .spec import VISDRONE, ModelSpec

POINTS = 4


def _attribute(node: onnx.NodeProto, name: str):
    return next(
        (helper.get_attribute_value(a) for a in node.attribute if a.name == name), None
    )


def _rewrite_values(
    graph: onnx.GraphProto,
    nodes: dict[str, onnx.NodeProto],
    producers: dict[str, onnx.NodeProto],
    consumers: dict[str, list[onnx.NodeProto]],
    values: dict[str, np.ndarray],
    cross: str,
    spec: ModelSpec,
    replacements: dict[str, list[onnx.NodeProto]],
    changes: Counter,
) -> None:
    """Replace the per-scale transposes by a single channel-last transpose."""
    shared_input = nodes[cross + "/Reshape"].output[0]
    spans = []
    for trans in graph.node:
        if (
            not trans.name.startswith(cross + "/")
            or trans.op_type != "Transpose"
            or _attribute(trans, "perm") != [0, 2, 1]
        ):
            continue
        flatten = producers.get(trans.input[0])
        if flatten is None or flatten.op_type != "Reshape":
            continue
        old_slice = producers.get(flatten.input[0])
        if old_slice is None or old_slice.op_type != "Slice" or old_slice.input[0] != shared_input:
            continue
        final = consumers[trans.output[0]]
        if (
            len(final) != 1
            or final[0].op_type != "Reshape"
            or len(consumers[flatten.output[0]]) != 1
            or len(consumers[old_slice.output[0]]) != 1
            or values[old_slice.input[3]].tolist() != [1]
        ):
            raise ValueError(f"Unexpected value slicing path at {trans.name}")
        spans.append((trans, final[0], old_slice))
    if len(spans) != len(spec.feature_sizes):
        raise ValueError(f"Expected {len(spec.feature_sizes)} spatial slices at {cross}, found {len(spans)}")

    channel_first = cross + "/shared_channel_first"
    spatial_axis = add_tensor(graph, cross + "/split_spatial_axis", [3], np.int64)
    for index, (trans, restore, old_slice) in enumerate(spans):
        value_slice = trans.output[0] + "/channel_first"
        commands = []
        if index == 0:
            commands.append(
                helper.make_node("Transpose", [shared_input], [channel_first],
                                 name=channel_first, perm=[0, 2, 3, 1])
            )
        commands.append(
            helper.make_node("Slice", [channel_first, *old_slice.input[1:3], spatial_axis],
                             [value_slice], name=trans.name + "/slice_channel_first")
        )
        replacements[trans.name] = commands
        restore.input[0] = value_slice
    changes["large_transposes_removed"] += len(spans) - 1


def _fold_offsets(
    graph: onnx.GraphProto,
    nodes: dict[str, onnx.NodeProto],
    consumers: dict[str, list[onnx.NodeProto]],
    values: dict[str, np.ndarray],
    initializers: dict[str, onnx.TensorProto],
    cross: str,
    replacements: dict[str, list[onnx.NodeProto]],
    changes: Counter,
) -> None:
    """Fold ``Mul(0.5)`` and ``Div(4)`` into the sampling-offset projections."""
    offset_mm = nodes[cross + "/sampling_offsets/MatMul"]
    offset_add = nodes[cross + "/sampling_offsets/Add"]
    gain = nodes[cross + "/Mul"]
    half = nodes[cross + "/Mul_1"]
    divide = nodes[cross + "/Div"]
    grid_add = nodes[cross + "/Add"]
    if (
        half.input[0] != gain.output[0]
        or float(values[half.input[1]].item()) != 0.5
        or float(values[divide.input[1]].item()) != POINTS
        or len(consumers[divide.output[0]]) != 1
        or len(consumers[half.output[0]]) != 1
        or len(consumers[gain.output[0]]) != 1
    ):
        raise ValueError(f"Unexpected sampling offset expression at {cross}")
    if divide.input[0] == half.output[0] and divide.output[0] in grid_add.input:
        grid_add.input[list(grid_add.input).index(divide.output[0])] = gain.output[0]
    elif divide.output[0] in gain.input and half.output[0] in grid_add.input:
        gain.input[list(gain.input).index(divide.output[0])] = divide.input[0]
        grid_add.input[list(grid_add.input).index(half.output[0])] = gain.output[0]
    else:
        raise ValueError(f"Unexpected operation order for sampling offsets at {cross}")

    factor = 0.5 / POINTS
    for projection in (offset_mm, offset_add):
        slots = [i for i, x in enumerate(projection.input) if x in initializers]
        if len(slots) != 1:
            raise ValueError(f"Expected one constant in {projection.name}")
        slot = slots[0]
        old = values[projection.input[slot]]
        projection.input[slot] = add_tensor(
            graph, projection.name + "/scaled_constant", old * factor, old.dtype
        )
    changes["offset_ops_folded"] += 2


def _per_scale_sum(
    graph: onnx.GraphProto,
    nodes: dict[str, onnx.NodeProto],
    producers: dict[str, onnx.NodeProto],
    shapes: dict[str, tuple[int, ...]],
    cross: str,
    spec: ModelSpec,
    replacements: dict[str, list[onnx.NodeProto]],
    changes: Counter,
) -> None:
    """Replace the stacked weighted sum by one reduction per scale."""
    reduce = nodes[cross + "/ReduceSum"]
    if reduce.op_type != "ReduceSum":
        raise ValueError(f"Expected ReduceSum at {cross}, found {reduce.op_type}")
    weighted = producers[reduce.input[0]]
    if weighted.op_type != "Mul":
        raise ValueError(f"Unexpected weighted sampler output at {cross}")
    shape0, shape1 = (shapes[x] for x in weighted.input)
    if shape0[1] == 1 or shape1[1] != 1 or shape1[-1] != len(spec.feature_sizes) * POINTS:
        raise ValueError(f"Unexpected sampler weight layout at {cross}: {shape0}, {shape1}")
    sample_stack = producers[producers[weighted.input[0]].input[0]]
    if sample_stack.op_type != "Concat" or len(sample_stack.input) != len(spec.feature_sizes):
        raise ValueError(f"Expected a four-scale stack at {cross}")

    tail_axis = add_tensor(graph, cross + "/weight_spatial_axis", [-1], np.int64)
    sums, commands = [], []
    for index, packed in enumerate(sample_stack.input):
        inserted = producers[packed]
        if inserted.op_type != "Unsqueeze":
            raise ValueError(f"Expected an expanded sampler result at {cross}")
        stem = cross + f"/level_reduce_{index}"
        start = add_tensor(graph, stem + "/start", [index * POINTS], np.int64)
        end = add_tensor(graph, stem + "/stop", [(index + 1) * POINTS], np.int64)
        chunk, product, summed = (stem + suffix for suffix in ("/weights", "/product", "/sum"))
        commands.extend(
            [
                helper.make_node("Slice", [weighted.input[1], start, end, tail_axis], [chunk],
                                 name=chunk),
                helper.make_node("Mul", [inserted.input[0], chunk], [product], name=product),
                helper.make_node("ReduceSum", [product, tail_axis], [summed], name=summed,
                                 keepdims=0),
            ]
        )
        sums.append(summed)
    running = sums[0]
    for index, summed in enumerate(sums[1:], start=1):
        dest = reduce.output[0] if index == len(sums) - 1 else cross + f"/sum_to_level_{index}"
        commands.append(
            helper.make_node("Add", [running, summed], [dest], name=cross + f"/accumulate_level_{index}")
        )
        running = dest
    replacements[reduce.name] = commands
    changes["large_sample_stacks_removed"] += 1


def repack_attention(
    source: onnx.ModelProto, spec: ModelSpec | None = None, *, per_scale_sum: bool = True
) -> tuple[onnx.ModelProto, dict[str, int]]:
    """Re-pack the cross-attention of every decoder layer. Returns model and stats."""
    spec = spec or VISDRONE
    model = infer_shapes(source)
    graph = model.graph
    nodes = node_map(graph)
    producers = {value: node for node in graph.node for value in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in graph.node:
        for value in node.input:
            consumers[value].append(node)
    initializers = {x.name: x for x in graph.initializer}
    values = {x.name: numpy_helper.to_array(x) for x in graph.initializer}
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.name == "value":
                values[node.output[0]] = numpy_helper.to_array(attribute.t)
    shapes = {
        x.name: tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
        for x in (*graph.value_info, *graph.input, *graph.output)
    }

    replacements: dict[str, list[onnx.NodeProto]] = {}
    changes: Counter = Counter()
    for layer in range(spec.decoder_layers):
        cross = f"{spec.decoder_prefix}/decoder/layers.{layer}/cross_attn"
        _rewrite_values(graph, nodes, producers, consumers, values, cross, spec, replacements, changes)
        _fold_offsets(graph, nodes, consumers, values, initializers, cross, replacements, changes)
        if per_scale_sum:
            _per_scale_sum(graph, nodes, producers, shapes, cross, spec, replacements, changes)

    replace_nodes(model, replacements)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    model = onnx.utils.Extractor(model).extract_model(
        [value.name for value in graph.input], [value.name for value in graph.output]
    )
    onnx.checker.check_model(model)
    return model, dict(changes)


__all__ = ["POINTS", "repack_attention"]
