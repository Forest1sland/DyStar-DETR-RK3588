"""Small helpers shared by the graph-rewrite passes."""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def tensor_shape(value_info: onnx.ValueInfoProto) -> tuple[int, ...]:
    """Return the static shape of a value; empty dimensions are reported as 0."""
    return tuple(dim.dim_value for dim in value_info.type.tensor_type.shape.dim)


def node_map(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    """Index nodes by name and refuse graphs whose names are not unique."""
    nodes = {node.name: node for node in graph.node}
    if len(nodes) != len(graph.node):
        raise ValueError("ONNX graph contains duplicated node names")
    return nodes


def constant_map(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    """Collect initializers, including those serialised as ``Constant`` nodes."""
    values = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attribute in node.attribute:
            if attribute.name == "value":
                values[node.output[0]] = numpy_helper.to_array(attribute.t)
    return values


def add_tensor(graph: onnx.GraphProto, name: str, values, dtype) -> str:
    """Append a constant initializer and return its name."""
    graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
    return name


def add_value_info(graph: onnx.GraphProto, name: str, shape: Iterable[int]) -> None:
    """Declare a static float32 shape so the toolkit can infer downstream layers."""
    graph.value_info.append(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
    )


def replace_nodes(model: onnx.ModelProto, replacements: Mapping[str, list[onnx.NodeProto]]) -> None:
    """Substitute nodes in place; an empty list deletes the matched node."""
    graph = model.graph
    rewritten = [part for node in graph.node for part in replacements.get(node.name, [node])]
    del graph.node[:]
    graph.node.extend(rewritten)


def infer_shapes(model: onnx.ModelProto, *, data_prop: bool = False) -> onnx.ModelProto:
    """Run ONNX shape inference and re-check the model."""
    model = onnx.shape_inference.infer_shapes(model, data_prop=data_prop)
    onnx.checker.check_model(model)
    return model


def require(status: int, action: str) -> None:
    """Turn an ``rknn-toolkit2`` status code into an exception."""
    if status != 0:
        raise RuntimeError(f"RKNN {action} failed with status {status}")


__all__ = [
    "add_tensor",
    "add_value_info",
    "constant_map",
    "infer_shapes",
    "node_map",
    "replace_nodes",
    "require",
    "tensor_shape",
]
