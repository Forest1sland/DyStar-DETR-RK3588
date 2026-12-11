"""Static description of the exported DyStar-DETR graph.

The constants below are *not* free parameters: every one of them is baked into
the ONNX export and referenced by name from both the graph-rewrite passes and
the C++ runtime.  They are collected here so that a change of input resolution,
query count or decoder depth is a single-file edit instead of a search-and-
replace across the toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    """Shape and naming contract of one exported DyStar-DETR model."""

    name: str
    input_size: int
    num_classes: int
    queries: int
    decoder_layers: int
    channels: int = 256
    heads: int = 8
    feature_sizes: tuple[int, ...] = (160, 80, 40, 20)
    #: ONNX node names of the four neck outputs handed over to the decoder.
    frontier: tuple[str, ...] = (
        "/model.16/Mul_1_output_0",
        "/model.20/Mul_1_output_0",
        "/model.24/Mul_1_output_0",
        "/model.28/Mul_1_output_0",
    )
    #: ONNX sub-graph indices of the six SimAM blocks (see docs/03-graph-rewrite.md).
    neck_blocks: tuple[int, ...] = (8, 12, 16, 20, 24, 28)
    #: (upsample, concat, projection) node indices of the three top-down fusions.
    top_down_fusions: tuple[tuple[int, int, int], ...] = ((5, 6, 7), (9, 10, 11), (13, 14, 15))
    decoder_prefix: str = "/model.29"
    output_name: str = "pred_logits"

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        return (1, 3, self.input_size, self.input_size)

    @property
    def output_shape(self) -> tuple[int, int, int]:
        return (1, self.queries, 4 + self.num_classes)

    @property
    def num_tokens(self) -> int:
        """Total encoder tokens fed to the decoder (P2 dominates)."""
        return sum(size * size for size in self.feature_sizes)

    def level_name(self, index: int) -> str:
        return f"P{index + 2}"


VISDRONE = ModelSpec(
    name="dystar-detr-s3-p2",
    input_size=640,
    num_classes=10,
    queries=300,
    decoder_layers=3,
)

__all__ = ["ModelSpec", "VISDRONE"]
