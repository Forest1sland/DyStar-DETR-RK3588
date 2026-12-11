"""ONNX graph-rewrite passes used by the RK3588 build."""

from __future__ import annotations

from .attention import repack_attention
from .decoder import DECODER_MODES, cut_decoder
from .neck import RECIPROCAL_MODES, cut_prefix, project_before_upsample, split_p2_projection
from .simam import approximate_reciprocal, fold_spatial_statistics
from .spec import VISDRONE, ModelSpec

__all__ = [
    "DECODER_MODES",
    "RECIPROCAL_MODES",
    "VISDRONE",
    "ModelSpec",
    "approximate_reciprocal",
    "cut_decoder",
    "cut_prefix",
    "fold_spatial_statistics",
    "project_before_upsample",
    "repack_attention",
    "split_p2_projection",
]
