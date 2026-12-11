"""DyStar-DETR deployment toolkit.

Public entry points are re-exported here so that downstream scripts only need a
single import surface::

    from dystar import cut_prefix, cut_decoder, compile_prefix, compile_decoder

Every function in this package operates on ONNX graphs or RKNN artefacts; none
of them requires a GPU or the training framework.
"""

from __future__ import annotations

from .graph.decoder import DECODER_MODES, cut_decoder
from .graph.neck import cut_prefix
from .graph.spec import ModelSpec, VISDRONE

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DECODER_MODES",
    "ModelSpec",
    "VISDRONE",
    "cut_decoder",
    "cut_prefix",
]
