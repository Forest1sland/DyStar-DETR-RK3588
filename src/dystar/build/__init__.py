"""RKNN compilation entry points for the two-model pipeline."""

from __future__ import annotations

from .decoder import OP_TARGET, compile_decoder
from .prefix import compile_prefix

__all__ = ["OP_TARGET", "compile_decoder", "compile_prefix"]
