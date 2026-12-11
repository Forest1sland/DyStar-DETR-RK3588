"""Compile Model B (RT-DETR decoder) as a pure-FP16 NPU/GPU graph.

The decoder is *not* quantised.  Two reasons, both measured on the board:

* ``GridSample`` has no INT8 kernel; RKNN would either fall back to the CPU or
  expand it into a chain of Gather/Scatter ops that is 4-5x slower.
* A full ``w8a8`` decoder compiles but crashes at ``rknn_run`` with
  ``std::out_of_range: map::at``, because the attention masks and the
  multi-scale offsets share quantisation parameters that the toolkit cannot
  reconcile.

``op_target`` therefore pins ``GridSample`` to the Mali GPU and the elementwise
``Mul`` of the attention weights to the NPU.  The two ``disable_rules`` keep the
toolkit from rewriting the 4D multiply and from fusing a Mul into a GEMM, both
of which change the tensor rank in a way the runtime bridge cannot undo.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from ..graph.common import require

BUILD_ID = "dystar-v1"
OP_TARGET = {"GridSample": "gpu", "Mul": "npu"}
DISABLE_RULES = ["squeeze_nd_mul", "fuse_mul_into_gemm"]


@contextmanager
def _chdir(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def compile_decoder(
    decoder_onnx: Path,
    output_rknn: Path,
    *,
    scratch: Path | None = None,
    optimization_level: int = 0,
    build_id: str = BUILD_ID,
) -> Path:
    """Compile Model B without quantisation and export ``decoder_fp16.rknn``."""
    from rknn.api import RKNN

    decoder_onnx, output_rknn = Path(decoder_onnx).resolve(), Path(output_rknn).resolve()
    output_rknn.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(scratch or output_rknn.parent).resolve()
    scratch.mkdir(parents=True, exist_ok=True)

    with _chdir(scratch):
        compiler = RKNN(verbose=True)
        try:
            require(
                compiler.config(
                    target_platform="rk3588",
                    optimization_level=optimization_level,
                    op_target=dict(OP_TARGET),
                    disable_rules=list(DISABLE_RULES),
                    custom_string=build_id,
                ),
                "configure decoder",
            )
            require(compiler.load_onnx(model=str(decoder_onnx)), "load decoder ONNX")
            require(compiler.build(do_quantization=False), "build decoder")
            require(compiler.export_rknn(str(output_rknn)), "export decoder")
        finally:
            compiler.release()
    return output_rknn


__all__ = ["BUILD_ID", "DISABLE_RULES", "OP_TARGET", "compile_decoder"]
