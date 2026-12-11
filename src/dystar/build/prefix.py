"""Compile Model A (backbone + neck) with hybrid INT8/FP16 quantisation.

Quantisation strategy
---------------------
* Everything is calibrated as ``w8a8`` with per-channel scales, because the
  StarNet blocks are depthwise/pointwise convolutions whose activation range
  varies strongly per output channel.
* The six SimAM sub-graphs are declared ``custom_hybrid`` in FP16.  Their
  output is a sigmoid gate multiplied into the feature map; quantising the gate
  to 8 bits collapses small activations to zero and costs several mAP points.
* ``optimization_level=3`` lets the toolkit fuse the neck aggressively.  It is
  safe here because the prefix has no dynamic shapes and no GridSample.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from ..graph.common import require
from .calibration import write_calibration_list

BUILD_ID = "dystar-v1"
HYBRID_ARTIFACTS = ("prefix.model", "prefix.data", "prefix.quantization.cfg")


@contextmanager
def _chdir(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _configure(rknn, build_id: str) -> None:
    require(
        rknn.config(
            target_platform="rk3588",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            optimization_level=3,
            quantized_dtype="w8a8",
            quantized_method="channel",
            custom_string=build_id,
        ),
        "configure prefix",
    )


def compile_prefix(
    prefix_onnx: Path,
    output_rknn: Path,
    workdir: Path,
    fp16_blocks: list[list[str]],
    *,
    calibration_images: Path,
    calibration_count: int = 32,
    build_id: str = BUILD_ID,
) -> Path:
    """Run ``hybrid_quantization_step1/step2`` and export ``prefix_hybrid.rknn``."""
    from rknn.api import RKNN

    prefix_onnx, output_rknn, workdir = (
        Path(prefix_onnx).resolve(),
        Path(output_rknn).resolve(),
        Path(workdir).resolve(),
    )
    workdir.mkdir(parents=True, exist_ok=True)
    with _chdir(workdir):
        listed = write_calibration_list(calibration_images, workdir / "calibration.txt", calibration_count)

        compiler = RKNN(verbose=True)
        try:
            _configure(compiler, build_id)
            require(compiler.load_onnx(model=str(prefix_onnx)), "load prefix ONNX")
            require(
                compiler.hybrid_quantization_step1(
                    dataset=str(listed), proposal=False, custom_hybrid=fp16_blocks
                ),
                "calibrate prefix",
            )
        finally:
            compiler.release()

        missing = [name for name in HYBRID_ARTIFACTS if not (workdir / name).is_file()]
        if missing:
            raise RuntimeError(f"hybrid_quantization_step1 did not produce {missing}")

        compiler = RKNN(verbose=True)
        try:
            require(
                compiler.hybrid_quantization_step2(*HYBRID_ARTIFACTS), "compile prefix"
            )
            require(compiler.export_rknn(str(output_rknn)), "export prefix")
        finally:
            compiler.release()
    return output_rknn


__all__ = ["BUILD_ID", "compile_prefix"]
