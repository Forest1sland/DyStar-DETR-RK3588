"""Calibration image selection for the hybrid-quantised prefix."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_calibration_list(image_dir: Path, output: Path, count: int = 32) -> Path:
    """Pick ``count`` training images at even intervals and write their paths.

    Even sampling matters: VisDrone frames are temporally ordered, so taking the
    first N images would calibrate on a single sequence and shift the activation
    ranges.  ``np.linspace`` spreads the sample over the whole training set.

    The images are passed to ``rknn-toolkit2`` at their original resolution and
    resized by the toolkit, which keeps the calibration transform identical to
    the runtime transform (stretch to 640x640, see docs/05-runtime.md).
    """
    if count < 1:
        raise ValueError("count must be positive")
    images = sorted(Path(image_dir).glob("*.jpg"))
    if len(images) < count:
        raise ValueError(f"At least {count} training JPEGs are required in {image_dir}")
    chosen = [images[i] for i in np.linspace(0, len(images) - 1, count, dtype=int)]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(map(str, chosen)) + "\n", encoding="utf-8")
    return output


__all__ = ["write_calibration_list"]
