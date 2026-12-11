"""Dump raw decoder predictions for every image in a list, for COCO evaluation.

Usage::

    python tools/dump_predictions.py model.onnx val548.txt predictions.raw
    dystar eval predictions.raw --images val548.txt ...

The preprocessing mirrors the board exactly: BGR->RGB, direct resize to
640x640 (stretch, no letterbox), scale to [0,1], NCHW float32.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="full ONNX export (images -> [1,Q,4+nc])")
    parser.add_argument("images", type=Path, help="one image path per line")
    parser.add_argument("output", type=Path, help="destination .raw file")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def load_image(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = image.astype(np.float32) / 255.0
    return tensor.transpose(2, 0, 1)[None]


def main() -> None:
    args = parse_args()
    import onnxruntime as ort

    paths = [Path(line.strip()) for line in args.images.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if not paths:
        raise SystemExit("empty image list")

    session = ort.InferenceSession(
        str(args.model), _session_options(args.threads), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    blocks = []
    for index, path in enumerate(paths, start=1):
        tensor = load_image(path, args.size)
        blocks.append(session.run([output_name], {input_name: tensor})[0].reshape(-1).astype(np.float32))
        if index % 50 == 0:
            print(f"{index}/{len(paths)}", flush=True)

    stacked = np.stack(blocks)
    stacked.tofile(args.output)
    print(f"wrote {args.output}: {stacked.shape} {stacked.dtype}")


def _session_options(threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


if __name__ == "__main__":
    main()
