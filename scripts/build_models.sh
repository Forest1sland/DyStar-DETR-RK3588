#!/usr/bin/env bash
# Build both RKNN artefacts from a full ONNX export.
#
#   ONNX=best.onnx CALIB=datasets/VisDrone2019-DET-train/images scripts/build_models.sh
#
# Requires rknn-toolkit2 2.5.0 on an x86_64 Linux host.
set -euo pipefail

ONNX=${ONNX:-best.onnx}
CALIB=${CALIB:-datasets/VisDrone2019-DET-train/images}
OUT=${OUT:-build}
COUNT=${COUNT:-32}
BUILD_ID=${BUILD_ID:-dystar-v1}

mkdir -p "$OUT/prefix_work"

echo "== Model A: neck rewrite + cut =="
dystar prefix "$ONNX" --output "$OUT/prefix.onnx" --reciprocal npu --split-p2

echo "== Model A: hybrid w8a8 + FP16 SimAM =="
dystar compile-prefix "$OUT/prefix.onnx" \
    --output "$OUT/prefix_hybrid.rknn" \
    --work "$OUT/prefix_work" \
    --calibration-images "$CALIB" \
    --calibration-count "$COUNT" \
    --build-id "$BUILD_ID"

echo "== Model B: decoder cut (reference) =="
dystar decoder "$ONNX" --output "$OUT/decoder.onnx" --mode reference

echo "== Model B: FP16 compile =="
dystar compile-decoder "$OUT/decoder.onnx" \
    --output "$OUT/decoder_fp16.rknn" \
    --build-id "$BUILD_ID"

ls -l "$OUT"/*.rknn
