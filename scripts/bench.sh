#!/usr/bin/env bash
# End-to-end pipeline benchmark.
#
#   IMAGES=list.txt PREFIX=build/prefix_hybrid.rknn DECODER=build/decoder_fp16.rknn \
#   WORKERS=3 scripts/bench.sh
set -euo pipefail

PIPE=${PIPE:-runtime/build/rtdetr_pipeline}
IMAGES=${IMAGES:-list.txt}
PREFIX=${PREFIX:-build/prefix_hybrid.rknn}
DECODER=${DECODER:-build/decoder_fp16.rknn}
WORKERS=${WORKERS:-3}
FRAMES=${FRAMES:-200}
WARMUP=${WARMUP:-20}

export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-$HOME/opencl_shim:$LD_LIBRARY_PATH}
export RTDETR_STRETCH=1
export RTDETR_PACKED_BRIDGE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

echo "== throughput: ${WORKERS} NPU worker(s) =="
"$PIPE" --prefix "$PREFIX" --decoder "$DECODER" --images "$IMAGES" \
    -n "$WORKERS" --cores split --frames "$FRAMES" --warmup "$WARMUP"

echo "== single-frame latency (serial) =="
"$PIPE" --prefix "$PREFIX" --decoder "$DECODER" --images "$IMAGES" \
    -n "$WORKERS" --cores split --latency
