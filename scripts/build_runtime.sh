#!/usr/bin/env bash
# Compile the board runtime and print the environment needed to run it.
set -euo pipefail

BUILD=${BUILD:-runtime/build}
cmake -S runtime -B "$BUILD" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j8

cat <<'EOF'

Built. Before running:

  export LD_LIBRARY_PATH=$HOME/opencl_shim:$LD_LIBRARY_PATH
  export RTDETR_STRETCH=1
  export RTDETR_PACKED_BRIDGE=1
  export OMP_NUM_THREADS=4

EOF
