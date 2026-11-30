#!/usr/bin/env bash
set -euo pipefail

SDK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-${SDK_DIR}/build/deps/onnxruntime}"
CXX="${CXX:-aarch64-linux-gnu-g++}"
CROSS_FLAGS=()
if [[ -n "${CROSS_SYSROOT:-}" ]]; then
  CROSS_FLAGS+=("--sysroot=${CROSS_SYSROOT}")
fi
if [[ ! -r "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so" ]]; then
  echo "Run python3 scripts/fetch-cpu-frontend.py or set ONNXRUNTIME_ROOT." >&2
  exit 2
fi
mkdir -p "${SDK_DIR}/build"
"${CXX}" "${CROSS_FLAGS[@]}" -std=c++17 -O3 -fPIC -shared \
  -I"${SDK_DIR}/driver/ns/include" -I"${ONNXRUNTIME_ROOT}/include" \
  "${SDK_DIR}/driver/ns/src/fastenhance_c_api.cpp" \
  "${SDK_DIR}/driver/ns/src/fastenhancer.cpp" \
  "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so" \
  -Wl,-soname,libfastenhance.so -o "${SDK_DIR}/build/libfastenhance.so"
cp -L -- "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so" "${SDK_DIR}/build/libonnxruntime.so.1"
echo "Built ${SDK_DIR}/build/libfastenhance.so"
