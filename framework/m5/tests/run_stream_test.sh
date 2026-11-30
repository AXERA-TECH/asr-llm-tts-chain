#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
temporary="$(mktemp -d)"
trap 'rm -rf -- "${temporary}"' EXIT
"${CXX:-g++}" -std=c++17 -ffunction-sections -fdata-sections \
    -I"${ROOT}/framework" -I"${ROOT}/driver/ns/include" \
    -I"${ROOT}/driver/vad/include" -I"${ROOT}/driver/asr/sensevoice/include" \
    -I"${ROOT}/driver/campplus/include" \
    "${ROOT}/framework/m5/tests/stream_test.cpp" "${ROOT}/driver/campplus/src/campplus.cpp" \
    "${ROOT}/framework/configui/apm-config.cpp" -Wl,--gc-sections -ldl -pthread \
    -o "${temporary}/stream-test"
"${CXX:-g++}" -shared -fPIC -x c++ -o "${temporary}/asr.so" - <<'CPP'
#include <cstring>
extern "C" void* AX_ASR_Init(int, const char*) { return (void*)1; }
extern "C" void AX_ASR_Uninit(void*) {}
extern "C" int AX_ASR_RunFile(void*, const char*, const char*, char** result) {
  *result = strdup("test input");
  return 0;
}
CPP
wetext_library="${WETEXT_TEST_LIBRARY:-${ROOT}/build/wetext-host/libwetext_processor_c.so}"
wetext_models="${WETEXT_TEST_MODELS:-${ROOT}/models-for-asr-chain/tts/wetext}"
wetext_args=()
if [[ -s "${wetext_library}" || "${1:-}" == "--wetext" ]]; then
    wetext_args=("${wetext_library}" "${wetext_models}")
fi
timeout 15 "${temporary}/stream-test" "${temporary}" \
    "${ROOT}/framework/m5/tests/fake_worker.py" "${temporary}/asr.so" \
    "${ROOT}/config/sdk-config.yaml" "${wetext_args[@]}"
