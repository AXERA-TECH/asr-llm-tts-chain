#!/usr/bin/env bash
# Prepare the native WeTextProcessing runtime and its Chinese/English TN graphs.
set -euo pipefail

SDK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${SDK_DIR}/build"
SOURCE="${BUILD_DIR}/deps/wetext-source"
MODELS="${SDK_DIR}/models-for-asr-chain/tts/wetext"
REVISION=94ab845bc83330a4819a799831462d6f7a7b93ab
WETEXT_MODE="${1:---arm64}"
if [[ "$#" -gt 1 || ( "${WETEXT_MODE}" != "--arm64" && "${WETEXT_MODE}" != "--host" ) ]]; then
    echo "Usage: $0 [--arm64 | --host]" >&2
    exit 2
fi

mkdir -p "${SOURCE}" "${MODELS}"
if [[ ! -d "${SOURCE}/.git" ]]; then
    git -C "${SOURCE}" init --quiet
fi
if [[ "$(git -C "${SOURCE}" rev-parse --verify HEAD 2>/dev/null || true)" != "${REVISION}" ]]; then
    git -C "${SOURCE}" fetch --depth=1 https://github.com/wenet-e2e/WeTextProcessing.git "${REVISION}"
    git -C "${SOURCE}" checkout --detach FETCH_HEAD
fi

if [[ "${WETEXT_MODE}" == "--host" ]]; then
    WETEXT_BUILD="${BUILD_DIR}/wetext-native"
    WETEXT_OUTPUT="${BUILD_DIR}/wetext-host"
    CMAKE_TOOLCHAIN=("-DCMAKE_C_COMPILER=${HOST_CC:-cc}" "-DCMAKE_CXX_COMPILER=${HOST_CXX:-c++}")
else
    WETEXT_BUILD="${BUILD_DIR}/wetext-arm64"
    WETEXT_OUTPUT="${BUILD_DIR}"
    WETEXT_CXX="${CXX:-aarch64-linux-gnu-g++}"
    CMAKE_TOOLCHAIN=(
        -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64
        "-DCMAKE_C_COMPILER=${CC:-${WETEXT_CXX%++}cc}" "-DCMAKE_CXX_COMPILER=${WETEXT_CXX}"
        -DCMAKE_DISABLE_FIND_PACKAGE_Unwind=ON
    )
    if [[ -n "${CROSS_SYSROOT:-}" ]]; then
        CMAKE_TOOLCHAIN+=("-DCMAKE_SYSROOT=$(realpath "${CROSS_SYSROOT}")")
    fi
    for dependency in openfst glog gflags; do
        downloaded="${BUILD_DIR}/wetext-native/_deps/${dependency}-src"
        if [[ -d "${downloaded}" ]]; then
            CMAKE_TOOLCHAIN+=("-DFETCHCONTENT_SOURCE_DIR_${dependency^^}=${downloaded}")
        fi
    done
fi

cmake -S "${SOURCE}/runtime" -B "${WETEXT_BUILD}" "${CMAKE_TOOLCHAIN[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
cmake --build "${WETEXT_BUILD}" --target wetext_processor_c --parallel "${JOBS:-4}"

temporary="$(mktemp -d "${BUILD_DIR}/.wetext.XXXXXX")"
trap 'rm -rf -- "${temporary}"' EXIT
graphs=(zh_tn_tagger.fst zh_tn_verbalizer.fst en_tn_tagger.fst en_tn_verbalizer.fst)
WETEXT_MODELS_VERSION="${REVISION} pynini=2.1.7 preserve-erhua-and-interjections"
graphs_ready=true
for graph in "${graphs[@]}"; do
    [[ -s "${MODELS}/${graph}" ]] || graphs_ready=false
done
if [[ "${graphs_ready}" == false ||
      "$(cat "${MODELS}/.prepared-version" 2>/dev/null || true)" != "${WETEXT_MODELS_VERSION}" ]]; then
    uv venv --allow-existing "${BUILD_DIR}/deps/wetext-python"
    wetext_python="${BUILD_DIR}/deps/wetext-python/bin/python"
    uv pip install --python "${wetext_python}" "pynini==2.1.7" "importlib_resources==6.5.2"
    PYTHONPATH="${SOURCE}" "${wetext_python}" - "${temporary}" <<'PY'
import sys
from pathlib import Path

from tn.chinese.normalizer import Normalizer as ChineseNormalizer
from tn.english.normalizer import Normalizer as EnglishNormalizer

output = Path(sys.argv[1])
for language, normalizer in (
    ("zh", ChineseNormalizer(cache_dir=False, remove_erhua=False, remove_interjections=False)),
    ("en", EnglishNormalizer(cache_dir=False)),
):
    normalizer.tagger.write(str(output / f"{language}_tn_tagger.fst"))
    normalizer.verbalizer.write(str(output / f"{language}_tn_verbalizer.fst"))
PY
    for graph in "${graphs[@]}"; do
        [[ -s "${temporary}/${graph}" ]]
        mv -- "${temporary}/${graph}" "${MODELS}/${graph}"
    done
    printf '%s\n' "${WETEXT_MODELS_VERSION}" > "${MODELS}/.prepared-version"
fi

{
    printf 'WeTextProcessing %s\n\n' "${REVISION}"
    cat "${SOURCE}/LICENSE"
    for entry in openfst/COPYING glog/COPYING gflags/COPYING.txt; do
        dependency="${entry%%/*}"
        license="${entry#*/}"
        for source_dir in "${WETEXT_BUILD}" "${BUILD_DIR}/wetext-native"; do
            license_file="${source_dir}/_deps/${dependency}-src/${license}"
            [[ -r "${license_file}" ]] && break
        done
        printf '\n\n%s\n\n' "${dependency}"
        cat "${license_file}"
    done
} > "${temporary}/wetext-notices.txt"
mkdir -p "${WETEXT_OUTPUT}"
install -m 0644 "${WETEXT_BUILD}/processor/libwetext_processor_c.so" "${temporary}/libwetext_processor_c.so"
mv -- "${temporary}/libwetext_processor_c.so" "${temporary}/wetext-notices.txt" "${WETEXT_OUTPUT}/"
printf 'WeTextProcessing runtime installed in %s\nNormalization graphs installed in %s\n' \
    "${WETEXT_OUTPUT}" "${MODELS}"
