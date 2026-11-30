#!/usr/bin/env bash
set -euo pipefail

SDK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${CONFIG:-${1:-${SDK_DIR}/config/sdk-config.yaml}}"
DEFAULT_CONFIG="${DEFAULT_CONFIG:-${2:-${SDK_DIR}/config/default-config.yaml}}"

if [[ ! -f "${DEFAULT_CONFIG}" ]]; then
    echo "默认配置不存在：${DEFAULT_CONFIG}" >&2
    exit 1
fi

mkdir -p "$(dirname "${CONFIG_PATH}")"
if [[ ! -e "${CONFIG_PATH}" ]]; then
    cp -- "${DEFAULT_CONFIG}" "${CONFIG_PATH}"
    chmod u+w "${CONFIG_PATH}"
    echo "已从默认配置创建：${CONFIG_PATH}"
    exit 0
fi
if [[ ! -f "${CONFIG_PATH}" || -L "${CONFIG_PATH}" ]]; then
    echo "配置必须是普通文件且不能是符号链接：${CONFIG_PATH}" >&2
    exit 1
fi

# Add the ASR filter and TTS backlog controls without replacing board audio,
# voice or generation settings. Only the obsolete factory assistant prompt
# is upgraded; a user-written system prompt is preserved.
temporary="$(mktemp "${CONFIG_PATH}.migrate.XXXXXX")"
trap 'rm -f "${temporary}"' EXIT
awk '
  function wanted(section, key) {
    return (section == "llm" && (key == "min_asr_characters" || key == "max_asr_punctuation_ratio")) ||
      (section == "hojo_tts" && (key == "min_chinese_characters" || key == "min_english_words" ||
        key == "backlog_threshold" || key == "notice_dir")) ||
      (section == "m5_tts" && (key == "text_normalization" || key == "normalizer_library" ||
        key == "normalizer_model_dir"))
  }
  function flush(section, i, key) {
    for (i = 1; i <= counts[section]; ++i) {
      key = keys[section, i]
      if (!seen[section, key]) print defaults[section, key]
    }
  }
  FNR == NR {
    if ($0 ~ /^[a-z0-9_]+[[:blank:]]*:/) { section = $0; sub(/[[:blank:]]*:.*/, "", section) }
    if ($0 ~ /^  [a-z0-9_]+:/) {
      key = $1; sub(/:$/, "", key)
      if (wanted(section, key)) {
        keys[section, ++counts[section]] = key
        defaults[section, key] = $0
      }
      if (section == "llm" && key == "system_prompt") system_prompt = $0
    }
    next
  }
  FNR == 1 { section = "" }
  /^[a-z0-9_]+[[:blank:]]*:/ {
    flush(section)
    section = $0; sub(/[[:blank:]]*:.*/, "", section)
  }
  /^  [a-z0-9_]+:/ {
    key = $1; sub(/:$/, "", key)
    seen[section, key] = 1
  }
  section == "llm" && /^  system_prompt: *"?你是一个乐于助人的助手。"? *$/ {
    if (system_prompt != "") { print system_prompt; next }
  }
  { print }
  END { flush(section) }
' "${DEFAULT_CONFIG}" "${CONFIG_PATH}" >"${temporary}"
if ! cmp -s "${CONFIG_PATH}" "${temporary}"; then
    backup="${CONFIG_PATH}.pre-runtime-fixes.bak"
    [[ -e "${backup}" ]] || cp -p -- "${CONFIG_PATH}" "${backup}"
    chmod --reference="${CONFIG_PATH}" "${temporary}"
    mv -f -- "${temporary}" "${CONFIG_PATH}"
    echo "已补齐 ASR/TTS 配置并更新旧版默认提示词：${CONFIG_PATH}（备份：${backup}）"
else
    rm -f -- "${temporary}"
fi
trap - EXIT

# Upgrade the removed TTS profile to M5, preserving explicit Hojo selections
# and any existing M5 settings. Older Hojo-only configs get a disabled M5 profile.
if grep -Eq '^cute_tts[[:blank:]]*:' "${CONFIG_PATH}" ||
   { ! grep -Eq '^m5_tts[[:blank:]]*:' "${CONFIG_PATH}" &&
     grep -Eq '^hojo_tts[[:blank:]]*:' "${CONFIG_PATH}"; }; then
    temporary="$(mktemp "${CONFIG_PATH}.migrate.XXXXXX")"
    trap 'rm -f "${temporary}"' EXIT
    awk '
      function section_name(line) {
        sub(/[[:blank:]]*:.*/, "", line)
        return line
      }
      FNR == NR {
        if ($0 ~ /^[a-z0-9_]+[[:blank:]]*:/) section = section_name($0)
        if (section == "m5_tts" && ($0 ~ /^m5_tts:/ || $0 ~ /^  [a-z0-9_]+:/))
          defaults[++count] = $0
        next
      }
      FNR == 1 { section = "" }
      /^[a-z0-9_]+[[:blank:]]*:/ {
        section = section_name($0)
        if (section == "m5_tts") m5_header = FNR
        if (section == "cute_tts") next
      }
      section == "cute_tts" && /^[[:blank:]]+[^[:blank:]#]/ {
        if (tolower($0) ~ /^[[:blank:]]+enabled[[:blank:]]*:[[:blank:]]*(true|\047true\047|"true")[[:space:]]*(#.*)?$/)
          use_m5 = 1
        next
      }
      section == "m5_tts" && /^[[:blank:]]+[a-z0-9_]+[[:blank:]]*:/ {
        if (m5_indent == "") m5_indent = substr($0, 1, match($0, /[^[:blank:]]/) - 1)
        if ($0 ~ /^[[:blank:]]+enabled[[:blank:]]*:/) m5_enabled_line = FNR
      }
      { lines[FNR] = $0 }
      END {
        if (!m5_header && !count) exit 42
        enabled = (use_m5 ? "true" : "false")
        if (m5_indent == "") m5_indent = "  "
        for (i = 1; i <= FNR; ++i) {
          if (!(i in lines)) continue
          line = lines[i]
          if (use_m5 && i == m5_enabled_line) {
            comment = (match(line, /#/) ? " " substr(line, RSTART) : "")
            sub(/:.*/, ": true", line)
            line = line comment
          }
          print line
          if (use_m5 && i == m5_header && !m5_enabled_line) print m5_indent "enabled: true"
        }
        if (!m5_header) {
          for (i = 1; i <= count; ++i)
            print (defaults[i] ~ /^  enabled:/ ? "  enabled: " enabled : defaults[i])
        }
      }
    ' "${DEFAULT_CONFIG}" "${CONFIG_PATH}" >"${temporary}"
    backup="${CONFIG_PATH}.pre-m5-default.bak"
    [[ -e "${backup}" ]] || cp -p -- "${CONFIG_PATH}" "${backup}"
    chmod --reference="${CONFIG_PATH}" "${temporary}"
    mv -f -- "${temporary}" "${CONFIG_PATH}"
    trap - EXIT
    echo "已迁移 M5-TTS 配置（备份：${backup}）"
fi

# Upgrade Hojo only for the stock model path, leaving custom model selections explicit.
if grep -Eq '^[[:space:]]+model_path:[[:space:]]+models-for-asr-chain/tts/hojo/models[[:space:]]*$' "${CONFIG_PATH}"; then
    temporary="$(mktemp "${CONFIG_PATH}.migrate.XXXXXX")"
    trap 'rm -f "${temporary}"' EXIT
    awk '
      /^[a-z0-9_]+[[:blank:]]*:/ { hojo = ($0 ~ /^hojo_tts[[:blank:]]*:/) }
      hojo && /^  model_path: / { sub("tts/hojo/models", "tts/hojo-npu1/models") }
      hojo && /^  npu_core:/ { $0 = "  npu_core: 0" }
      { print }
    ' "${CONFIG_PATH}" >"${temporary}"
    backup="${CONFIG_PATH}.pre-hojo-npu1.bak"
    [[ -e "${backup}" ]] || cp -p -- "${CONFIG_PATH}" "${backup}"
    chmod --reference="${CONFIG_PATH}" "${temporary}"
    mv -f -- "${temporary}" "${CONFIG_PATH}"
    trap - EXIT
fi

# Upgrade factory model paths while preserving custom model paths.
temporary="$(mktemp "${CONFIG_PATH}.migrate.XXXXXX")"
trap 'rm -f "${temporary}"' EXIT
awk '
  /^[a-z0-9_]+[[:blank:]]*:/ { m5 = ($0 ~ /^m5_tts[[:blank:]]*:/) }
  m5 && /^[[:blank:]]+(model_path|prompt_wav)[[:blank:]]*:/ {
    value = $0
    sub(/^[^:]*:[[:blank:]]*/, "", value)
    sub(/[[:blank:]]*#.*$/, "", value)
    sub(/[[:space:]]+$/, "", value)
    if (value ~ /^".*"$/ || value ~ /^\047.*\047$/) value = substr(value, 2, length(value) - 2)
    if ($0 ~ /^[[:blank:]]+model_path/ && value ~ /^models-for-asr-chain\/tts\/m5(-npu1)?\/models$/)
      sub(/tts\/m5(-npu1)?\/models/, "tts/m5-npu1-int8/models")
    if ($0 ~ /^[[:blank:]]+prompt_wav/ && value == "models-for-asr-chain/tts/m5/samples/aslp_default_voice.wav")
      sub(/tts\/m5\/samples\//, "tts/m5-npu1-int8/samples/")
  }
  { print }
' "${CONFIG_PATH}" | sed \
    -e 's@models-for-asr-chain/ns/fastenhance/fastenhance_48k.axmodel@driver/cpu/models/fastenhance_48k.onnx@' \
    -e 's@models-for-asr-chain/kws/artifacts/ax650/kws_75k_npu1.axmodel@driver/cpu/models/kws_75k_streaming.onnx@' \
    -e 's@models-for-asr-chain/vad/ten-vad/ten-vad.axmodel@driver/cpu/models/ten-vad.onnx@' \
    -e 's@driver/vad/lib/libten_vad.so@build/libten-vad-cpu.so@' >"${temporary}"
if ! cmp -s "${CONFIG_PATH}" "${temporary}"; then
    backup="${CONFIG_PATH}.pre-m5-npu1-int8.bak"
    [[ -e "${backup}" ]] || cp -p -- "${CONFIG_PATH}" "${backup}"
    chmod --reference="${CONFIG_PATH}" "${temporary}"
    mv -f -- "${temporary}" "${CONFIG_PATH}"
    echo "已更新 CPU 前端和 M5-TTS NPU1 模型路径（备份：${backup}）"
else
    rm -f -- "${temporary}"
fi
trap - EXIT

# Older deployments predate KWS. Preserve all board-specific values and only
# insert the complete top-level KWS section from the current default config.
if grep -Eq '^kws[[:blank:]]*:[[:space:]]*(#.*)?$' "${CONFIG_PATH}"; then
    echo "配置无需迁移：${CONFIG_PATH}"
    exit 0
fi

backup="${CONFIG_PATH}.pre-kws.bak"
if [[ ! -e "${backup}" ]]; then
    cp -p -- "${CONFIG_PATH}" "${backup}"
fi

temporary="$(mktemp "${CONFIG_PATH}.migrate.XXXXXX")"
trap 'rm -f "${temporary}"' EXIT
awk '
  FNR == NR {
    if ($0 ~ /^kws:[[:space:]]*$/) capture = 1
    else if (capture && $0 ~ /^[^[:space:]#][^:]*:[[:space:]]*/) capture = 0
    if (capture) block = block $0 ORS
    next
  }
  !inserted && /^vad:[[:space:]]*$/ {
    if (block == "") exit 42
    printf "%s", block
    inserted = 1
  }
  { print }
  END {
    if (!inserted) {
      if (block == "") exit 42
      printf "\n%s", block
    }
  }
' "${DEFAULT_CONFIG}" "${CONFIG_PATH}" >"${temporary}"
chmod --reference="${CONFIG_PATH}" "${temporary}"
mv -f -- "${temporary}" "${CONFIG_PATH}"
trap - EXIT
echo "已补齐 KWS 配置：${CONFIG_PATH}（备份：${backup}）"
