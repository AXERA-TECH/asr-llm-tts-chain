#!/usr/bin/env python3
"""Main Gradio configuration page for the AX8850 audio SDK.

The page intentionally follows the stream order.  WebRTC APM has a dedicated
page (``apm-config-ui.py``) so its many controls remain manageable; both pages
read and atomically update the same sdk-config.yaml document.
"""

from __future__ import annotations

import argparse
import os
import socket
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE.parents[1] / "config" / "sdk-config.yaml"
FACTORY_DEFAULT_CONFIG = HERE.parents[1] / "config" / "default-config.yaml"
SDK_DIR = HERE.parents[1]
NPU1_LOCK = "/tmp/ax-audio-sdk-npu1.lock"
NPU2_LOCK = "/tmp/ax-audio-sdk-npu2.lock"

M5_MODEL = "models-for-asr-chain/tts/m5-npu1-int8/models"
M5_PROMPT_WAV = "models-for-asr-chain/tts/m5-npu1-int8/samples/aslp_default_voice.wav"
M5_PROMPT_TEXT = "猪携带该疾病，然后通过蚊子传染给人类。"
M5_OUTPUT_DIR = "/tmp/ax-audio-sdk/m5-output"
HOJO_ENGLISH_VOICES = [
    *((f"{index} · hojo_en_f_{index + 1:02d}", index) for index in range(8)),
    *((f"{index} · hojo_en_m_{index - 7:02d}", index) for index in range(8, 13)),
]
HOJO_CHINESE_VOICES = [("13 · hojo_zh_f_01", 13), ("14 · hojo_zh_f_02", 14)]
HOJO_DEFAULTS = {
    "enabled": False, "runner": "build/hojo-tts-resident",
    "model_path": "models-for-asr-chain/tts/hojo-npu1/models", "npu_lock_file": NPU1_LOCK,
    "english_voice": 9, "chinese_voice": 13, "max_new_tokens": 1600,
    "min_chinese_characters": 20, "min_english_words": 10, "queue_capacity": 0,
    "backlog_threshold": 8, "notice_dir": "models-for-asr-chain/tts/hojo/notices",
    "keep_wav": False, "output_dir": "/tmp/ax-audio-sdk/hojo-output", "playback_gain": 1.0,
}


class _ConfigDumper(yaml.SafeDumper):
    """Emit multiline strings as escaped scalars understood by the C++ parser."""


def _represent_string(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = '"' if "\n" in value or "\r" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_ConfigDumper.add_representer(str, _represent_string)


def _dump(config: dict[str, Any]) -> str:
    return yaml.dump(
        config, Dumper=_ConfigDumper, allow_unicode=True, sort_keys=False
    )


def _read(path: str) -> dict[str, Any]:
    file = Path(path).expanduser()
    if not file.exists():
        return {}
    with file.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ValueError("YAML根节点必须是映射")
    return value


def _save(path: str, config: dict[str, Any]) -> str:
    target = Path(path).expanduser().resolve()
    if target == FACTORY_DEFAULT_CONFIG.resolve():
        raise ValueError("default-config.yaml 是只读默认配置，不能保存覆盖")
    target.parent.mkdir(parents=True, exist_ok=True)
    content = _dump(config)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise
    return content


def _value(config: dict[str, Any], *keys: str, default: Any = "") -> Any:
    value: Any = config
    for key in keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key, default)
    return value


def _same_lock_file(first: str, second: str) -> bool:
    first_path = SDK_DIR / first
    second_path = SDK_DIR / second
    try:
        if first_path.resolve() == second_path.resolve():
            return True
        return first_path.samefile(second_path)
    except FileNotFoundError:
        return False
    except (OSError, RuntimeError) as exc:
        raise gr.Error(f"无法校验 NPU 锁路径：{exc}") from exc


def _controls_from_config(config: dict[str, Any]) -> tuple[Any, ...]:
    """Return controls in the same order as the main page inputs.

    This is intentionally evaluated on every Gradio page load.  The APM page
    writes the same YAML file while the main page process remains alive, so
    values captured only during ``build_ui`` would become stale.
    """
    return (
        _value(config, "audio", "capture", "device", default="default"),
        _value(config, "audio", "capture", "sample_rate_hz", default=48000),
        _value(config, "audio", "capture", "channels", default=1),
        _value(config, "audio", "playback", "device", default="default"),
        _value(config, "fastenhance", "monitor_enabled", default=False),
        _value(config, "fastenhance", "enabled", default=True),
        _value(config, "fastenhance", "model_path", default="driver/cpu/models/fastenhance_48k.onnx"),
        _value(config, "fastenhance", "library", default="build/libfastenhance.so"),
        0,
        _value(config, "kws", "enabled", default=True),
        _value(config, "kws", "model_path", default="driver/cpu/models/kws_75k_streaming.onnx"),
        _value(config, "kws", "frontend_path", default="models-for-asr-chain/kws/artifacts/ax650/frontend.bin"),
        _value(config, "kws", "labels_path", default="models-for-asr-chain/kws/artifacts/ax650/labels.txt"),
        _value(config, "kws", "output_file", default="/tmp/ax-audio-sdk/kws.txt"),
        0,
        _value(config, "kws", "input_buffer_ms", default=500),
        _value(config, "kws", "threshold", default=0.8),
        _value(config, "kws", "stable_frames", default=3),
        _value(config, "kws", "cooldown_ms", default=500),
        _value(config, "vad", "enabled", default=True),
        _value(config, "vad", "library", default="build/libten-vad-cpu.so"),
        _value(config, "vad", "model_path", default="driver/cpu/models/ten-vad.onnx"),
        _value(config, "vad", "threshold", default=0.5),
        _value(config, "vad", "min_speech_ms", default=100),
        _value(config, "vad", "min_segment_seconds", default=3),
        _value(config, "vad", "max_segment_seconds", default=30),
        _value(config, "vad", "trailing_silence_seconds", default=3),
        _value(config, "campplus", "enabled", default=False),
        _value(config, "campplus", "logging_enabled", default=False),
        _value(config, "campplus", "model_path", default="models-for-asr-chain/campplus/campplus.axmodel"),
        _value(config, "campplus", "speaker_table_path", default="/tmp/ax-audio-sdk/speakers.json"),
        _value(config, "campplus", "min_cluster_size", default=4),
        _value(config, "campplus", "merge_cosine", default=0.8),
        _value(config, "campplus", "speaker_match_threshold", default=0.65),
        _value(config, "asr", "enabled", default=True),
        _value(config, "asr", "library", default="driver/asr/sensevoice/lib/libax_asr_api.so"),
        _value(config, "asr", "model_path", default="models-for-asr-chain/asr"),
        _value(config, "asr", "model_type", default="sensevoice"),
        _value(config, "asr", "language", default="zh"),
        _value(config, "output", "text_file", default="/tmp/ax-audio-sdk/transcript.txt"),
        _value(config, "output", "temp_dir", default="/tmp/ax-audio-sdk/segments"),
        _value(config, "output", "mp3_dir", default="/tmp/ax-audio-sdk/mp3"),
        _value(config, "output", "max_mp3_storage_mb", default=512),
        _value(config, "llm", "enabled", default=False),
        _value(config, "llm", "model_path", default="models-for-asr-chain/llm/qwen3-1.7b"),
        _value(config, "llm", "runner", default="build/qwen3-worker"),
        _value(config, "llm", "system_prompt", default="你是一个简洁干练的语音助手，回答中禁止输出任何解释、分析、前缀、引号或思考过程，困难问题难以回答时候可以说不知道。"),
        _value(config, "llm", "translation_mode", default=False),
        _value(config, "llm", "zh_to_en_prompt", default="translate the following text into English："),
        _value(config, "llm", "en_to_zh_prompt", default="以下内容翻译成中文："),
        _value(config, "llm", "dynamic_load", default=False),
        _value(config, "llm", "dynamic_load_pool_size", default=2),
        _value(config, "llm", "memory_guard", default=True),
        _value(config, "llm", "memory_guard_floor_mb", default=128),
        _value(config, "llm", "max_tokens", default=128),
        _value(config, "llm", "temperature", default=0.0),
        _value(config, "llm", "top_p", default=1.0),
        _value(config, "llm", "top_k", default=0),
        _value(config, "llm", "repetition_penalty", default=1.0),
        _value(config, "llm", "frequency_penalty", default=0.0),
        _value(config, "llm", "presence_penalty", default=0.0),
        _value(config, "llm", "thinking_mode", default="disabled"),
        _value(config, "llm", "reset_context", default=True),
        _value(config, "llm", "stream_tokens", default=True),
        _value(config, "llm", "queue_capacity", default=0),
        _value(config, "llm", "output_file", default="/tmp/ax-audio-sdk/llm.txt"),
        _value(config, "llm", "npu_lock_file", default=NPU2_LOCK),
        _value(config, "m5_tts", "enabled", default=False),
        _value(config, "m5_tts", "runner", default="build/m5-tts-worker"),
        _value(config, "m5_tts", "model_path", default=M5_MODEL),
        _value(config, "m5_tts", "prompt_wav", default=M5_PROMPT_WAV),
        _value(config, "m5_tts", "prompt_text", default=M5_PROMPT_TEXT),
        _value(config, "m5_tts", "max_frames", default=250),
        _value(config, "m5_tts", "keep_wav", default=True),
        _value(config, "m5_tts", "output_dir", default=M5_OUTPUT_DIR),
        _value(config, "m5_tts", "playback_gain", default=1.0),
        _value(config, "runtime", "input", default="alsa"),
        _value(config, "runtime", "input_wav", default=""),
        _value(config, "runtime", "file_input_mode", default="realtime"),
        _value(config, "llm", "min_asr_characters", default=5),
        _value(config, "llm", "max_asr_punctuation_ratio", default=0.5),
        _value(config, "m5_tts", "npu_lock_file", default=NPU1_LOCK),
        _value(config, "runtime", "playback_enabled", default=True),
        *(_value(config, "hojo_tts", key, default=default) for key, default in HOJO_DEFAULTS.items()),
    )


def load_values(path_text: str) -> tuple[Any, ...]:
    try:
        config = _read(path_text)
        return (*_controls_from_config(config),
                _dump(config),
                f"已从磁盘加载：{Path(path_text).expanduser().resolve()}")
    except Exception as exc:
        raise gr.Error(f"加载失败：{exc}") from exc


def load_default_values() -> tuple[Any, ...]:
    """Load the immutable factory defaults into the form without saving them."""
    try:
        config = _read(str(FACTORY_DEFAULT_CONFIG))
        if not config:
            raise ValueError(f"默认配置不存在或为空：{FACTORY_DEFAULT_CONFIG}")
        return (
            *_controls_from_config(config),
            _dump(config),
            f"已加载默认配置：{FACTORY_DEFAULT_CONFIG}（尚未保存）",
        )
    except Exception as exc:
        raise gr.Error(f"加载默认配置失败：{exc}") from exc


def _apm_link_javascript(apm_port: int) -> str:
    if not 1 <= apm_port <= 65535:
        raise ValueError("APM 页面端口必须在 1–65535 范围内")
    return f"""
const link = element.querySelector('a');
const target = new URL(window.location.href);
target.port = '{apm_port}';
target.pathname = '/';
target.search = '';
target.hash = '';
link.href = target.toString();
link.title = `打开 ${{target.toString()}}`;
"""


def build_ui(config_path: Path, apm_port: int = 7861) -> gr.Blocks:
    initial = _read(str(config_path))
    with gr.Blocks(title="AX8850 音频 SDK 配置") as app:
        gr.Markdown("# AX8850 音频处理链配置\nCPU 前端处理录音，NPU2 运行 SenseVoice 和 Qwen3，NPU1 运行 TTS 和可选的 CAMPPlus。")
        path = gr.Textbox(label="统一配置文件", value=str(config_path.resolve()))
        with gr.Tab("ALSA 输入/监听"):
            input_source = gr.Radio(
                [("外设输入", "alsa"), ("文件输入", "file")],
                label="输入源",
                value=_value(initial, "runtime", "input", default="alsa"),
            )
            input_wav = gr.Textbox(
                label="测试音频文件路径（PCM S16_LE WAV）",
                value=_value(initial, "runtime", "input_wav", default=""),
                info="采样率不一致时自动转换到录音采样率；文件输入不会打开录音设备。",
            )
            file_input_mode = gr.Radio(
                [("实时模式", "realtime"), ("批量模式", "batch")],
                label="文件输入模式",
                value=_value(initial, "runtime", "file_input_mode", default="realtime"),
                info="实时模式对齐 WAV 时长；批量模式不等待音频时钟。",
            )
            capture_device = gr.Textbox(label="录音设备", value=_value(initial, "audio", "capture", "device", default="default"))
            capture_rate = gr.Dropdown([8000, 16000, 32000, 48000], label="录音采样率", value=_value(initial, "audio", "capture", "sample_rate_hz", default=48000))
            capture_channels = gr.Number(label="录音声道", value=_value(initial, "audio", "capture", "channels", default=1), precision=0)
            playback_device = gr.Textbox(label="ALSA 放音设备", value=_value(initial, "audio", "playback", "device", default="default"))
            playback_enabled = gr.Checkbox(
                label="启用 ALSA 播放", value=_value(initial, "runtime", "playback_enabled", default=True),
                info="控制扬声器输出。关闭后，启用的 TTS 仍会合成并更新最新 WAV。",
            )
            monitor = gr.Checkbox(label="监听 FastEnhance 降噪后的录音", value=_value(initial, "fastenhance", "monitor_enabled", default=False))
            gr.Markdown("APM 参数保持独立页面，保存时仍写入本文件的 `apm` 字段。")
            gr.HTML(
                '<a href="#" target="_blank" rel="noopener">打开 WebRTC APM 专用设置页面</a>',
                js_on_load=_apm_link_javascript(apm_port),
            )
        with gr.Tab("FastEnhance 降噪"):
            enhance_enabled = gr.Checkbox(label="启用 FastEnhance", value=_value(initial, "fastenhance", "enabled", default=True))
            enhance_model = gr.Textbox(label="模型路径", value=_value(initial, "fastenhance", "model_path", default="driver/cpu/models/fastenhance_48k.onnx"))
            enhance_library = gr.Textbox(label="FastEnhance CPU 适配库", value=_value(initial, "fastenhance", "library", default="build/libfastenhance.so"))
            enhance_core = gr.Number(value=0, precision=0, visible=False)
        with gr.Tab("KWS 监听"):
            kws_enabled = gr.Checkbox(
                label="启用KWS监听",
                value=_value(initial, "kws", "enabled", default=True),
                info="独立低优先级线程使用有界队列；拥塞时丢弃 KWS 旧帧，不阻塞音频链路。",
            )
            with gr.Row():
                kws_model = gr.Textbox(label="KWS ONNX（CPU）", value=_value(initial, "kws", "model_path", default="driver/cpu/models/kws_75k_streaming.onnx"))
                kws_frontend = gr.Textbox(label="MFCC 前端系数", value=_value(initial, "kws", "frontend_path", default="models-for-asr-chain/kws/artifacts/ax650/frontend.bin"))
            with gr.Row():
                kws_labels = gr.Textbox(label="类别标签文件", value=_value(initial, "kws", "labels_path", default="models-for-asr-chain/kws/artifacts/ax650/labels.txt"))
                kws_output = gr.Textbox(label="消抖识别输出文件", value=_value(initial, "kws", "output_file", default="/tmp/ax-audio-sdk/kws.txt"))
            with gr.Row():
                kws_core = gr.Number(value=0, precision=0, visible=False)
                kws_buffer = gr.Slider(10, 2000, step=10, label="旁路输入缓冲 (ms)", value=_value(initial, "kws", "input_buffer_ms", default=500))
            gr.Markdown("#### KWS 后处理滤波")
            with gr.Row():
                kws_threshold = gr.Slider(0, 1, step=0.01, label="关键词最低概率", value=_value(initial, "kws", "threshold", default=0.8))
                kws_stable = gr.Slider(1, 50, step=1, label="连续稳定帧数", value=_value(initial, "kws", "stable_frames", default=3))
                kws_cooldown = gr.Slider(1, 60000, step=10, label="触发冷却时间 (ms)", value=_value(initial, "kws", "cooldown_ms", default=500))
            gr.Markdown("仅输出消抖后的关键词；类别 0 silence 与类别 1 unknown 始终不输出。")
        with gr.Tab("低通与 TEN-VAD"):
            vad_enabled = gr.Checkbox(label="启用 TEN-VAD", value=_value(initial, "vad", "enabled", default=True))
            vad_library = gr.Textbox(label="TEN-VAD 动态库", value=_value(initial, "vad", "library", default="build/libten-vad-cpu.so"))
            vad_model = gr.Textbox(label="TEN-VAD ONNX（CPU）", value=_value(initial, "vad", "model_path", default="driver/cpu/models/ten-vad.onnx"))
            vad_threshold = gr.Slider(0, 1, step=0.01, label="VAD 阈值", value=_value(initial, "vad", "threshold", default=0.5))
            with gr.Row():
                min_speech = gr.Number(label="最短语音 (ms)", value=_value(initial, "vad", "min_speech_ms", default=100), precision=0)
                min_segment = gr.Number(label="最短累积 (s)", value=_value(initial, "vad", "min_segment_seconds", default=3))
                max_segment = gr.Number(label="最长累积兜底 (s)", value=_value(initial, "vad", "max_segment_seconds", default=30))
                trailing = gr.Number(label="末尾静音触发 (s)", value=_value(initial, "vad", "trailing_silence_seconds", default=3))
        with gr.Tab("CampPlus 说话人"):
            campplus_enabled = gr.Checkbox(label="启用 CampPlus 说话人识别", value=_value(initial, "campplus", "enabled", default=False),
                                           info="与当前 TTS 共用 NPU1/LITTLE 和 NPU1 锁。")
            campplus_logging = gr.Checkbox(label="输出 CampPlus 聚类详细日志", value=_value(initial, "campplus", "logging_enabled", default=False))
            campplus_model = gr.Textbox(label="CampPlus AX8850 模型", value=_value(initial, "campplus", "model_path", default="models-for-asr-chain/campplus/campplus.axmodel"))
            speaker_table = gr.Textbox(label="长期说话人库（JSON）", value=_value(initial, "campplus", "speaker_table_path", default="/tmp/ax-audio-sdk/speakers.json"))
            with gr.Row():
                min_cluster_size = gr.Number(label="小簇合并/过滤阈值（样本数）", value=_value(initial, "campplus", "min_cluster_size", default=4), precision=0)
                merge_cosine = gr.Slider(-1, 1, step=0.01, label="相似簇合并阈值", value=_value(initial, "campplus", "merge_cosine", default=0.8))
                speaker_match = gr.Slider(-1, 1, step=0.01, label="历史说话人匹配阈值", value=_value(initial, "campplus", "speaker_match_threshold", default=0.65))
        with gr.Tab("SenseVoice / 输出"):
            sensevoice_enabled = gr.Checkbox(label="启用 SenseVoice", value=_value(initial, "asr", "enabled", default=True))
            sensevoice_library = gr.Textbox(label="SenseVoice 动态库", value=_value(initial, "asr", "library", default="driver/asr/sensevoice/lib/libax_asr_api.so"))
            sensevoice_model = gr.Textbox(label="SenseVoice 模型根目录", value=_value(initial, "asr", "model_path", default="models-for-asr-chain/asr"))
            sensevoice_type = gr.Textbox(label="模型类型", value=_value(initial, "asr", "model_type", default="sensevoice"))
            language = gr.Textbox(label="默认语言", value=_value(initial, "asr", "language", default="zh"))
            text_file = gr.Textbox(label="文本文件", value=_value(initial, "output", "text_file", default="/tmp/ax-audio-sdk/transcript.txt"))
            temp_dir = gr.Textbox(label="临时 WAV 目录", value=_value(initial, "output", "temp_dir", default="/tmp/ax-audio-sdk/segments"))
            mp3_dir = gr.Textbox(label="MP3 目录", value=_value(initial, "output", "mp3_dir", default="/tmp/ax-audio-sdk/mp3"))
            storage = gr.Number(label="MP3 最大空间 (MB)", value=_value(initial, "output", "max_mp3_storage_mb", default=512))
        with gr.Tab("Qwen3 LLM"):
            llm_enabled = gr.Checkbox(
                label="启用 Qwen3",
                value=_value(initial, "llm", "enabled", default=False),
                info="在 NPU2 上生成，从 SenseVoice 接收识别文本并交给 NPU1 上的 TTS。",
            )
            with gr.Row():
                llm_model = gr.Textbox(label="Qwen3 模型目录", value=_value(initial, "llm", "model_path", default="models-for-asr-chain/llm/qwen3-1.7b"))
                llm_runner = gr.Textbox(label="常驻 Worker", value=_value(initial, "llm", "runner", default="build/qwen3-worker"))
            llm_system = gr.Textbox(label="系统提示词", lines=4, value=_value(initial, "llm", "system_prompt", default="你是一个简洁干练的语音助手，回答中禁止输出任何解释、分析、前缀、引号或思考过程，困难问题难以回答时候可以说不知道。"))
            llm_translation = gr.Checkbox(
                label="翻译模式",
                value=_value(initial, "llm", "translation_mode", default=False),
                info="仅检查 ASR 裸文本前 10 个字符；中文翻译为英文，其他文本按英文翻译为中文。",
            )
            with gr.Row():
                llm_min_chars = gr.Number(label="ASR 字符数阈值（必须大于）", minimum=0, precision=0, value=_value(initial, "llm", "min_asr_characters", default=5))
                llm_max_punct = gr.Slider(0.01, 1.0, step=0.01, label="ASR 标点/符号占比阈值（必须小于）", value=_value(initial, "llm", "max_asr_punctuation_ratio", default=0.5))
            gr.Markdown("仅当去除元数据后的非空白字符数大于阈值、且标点/符号占比小于阈值，才交给 LLM。翻译时会自动附加对应中英文的“只输出译文”约束。")
            with gr.Row():
                llm_zh_to_en = gr.Textbox(
                    label="中文 → 英文附加提示词",
                    value=_value(initial, "llm", "zh_to_en_prompt", default="translate the following text into English："),
                )
                llm_en_to_zh = gr.Textbox(
                    label="英文 → 中文附加提示词",
                    value=_value(initial, "llm", "en_to_zh_prompt", default="以下内容翻译成中文："),
                )
            gr.Markdown("#### 模型加载与内存保护")
            with gr.Row():
                llm_dynamic = gr.Checkbox(label="动态加载模型层", value=_value(initial, "llm", "dynamic_load", default=False))
                llm_dynamic_pool = gr.Number(label="动态加载层池大小", value=_value(initial, "llm", "dynamic_load_pool_size", default=2), precision=0)
                llm_memory_guard = gr.Checkbox(label="启用内存保护", value=_value(initial, "llm", "memory_guard", default=True))
                llm_memory_floor = gr.Number(label="保留内存下限 (MB)", value=_value(initial, "llm", "memory_guard_floor_mb", default=128), precision=0)
            gr.Markdown("#### 生成参数")
            with gr.Row():
                llm_max_tokens = gr.Number(label="max_tokens", value=_value(initial, "llm", "max_tokens", default=128), precision=0)
                llm_temperature = gr.Number(label="temperature（0 为贪心）", value=_value(initial, "llm", "temperature", default=0.0))
                llm_top_p = gr.Slider(0.01, 1.0, step=0.01, label="top_p", value=_value(initial, "llm", "top_p", default=1.0))
                llm_top_k = gr.Number(label="top_k（0 为关闭）", value=_value(initial, "llm", "top_k", default=0), precision=0)
            with gr.Row():
                llm_repetition = gr.Number(label="重复惩罚", value=_value(initial, "llm", "repetition_penalty", default=1.0))
                llm_frequency = gr.Slider(-2.0, 2.0, step=0.05, label="频率惩罚", value=_value(initial, "llm", "frequency_penalty", default=0.0))
                llm_presence = gr.Slider(-2.0, 2.0, step=0.05, label="存在惩罚", value=_value(initial, "llm", "presence_penalty", default=0.0))
                llm_thinking = gr.Dropdown(
                    ["disabled", "enabled", "default"], label="思考模式",
                    value=_value(initial, "llm", "thinking_mode", default="disabled"),
                )
            gr.Markdown("#### Cell FIFO、上下文与输出")
            with gr.Row():
                llm_reset = gr.Checkbox(label="每条 ASR 后重置上下文", value=_value(initial, "llm", "reset_context", default=True))
                llm_stream = gr.Checkbox(label="在终端显示 Qwen3 逐 token 日志", value=_value(initial, "llm", "stream_tokens", default=True),
                                         info="启用的 TTS 始终接收 Qwen3 的流式文本。")
                llm_queue = gr.Number(label="待处理 Cell FIFO 容量（0 为无限）", value=_value(initial, "llm", "queue_capacity", default=0), precision=0)
            with gr.Row():
                llm_output = gr.Textbox(label="LLM 输出文件", value=_value(initial, "llm", "output_file", default="/tmp/ax-audio-sdk/llm.txt"))
                llm_lock = gr.Textbox(label="NPU2 跨进程锁", value=_value(initial, "llm", "npu_lock_file", default=NPU2_LOCK))
        with gr.Tab("Hojo TTS"):
            initial_hojo = {**HOJO_DEFAULTS, **initial.get("hojo_tts", {})}
            hojo_enabled = gr.Checkbox(
                label="启用 Hojo TTS 总开关", value=initial_hojo["enabled"],
                info="Qwen3 生成期间按标点提交子帧，在 NPU1/LITTLE 合成，完成的 WAV 立即入播放队列。",
            )
            with gr.Row():
                hojo_runner = gr.Textbox(label="Hojo 常驻 runner", value=initial_hojo["runner"])
                hojo_model = gr.Textbox(label="Hojo 模型目录", value=initial_hojo["model_path"])
            with gr.Row():
                hojo_en_voice = gr.Dropdown(
                    choices=HOJO_ENGLISH_VOICES, label="英文音色（仅允许 0–12）",
                    value=initial_hojo["english_voice"],
                )
                hojo_zh_voice = gr.Dropdown(
                    choices=HOJO_CHINESE_VOICES, label="中文音色（仅允许 13–14）",
                    value=initial_hojo["chinese_voice"],
                )
            with gr.Row():
                hojo_max_tokens = gr.Number(label="max_new_tokens（最大 2175）", value=initial_hojo["max_new_tokens"], precision=0)
                hojo_queue = gr.Number(label="分段合成队列容量（0 为无限）", value=initial_hojo["queue_capacity"], precision=0)
                hojo_gain = gr.Slider(0.0, 4.0, step=0.05, label="播放增益", value=initial_hojo["playback_gain"])
                gr.Number(label="NPU 插槽（固定 0，NPU1/LITTLE）", value=0, precision=0, interactive=False)
            with gr.Row():
                hojo_keep_wav = gr.Checkbox(label="保留 WAV 文件", value=initial_hojo["keep_wav"])
                hojo_output = gr.Textbox(label="WAV 输出目录", value=initial_hojo["output_dir"])
            gr.Markdown("Hojo 输出 24 kHz 单声道 WAV，播放前由主管线转换为 48 kHz。开启 FastEnhance 监听时，两路信号做饱和相加。")
            with gr.Accordion("分段、积压与 NPU1 设置", open=False):
                with gr.Row():
                    hojo_min_zh = gr.Number(label="最少中文字数", value=initial_hojo["min_chinese_characters"], precision=0)
                    hojo_min_en = gr.Number(label="最少英文词数", value=initial_hojo["min_english_words"], precision=0)
                    hojo_backlog = gr.Number(label="积压阈值（0 为关闭）", value=initial_hojo["backlog_threshold"], precision=0)
                with gr.Row():
                    hojo_notice = gr.Textbox(label="慢说提示音目录", value=initial_hojo["notice_dir"])
                    hojo_lock = gr.Textbox(label="Hojo NPU1 跨进程锁", value=initial_hojo["npu_lock_file"])
            # Callback order follows HOJO_DEFAULTS, independently of the rows on screen.
            hojo_controls = [
                hojo_enabled, hojo_runner, hojo_model, hojo_lock, hojo_en_voice,
                hojo_zh_voice, hojo_max_tokens, hojo_min_zh, hojo_min_en,
                hojo_queue, hojo_backlog, hojo_notice, hojo_keep_wav, hojo_output, hojo_gain,
            ]
        with gr.Tab("M5-TTS"):
            m5_enabled = gr.Checkbox(label="启用 M5-TTS 流式播报", value=_value(initial, "m5_tts", "enabled", default=False),
                                         info="需要 Qwen3。文本达到可播边界即合成，PCM 分块送入 ALSA 播放队列。")
            with gr.Row():
                m5_runner = gr.Textbox(label="常驻程序", value=_value(initial, "m5_tts", "runner", default="build/m5-tts-worker"))
                m5_model = gr.Textbox(label="NPU1/LITTLE 模型目录", value=_value(initial, "m5_tts", "model_path", default=M5_MODEL))
            with gr.Row():
                m5_prompt_wav = gr.Textbox(label="参考音色 WAV（最长 4.8 秒）", value=_value(initial, "m5_tts", "prompt_wav", default=M5_PROMPT_WAV))
                m5_prompt_text = gr.Textbox(label="参考音频转写", value=_value(initial, "m5_tts", "prompt_text", default=M5_PROMPT_TEXT))
            with gr.Row():
                m5_max_frames = gr.Number(label="单次最长生成帧数（1–250）", value=_value(initial, "m5_tts", "max_frames", default=250), precision=0)
                m5_gain = gr.Slider(0.0, 4.0, step=0.05, label="播放增益", value=_value(initial, "m5_tts", "playback_gain", default=1.0))
            with gr.Row():
                m5_keep_wav = gr.Checkbox(label="保留 WAV 历史", value=_value(initial, "m5_tts", "keep_wav", default=True))
                m5_output = gr.Textbox(label="WAV 输出目录", value=_value(initial, "m5_tts", "output_dir", default=M5_OUTPUT_DIR))
                m5_lock = gr.Textbox(label="NPU1 跨进程锁", value=_value(initial, "m5_tts", "npu_lock_file", default=NPU1_LOCK),
                                      info="M5-TTS 与 CAMPPlus 共用。必须与 NPU2 锁指向不同文件。")
        with gr.Row():
            reload_button = gr.Button("从磁盘重新加载")
            load_default_button = gr.Button("加载默认配置")
            save = gr.Button("校验并保存 sdk-config.yaml", variant="primary")
        preview = gr.Code(label="当前配置", language="yaml", value=_dump(initial))
        status = gr.Textbox(label="状态", interactive=False)

        controls = [capture_device, capture_rate, capture_channels, playback_device, monitor,
                    enhance_enabled, enhance_model, enhance_library,
                    enhance_core,
                    kws_enabled, kws_model, kws_frontend, kws_labels,
                    kws_output, kws_core, kws_buffer, kws_threshold,
                    kws_stable, kws_cooldown,
                    vad_enabled, vad_library, vad_model, vad_threshold, min_speech, min_segment, max_segment, trailing,
                    campplus_enabled, campplus_logging, campplus_model, speaker_table, min_cluster_size, merge_cosine, speaker_match,
                    sensevoice_enabled, sensevoice_library, sensevoice_model, sensevoice_type, language,
                    text_file, temp_dir, mp3_dir, storage,
                    llm_enabled, llm_model, llm_runner, llm_system,
                    llm_translation, llm_zh_to_en, llm_en_to_zh,
                    llm_dynamic, llm_dynamic_pool, llm_memory_guard, llm_memory_floor,
                    llm_max_tokens, llm_temperature, llm_top_p, llm_top_k,
                    llm_repetition, llm_frequency, llm_presence, llm_thinking,
                    llm_reset, llm_stream, llm_queue, llm_output, llm_lock,
                    m5_enabled, m5_runner, m5_model, m5_prompt_wav, m5_prompt_text,
                    m5_max_frames, m5_keep_wav, m5_output, m5_gain,
                    input_source, input_wav, file_input_mode, llm_min_chars, llm_max_punct,
                    m5_lock, playback_enabled, *hojo_controls]

        def save_values(path_text: str, *values: Any) -> tuple[str, str]:
            config = _read(path_text)
            audio = config.setdefault("audio", {})
            audio.setdefault("capture", {}).update({"device": str(values[0]).strip(), "sample_rate_hz": int(values[1]), "channels": int(values[2])})
            audio.setdefault("playback", {})["device"] = str(values[3]).strip()
            fastenhance = config.setdefault("fastenhance", {})
            fastenhance.update({
                "enabled": bool(values[5]),
                "model_path": str(values[6]).strip(), "library": str(values[7]).strip(),
                "monitor_enabled": bool(values[4]),
            })
            kws = config.setdefault("kws", {})
            kws.update({
                "enabled": bool(values[9]),
                "model_path": str(values[10]).strip(),
                "frontend_path": str(values[11]).strip(),
                "labels_path": str(values[12]).strip(),
                "output_file": str(values[13]).strip(),
                "input_buffer_ms": int(values[15]),
                "threshold": float(values[16]),
                "stable_frames": int(values[17]),
                "cooldown_ms": int(values[18]),
            })
            if (not kws["model_path"] or not kws["frontend_path"] or
                    not kws["labels_path"] or not kws["output_file"]):
                raise gr.Error("KWS 模型、MFCC 系数、标签和输出文件不能为空")
            if (not 10 <= kws["input_buffer_ms"] <= 10000 or
                    not 0 <= kws["threshold"] <= 1 or
                    not 1 <= kws["stable_frames"] <= 50 or
                    not 1 <= kws["cooldown_ms"] <= 60000):
                raise gr.Error("KWS 缓冲或后处理滤波参数无效")
            vad = config.setdefault("vad", {})
            vad.update({"enabled": bool(values[19]), "library": str(values[20]).strip(), "model_path": str(values[21]).strip(), "threshold": float(values[22]), "min_speech_ms": int(values[23]), "min_segment_seconds": float(values[24]), "max_segment_seconds": float(values[25]), "trailing_silence_seconds": float(values[26])})
            if vad["max_segment_seconds"] <= vad["min_segment_seconds"] + vad["trailing_silence_seconds"]:
                raise gr.Error("最长累积必须大于最短累积 + 末尾静音触发时长")
            config.setdefault("campplus", {}).update({"enabled": bool(values[27]), "logging_enabled": bool(values[28]), "model_path": str(values[29]).strip(), "speaker_table_path": str(values[30]).strip(), "min_cluster_size": int(values[31]), "merge_cosine": float(values[32]), "speaker_match_threshold": float(values[33])})
            asr = config.setdefault("asr", {})
            asr.pop("runner", None)
            asr.update({"enabled": bool(values[34]), "library": str(values[35]).strip(), "model_path": str(values[36]).strip(), "model_type": str(values[37]).strip(), "language": str(values[38]).strip(), "npu_core": 1})
            config.setdefault("output", {}).update({"text_file": str(values[39]).strip(), "temp_dir": str(values[40]).strip(), "mp3_dir": str(values[41]).strip(), "max_mp3_storage_mb": int(values[42])})
            llm = config.setdefault("llm", {})
            llm.update({
                "enabled": bool(values[43]),
                "model_path": str(values[44]).strip(),
                "runner": str(values[45]).strip(),
                "system_prompt": str(values[46]),
                "translation_mode": bool(values[47]),
                "zh_to_en_prompt": str(values[48]),
                "en_to_zh_prompt": str(values[49]),
                "dynamic_load": bool(values[50]),
                "dynamic_load_pool_size": int(values[51]),
                "memory_guard": bool(values[52]),
                "memory_guard_floor_mb": int(values[53]),
                "max_tokens": int(values[54]),
                "temperature": float(values[55]),
                "top_p": float(values[56]),
                "top_k": int(values[57]),
                "repetition_penalty": float(values[58]),
                "frequency_penalty": float(values[59]),
                "presence_penalty": float(values[60]),
                "thinking_mode": str(values[61]),
                "reset_context": bool(values[62]),
                "stream_tokens": bool(values[63]),
                "queue_capacity": int(values[64]),
                "output_file": str(values[65]).strip(),
                "npu_lock_file": str(values[66]).strip(),
                "min_asr_characters": int(values[79]),
                "max_asr_punctuation_ratio": float(values[80]),
            })
            if not llm["model_path"] or not llm["runner"] or not llm["zh_to_en_prompt"] or not llm["en_to_zh_prompt"] or not llm["output_file"] or not llm["npu_lock_file"]:
                raise gr.Error("Qwen3 模型、Worker、翻译提示词、输出文件和 NPU2 锁路径不能为空")
            if llm["dynamic_load_pool_size"] <= 0 or llm["memory_guard_floor_mb"] < 0:
                raise gr.Error("动态加载层池必须大于 0，内存保护下限不能小于 0")
            if not 1 <= llm["max_tokens"] <= 2047 or llm["temperature"] < 0:
                raise gr.Error("max_tokens 必须在 [1, 2047]，temperature 不能小于 0")
            if not 0 < llm["top_p"] <= 1 or llm["top_k"] < 0 or llm["repetition_penalty"] <= 0:
                raise gr.Error("top_p、top_k 或重复惩罚参数无效")
            if not -2 <= llm["frequency_penalty"] <= 2 or not -2 <= llm["presence_penalty"] <= 2:
                raise gr.Error("频率惩罚和存在惩罚必须在 [-2, 2]")
            if llm["thinking_mode"] not in {"default", "enabled", "disabled"} or llm["queue_capacity"] < 0:
                raise gr.Error("思考模式或 FIFO 容量无效")
            if llm["min_asr_characters"] < 0 or not 0 < llm["max_asr_punctuation_ratio"] <= 1:
                raise gr.Error("ASR 字符数阈值不能小于 0，标点占比阈值必须在 (0, 1]")
            m5 = config.setdefault("m5_tts", {})
            m5.update({
                "enabled": bool(values[67]),
                "runner": str(values[68]).strip(),
                "model_path": str(values[69]).strip(),
                "prompt_wav": str(values[70]).strip(),
                "prompt_text": str(values[71]).strip(),
                "max_frames": int(values[72]),
                "keep_wav": bool(values[73]),
                "output_dir": str(values[74]).strip(),
                "playback_gain": float(values[75]),
                "npu_lock_file": str(values[81]).strip(),
            })
            if not all(m5[key] for key in ("runner", "model_path", "prompt_wav", "prompt_text", "output_dir")):
                raise gr.Error("M5-TTS 程序、模型、参考音频、转写和输出目录不能为空")
            if not 1 <= m5["max_frames"] <= 250 or not 0 <= m5["playback_gain"] <= 4:
                raise gr.Error("M5-TTS 生成帧数必须在 [1, 250]，播放增益必须在 [0, 4]")
            hojo = config.setdefault("hojo_tts", {})
            for (key, default), value in zip(HOJO_DEFAULTS.items(), values[83:]):
                hojo[key] = str(value).strip() if isinstance(default, str) else type(default)(value)
            hojo["npu_core"] = 0
            if not all(hojo[key] for key in ("runner", "model_path", "notice_dir", "output_dir", "npu_lock_file")):
                raise gr.Error("Hojo 程序、模型、提示音、输出目录和锁路径不能为空")
            if (not 0 <= hojo["english_voice"] <= 12 or not 13 <= hojo["chinese_voice"] <= 14 or
                    not 1 <= hojo["max_new_tokens"] <= 2175 or not 0 <= hojo["playback_gain"] <= 4 or
                    min(hojo["min_chinese_characters"], hojo["min_english_words"]) < 1 or
                    min(hojo["queue_capacity"], hojo["backlog_threshold"]) < 0):
                raise gr.Error("Hojo 音色、生成、分段或队列参数无效")
            active_tts = [tts for tts in (hojo, m5) if tts["enabled"]]
            if len(active_tts) > 1:
                raise gr.Error("请选择一个 TTS。Hojo 和 M5 只能启用一项。")
            little_lock = (active_tts or [m5])[0]["npu_lock_file"]
            if not m5["npu_lock_file"] or _same_lock_file(little_lock, llm["npu_lock_file"]):
                raise gr.Error("NPU1 和 NPU2 锁路径必须非空，并指向不同文件")
            if llm["enabled"] and not asr["enabled"]:
                raise gr.Error("启用 Qwen3 前必须启用 SenseVoice")
            if active_tts and not llm["enabled"]:
                raise gr.Error("启用 TTS 前必须启用 Qwen3 LLM")
            runtime = config.setdefault("runtime", {})
            runtime.update({
                "input": str(values[76]),
                "input_wav": str(values[77]).strip(),
                "file_input_mode": str(values[78]),
                "playback_enabled": bool(values[82]),
            })
            if runtime["input"] not in {"alsa", "file"}:
                raise gr.Error("输入源只能选择 alsa 或 file")
            if runtime["file_input_mode"] not in {"realtime", "batch"}:
                raise gr.Error("文件输入模式只能选择 realtime 或 batch")
            if runtime["input"] == "file":
                if not runtime["input_wav"]:
                    raise gr.Error("选择文件输入时必须配置测试音频文件路径")
                # The UI commonly runs on the development host while this
                # path belongs to the AX8850 target.  Checking it here would
                # reject valid target paths (and can raise PermissionError for
                # /root).  audio-pipeline and run-alsa-apm perform the strict
                # existence/format checks on the machine that consumes it.
            if runtime["input"] == "alsa" and not config["audio"]["capture"]["device"]:
                raise gr.Error("外设输入模式下，ALSA 录音设备名称不能为空")
            if not config["audio"]["playback"]["device"]:
                raise gr.Error("ALSA 监听/参考放音设备名称不能为空")
            content = _save(path_text, config)
            return content, (
                f"保存成功：{Path(path_text).resolve()}。重启运行时后生效；"
                "文件输入路径将在运行设备上校验。"
            )

        save.click(save_values, inputs=[path, *controls], outputs=[preview, status])
        reload_button.click(load_values, inputs=[path], outputs=[*controls, preview, status])
        load_default_button.click(load_default_values, outputs=[*controls, preview, status])
        # A browser refresh reloads component values through this callback,
        # rather than reusing values captured when the server was started.
        app.load(load_values, inputs=[path], outputs=[*controls, preview, status])
    return app


def _port_is_available(host: str, port: int) -> bool:
    if port == 0:
        return True
    probe_host = "0.0.0.0" if host in {"0.0.0.0", "::"} else host
    family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((probe_host, port))
        except OSError:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--apm-port", type=int, default=7861,
        help="WebRTC APM 页面端口，用于生成主页面中的跳转链接",
    )
    args = parser.parse_args()
    if not _port_is_available(args.host, args.port):
        raise SystemExit(
            f"端口 {args.port} 已被占用。请直接打开现有页面，或使用 --port 7870 "
            f"（也可设置 GRADIO_SERVER_PORT）。"
        )
    build_ui(args.config, args.apm_port).launch(
        server_name=args.host, server_port=args.port
    )


if __name__ == "__main__":
    main()
