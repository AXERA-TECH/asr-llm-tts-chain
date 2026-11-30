#!/usr/bin/env python3
"""Live Gradio dashboard for KWS, ASR, Qwen3, and TTS runtime outputs."""

from __future__ import annotations

import argparse
import json
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import yaml


HERE = Path(__file__).resolve().parent
SDK_DIR = HERE.parents[1]
DEFAULT_CONFIG = SDK_DIR / "config" / "sdk-config.yaml"
LLM_RECORD = re.compile(r"^\[[^\]\r\n]+\] (ASR|Qwen3):(?: |$)")


@dataclass(frozen=True)
class RuntimeOutputs:
    kws_log: Path
    asr_log: Path
    llm_log: Path
    tts_dir: Path
    m5_tts: bool = False
    tts_enabled: bool = True


def _nested(config: dict[str, Any], *keys: str) -> Any:
    value: Any = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"配置缺少字段：{'.'.join(keys)}")
        value = value[key]
    return value


def _resolve_output(path_text: Any, base_dir: Path) -> Path:
    path = Path(str(path_text)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def load_runtime_outputs(config_path: Path, base_dir: Path = SDK_DIR) -> RuntimeOutputs:
    with config_path.expanduser().open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError("YAML根节点必须是映射")
    m5 = config.get("m5_tts") or {}
    hojo = config.get("hojo_tts") or {}
    m5_tts = bool(m5.get("enabled") or not hojo.get("enabled"))
    tts = m5 if m5_tts else hojo
    default_tts_dir = "/tmp/ax-audio-sdk/m5-output" if m5_tts else "/tmp/ax-audio-sdk/hojo-output"
    return RuntimeOutputs(
        kws_log=_resolve_output(_nested(config, "kws", "output_file"), base_dir),
        asr_log=_resolve_output(_nested(config, "output", "text_file"), base_dir),
        llm_log=_resolve_output(_nested(config, "llm", "output_file"), base_dir),
        tts_dir=_resolve_output(tts.get("output_dir", default_tts_dir), base_dir),
        m5_tts=m5_tts,
        tts_enabled=bool(tts.get("enabled")),
    )


def _read_history(path: Path, empty_message: str) -> str:
    try:
        if not path.is_file():
            return empty_message
        content = path.read_text(encoding="utf-8", errors="replace")
        return content if content else empty_message
    except OSError as exc:
        return f"读取失败：{path}\n{exc}"


def extract_llm_responses(content: str) -> str:
    """Keep every Qwen3 response while hiding duplicated ASR prompt records."""
    output: list[str] = []
    collecting = False
    found_record = False
    for line in content.splitlines():
        match = LLM_RECORD.match(line)
        if match:
            found_record = True
            collecting = match.group(1) == "Qwen3"
            if collecting:
                output.append(line)
        elif collecting:
            output.append(line)
    if not found_record:
        return content
    return "\n".join(output).rstrip()


def _complete_wav(path: Path) -> bool:
    """Reject a WAV that is still being written or has an invalid RIFF header."""
    try:
        size = path.stat().st_size
        if size < 44:
            return False
        with path.open("rb") as stream:
            header = stream.read(12)
        return (
            header[:4] == b"RIFF"
            and header[8:12] == b"WAVE"
            and int.from_bytes(header[4:8], "little") + 8 <= size
        )
    except OSError:
        return False


def latest_tts_wav(directory: Path) -> str | None:
    try:
        published = [path for path in directory.glob("latest-*.wav") if _complete_wav(path)]
        if published:
            return str(max(published, key=lambda path: (path.stat().st_mtime_ns, path.name)))
        # Compatibility with the first dashboard implementation.
        latest = directory / "latest.wav"
        if _complete_wav(latest):
            return str(latest)
        candidates = [
            path for path in directory.glob("*.wav")
            if path.name != "latest.wav"
            and not path.name.startswith("latest-")
            and _complete_wav(path)
        ]
        if not candidates:
            return None
        return str(max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name)))
    except OSError:
        return None


def read_tts_queue(directory: Path) -> str:
    try:
        status = json.loads((directory / "queue-status.json").read_text())
        age = time.time() - status["updated_unix_ms"] / 1000
        if not status["running"] or age > 5:
            return "TTS 已停止或状态已过期。"
        threshold = status["threshold"] or "关闭"
        return (
            f"积压子帧：{status['pending_frames']}（待合成 {status['text_frames']}，"
            f"待播放 {status['playback_frames']}）；阈值：{threshold}；"
            f"已触发慢说提示：{status['overflows']} 次"
        )
    except (OSError, ValueError, KeyError, TypeError):
        return "暂无 TTS 队列状态。"


def read_stream_status(directory: Path) -> str:
    phases = {
        "ready": "就绪", "waiting_text": "等待可播文本", "synthesizing": "合成中",
        "streaming_pcm": "正在输出 PCM", "complete": "本轮完成",
        "failed": "本轮失败", "stopped": "已停止",
    }
    try:
        status = json.loads((directory / "stream-status.json").read_text(encoding="utf-8"))
        timestamp = time.strftime("%H:%M:%S", time.localtime(status["updated_unix_ms"] / 1000))
        lines = [
            f"最近状态 {timestamp} · {phases[status['phase']]}",
            f"待处理流式事件 {status['pending_events']} · ALSA 播放{'已开启' if status['playback_enabled'] else '已关闭'}",
        ]
        for key, label in (("synthesis_started_ms", "M5 首个合成请求"),
                           ("first_pcm_ms", "M5 首块 PCM"),
                           ("qwen_finished_ms", "Qwen3 文本完成")):
            if status[key] is not None:
                lines.append(f"{label} {status[key]:d} ms")
        overlap = status["synthesis_started_before_qwen_finished"]
        if overlap is not None:
            when = "输出期间" if overlap else "输出结束后"
            lines.append(f"Qwen3 {when}提交 M5 合成请求")
        return "\n".join(lines)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return "暂无 M5 流式状态。"


def read_snapshot(outputs: RuntimeOutputs) -> tuple[str, str, str, str | None, str]:
    kws = _read_history(outputs.kws_log, "暂无消抖后的 KWS 识别结果。")
    asr = _read_history(outputs.asr_log, "暂无 SenseVoice 识别结果。")
    llm_content = _read_history(outputs.llm_log, "")
    llm = extract_llm_responses(llm_content) if llm_content else "暂无 Qwen3 响应结果。"
    if not llm:
        llm = "暂无 Qwen3 响应结果。"
    if outputs.m5_tts:
        latest = outputs.tts_dir / "latest.wav"
        status = read_stream_status(outputs.tts_dir) if outputs.tts_enabled else "M5-TTS 已关闭。"
        return kws, asr, llm, str(latest) if _complete_wav(latest) else None, status
    return kws, asr, llm, latest_tts_wav(outputs.tts_dir), read_tts_queue(outputs.tts_dir)


def build_ui(outputs: RuntimeOutputs, refresh_seconds: float = 1.0) -> gr.Blocks:
    if refresh_seconds <= 0:
        raise ValueError("刷新间隔必须大于 0 秒")
    initial = read_snapshot(outputs)
    with gr.Blocks(title="AX8850模型运行状态") as app:
        gr.Markdown(
            "# AX8850模型运行状态\n"
            f"每 {refresh_seconds:g} 秒刷新。合成音频在一轮结束后可以试听。"
        )
        kws_log = gr.Textbox(
            label="KWS 识别历史（已消抖，已排除 silence / unknown）",
            value=initial[0], lines=8, max_lines=16,
            interactive=False, autoscroll=True,
        )
        asr_log = gr.Textbox(
            label="ASR（SenseVoice）识别历史",
            value=initial[1], lines=14, max_lines=24,
            interactive=False, autoscroll=True,
        )
        llm_log = gr.Textbox(
            label="LLM（Qwen3）响应历史",
            value=initial[2], lines=14, max_lines=24,
            interactive=False, autoscroll=True,
        )
        tts_queue = gr.Textbox(
            label="M5 流式状态（耗时自 Qwen3 本轮开始计算）" if outputs.m5_tts else "Hojo 队列积压",
            value=initial[4], interactive=False, lines=5 if outputs.m5_tts else 1,
        )
        tts_audio = gr.Audio(
            label="TTS 最新合成音频",
            value=initial[3], type="filepath", format="wav",
            interactive=False, autoplay=False,
        )
        timer = gr.Timer(refresh_seconds)
        timer.tick(
            lambda: read_snapshot(outputs),
            outputs=[kws_log, asr_log, llm_log, tts_audio, tts_queue],
            concurrency_limit=1,
        )
        app.load(
            lambda: read_snapshot(outputs),
            outputs=[kws_log, asr_log, llm_log, tts_audio, tts_queue],
        )
    return app


def _port_is_available(host: str, port: int) -> bool:
    if not 1 <= port <= 65535:
        return False
    probe_host = "0.0.0.0" if host in {"0.0.0.0", "::"} else host
    family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((probe_host, port))
        except OSError:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--base-dir", type=Path, default=SDK_DIR)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--refresh-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if not _port_is_available(args.host, args.port):
        raise SystemExit(f"运行状态页面端口不可用：{args.port}")
    outputs = load_runtime_outputs(args.config, args.base_dir)
    outputs.tts_dir.mkdir(parents=True, exist_ok=True)
    build_ui(outputs, args.refresh_seconds).launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(outputs.tts_dir)],
        show_error=True,
    )


if __name__ == "__main__":
    main()
