# 配置页面

SDK 使用一个配置文件：`../../config/sdk-config.yaml`。

`runtime-ui.py` 是随 `scripts/run-target.sh` 自动启动的运行状态页面，默认端口为
`7862`。它显示 KWS、ASR 和 Qwen3 历史。默认启用 M5-TTS，播放器读取
`m5_tts.output_dir/latest.wav`。切换到 Hojo 后，页面显示最近完成的 WAV 和队列状态。
M5 流式状态取自同目录的 `stream-status.json`，显示最近一次状态更新时的待处理事件、
ALSA 播放状态，以及从 Qwen3 本轮开始到首个合成请求、首块 PCM 和文本完成的耗时。
主管线退出时该页面也会由启动脚本停止。

启动两个页面：

```bash
cd /path/to/ax-audio-sdk
./scripts/start-ui.sh
```

主页面默认端口为 `7870`，APM 页面默认端口为 `7871`。主页面包含 ALSA、CPU 前端、
CAMPPlus、SenseVoice、Qwen3、Hojo TTS、M5-TTS 和输出存储配置。
主页面中的“打开 WebRTC APM 专用设置页面”链接会自动沿用浏览器当前访问的
协议和主机名，只将端口切换为 APM 端口；因此使用 `127.0.0.1`、`localhost`
或局域网 IP 访问主页面时，都会跳转到同一主机的 APM 页面。
“ALSA 输入/监听”页可在外设输入和 WAV 文件输入之间切换，并设置文件输入的实时或批量
模式。配置页面可能运行在开发机，因此保存时只校验文件路径非空；目标板启动处理链时会
严格检查目标板上的文件是否存在，并校验 WAV 格式和采样率。
WAV 采样率与配置的录音采样率不同时，APM 前端会自动重采样。「启用 ALSA 播放」
控制扬声器输出，FastEnhance 监听单独控制降噪后录音是否混入输出。
APM 页面只编辑 `audio`、`buffers`、`apm` 字段，保存时保留其余模型和输出配置。
两个页面都可用“加载默认配置”将只读的 `config/default-config.yaml` 回填到表单；
该操作不会立即覆盖运行配置，检查后点击保存才会写入 `config/sdk-config.yaml`。

也可以分别启动：

```bash
uv run python framework/configui/sdk-config-ui.py --config config/sdk-config.yaml --port 7870 --apm-port 7871
uv run python framework/configui/apm-config-ui.py --config config/sdk-config.yaml --port 7871
```

保存后重启板端服务生效。SenseVoice 和 Qwen3 使用 NPU2 锁。启用的 TTS 与可选的
CAMPPlus 共用 NPU1 锁，两把锁必须指向不同的文件。「在终端显示 Qwen3 逐 token 日志」
控制日志。启用的 TTS 始终接收 Qwen3 的流式文本。

如果提示端口占用，说明对应页面已经启动或端口被其他程序使用。可直接访问
现有页面，或者指定新端口，例如：

```bash
uv run python framework/configui/apm-config-ui.py --config config/sdk-config.yaml --port 7871
MAIN_PORT=7870 APM_PORT=7871 ./scripts/start-ui.sh
```
