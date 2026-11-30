# CPU 音频前端

FastEnhance、KWS 和 TEN-VAD 都使用 ONNX Runtime CPU，每个 session 设为单线程。
48 kHz 降噪保留现有 STFT、ISTFT 和两个 GRU 状态。关键词检测保留 MFCC、六组外部状态
和去抖逻辑。TEN-VAD 保留原始特征提取器和循环状态，并通过 C ABI 显式加载 ONNX 路径。

`models/` 收录当前部署使用的三个体积较小的 ONNX 文件。

| 模型 | 来源 |
|---|---|
| `fastenhance_48k.onnx` | 先前 48 kHz FastEnhance AXModel 对应的原始 ONNX |
| `kws_75k_streaming.onnx` | 当前工程的 74,736 参数外部状态模型，SHA-256 与 KWS 转换记录一致 |
| `ten-vad.onnx` | [TEN Framework](https://github.com/TEN-framework/ten-vad/tree/22a3bcd4509d0faaa8eef4881e8af5f39c178950/src/onnx_model) 的 ONNX，许可证见 `driver/vad/cpu/vendor/LICENSE` |

从工程根目录运行 `python3 scripts/fetch-cpu-frontend.py`，然后执行 `scripts/build.sh`。
也可以设置 `ONNXRUNTIME_ROOT` 使用已有 ARM64 ONNX Runtime SDK。板端运行时从
`build/` 读取 `libonnxruntime.so.1`。
