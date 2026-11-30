# M5-TTS NPU1 流式运行器

默认部署使用 AXERA 发布的六个 NPU1 子图和配套权重表。发布分支固定到
`950fd5f2fa34cda3dc3bca9e6510d90347eec44b`，文件大小和校验值保存在
`npu1-model-manifest.txt`。[AXERA M5-TTS NPU1 模型](https://huggingface.co/AXERA-TECH/M5-TTS.AXERA/tree/950fd5f2fa34cda3dc3bca9e6510d90347eec44b)

C++ 运行器移植上游 NPU1 分支的音频头计算。CPU 保留 INT8 音频头权重，使用 SIMD
累加后按输出行乘 scale。预投影音频表按码索引读取并反量化单行。常驻 PCM 协议和
NPU1 跨进程锁由 SDK 提供。运行器逐个校验模型类型和 LITTLE affinity `0x2`。
新版参考音频缓存与旧版分别保存。[上游 C++ 源码](https://github.com/ZY-2012/M5-TTS.AXERA/tree/3809ea4af8d6cf1bf919b570a1e5d09da6fa30a4/cpp)

## 编译和部署

```bash
python3 scripts/fetch-cpu-frontend.py
python3 scripts/fetch-m5-tts.py
AX650_SDK_ROOT=/path/to/bsp/msp/out ./scripts/build.sh
TARGET=root@192.168.1.100 ./scripts/deploy-ax8850.sh
```

模型包保存到 `models-for-asr-chain/tts/m5-npu1-int8/`。旧版出厂路径由部署迁移脚本
升级，自定义模型路径和参考音色配置沿用原值。用户可配置 `m5_tts.prompt_wav` 和
`m5_tts.prompt_text`，参考 WAV 最长 4.8 秒。

`scripts/compile-m5-npu1.py` 保留 Pulsar2 8.0 的旧版子图转换流程。
可用 `python3 scripts/fetch-m5-tts.py --legacy-npu2 --assets-only` 获取该流程使用的资产。
转换脚本将产物写到 `models-for-asr-chain/tts/m5-npu1/models/`。

## 数据流

- 常驻进程加载模型后，在报告就绪前准备参考音频。磁盘缓存缺失时编码参考 WAV，
  并预先生成对应的解码器状态。每段合成直接复用进程内的参考状态。
- Qwen stream 回调在标点或长度边界形成可播文本，立即提交给独立的 M5 合成线程。
  SenseVoice 和 Qwen 在 BIG/NPU2，M5 和可选 CAMPPlus 在 LITTLE/NPU1。
- 单次 M5 请求接收一段文本并在段内逐块输出 24 kHz 单声道 S16LE PCM。主管线逐块
  转为 48 kHz 并送入播放队列，一轮结束后更新用于状态页的 WAV。解码器每凑齐
  8 帧音频码就生成一块 PCM，段尾不足 8 帧时立即刷新。
- 同一轮输出按顺序播放。若最终文本修订了已提交的分段，主管线保留已播放的音频
  并停止补播剩余文本。

开发机回归测试无需 NPU。测试里的 Qwen 会在确认收到首块非静音播放数据后才返回
最终结果。

```bash
framework/m5/tests/run_stream_test.sh
```
