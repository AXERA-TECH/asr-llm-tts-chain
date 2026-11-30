# Hojo TTS 构建目录

该目录只构建完整链路使用的 `hojo-tts-resident`。它静态链接 Hojo 专用的
`hojo_axllm_runtime` 和 `third_party/tokenizer.cpp`。

Hojo ax-llm 固定要求：

```text
源码：third_party/ax-llm
提交：dfc4ff38bc187de6e99464bcbf9ef4bfa4c11fb4
补丁：third_party/patches/ax-llm-core.patch
```

Qwen3 使用 `driver/llm/third_party/ax-llm`，两套运行时位于不同可执行进程中。

单独构建：

```bash
cmake -S driver/tts/hojo -B build/hojo-tts-cmake \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/driver/tts/hojo/toolchains/ax650-aarch64.cmake" \
  -DAX650_SDK_DIR=/path/to/ax650-board-sdk \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$PWD/build"
cmake --build build/hojo-tts-cmake --target hojo-tts-resident -j2
```

## 编译 NPU1 模型

使用原板端模型对应的 [HojoAI 40M 权重修订版](https://huggingface.co/HojoAI/Hojo-TTS-Light-40M/tree/9616435bd789866180c60d846f9f49826bf309a9)。
将该修订版的三个 ONNX、`config.json` 和原 Hojo 的 `Hojo-TTS-Light-40M-voice.npz` 放到同一目录。
以下命令在工程根目录运行，`source` 指向下载目录，`assets` 指向旧 Hojo 板端模型目录。
主模型转换脚本固定到原厂转换项目修订版。声学子图用八条中英文样本生成的真实状态进行校准。

```bash
source=/absolute/path/to/downloaded-hojo
assets="$PWD/models-for-asr-chain/tts/hojo/models"
work="$PWD/build/hojo-npu1-conversion"
image=docker-registry.aitsw.axera-tech.com/pulsar2:7.0-patch1
mkdir -p "$work/export" "$work/origin/models"
git clone https://github.com/ml-inory/hojo-tts-light.axera.git "$work/exporter"
git -C "$work/exporter" checkout 89bae65281eed45aa0e77ef641c06671b94a54ee
ln -s "$source/Hojo-TTS-Light-40M-llm.onnx" "$work/export/lm_decode.onnx"
ln -s "$source/config.json" "$source/Hojo-TTS-Light-40M-voice.npz" "$work/origin/models/"
python3 "$work/exporter/model_convert/onnx_to_hf_qwen3.py"
hf="$work/cache/axllm_convert/hf_lm"
cp "$assets"/{tokenizer.json,tokenizer_config.json} "$hf/"
docker run --rm -e OMP_NUM_THREADS=2 -v "$work:$work" --entrypoint /opt/pulsar2/pulsar2 "$image" \
  llm_build2 --input_path "$hf" --output_path "$work/lm-npu1" --max_context 2176 \
  --model_type qwen3 -w s8 -t bf16 --chip AX650 --npu_mode NPU1 --parallel 3
decoder_image=docker-registry.aitsw.axera-tech.com/pulsar2:8.0
python3 scripts/compile-hojo-npu1.py --work "$work/acoustic" --source "$source" --assets "$assets" \
  --decoder-image "$decoder_image" --decoder-frames 256
python3 scripts/compile-hojo-npu1.py --publish-only --work "$work/acoustic" --source "$source" \
  --assets "$assets" --compiled-lm "$work/lm-npu1" --output "$PWD/models-for-asr-chain/tts/hojo-npu1/models" \
  --decoder-image "$decoder_image" --decoder-frames 256
```

细化模型保留 2048 帧输入。波形解码模型每次处理 256 帧，在窗口边缘保留 8 帧上下文后
拼接有效频谱，再一次性在 CPU 上做逆 STFT。部署目录中包含 13 个 AXModel 及
`pulsar2-build.json`。板端常驻运行器验证所有模型的
NPU1 类型和 LITTLE 亲和性 `0x2`。常驻日志的 `RTF` 等于单段从 LM 启动到 WAV 写完的
时间除以生成音频时长。
