# AX8850 音频链路 SDK

AX Audio SDK 是面向 AX8850 板端的实时会议音频处理链路。它把 ALSA 采集、WebRTC
AudioProcessing（APM）、CPU KWS 监听、CPU FastEnhance 降噪、CPU TEN-VAD、SenseVoice 语音识别和
音频归档、Qwen3-1.7B 文本生成和 M5-TTS 流式语音合成组合成一个可部署的工程。板端主管线
和运行器使用原生 C++。Python/Gradio 用于配置页面和随 `run-target.sh` 启动的运行状态页面。

> **KWS 模型说明：**仓库随附的 KWS ONNX 使用 74,736 参数的外部状态流式网络，
> 当前权重只经过有限训练，用于验证采集、预处理、ONNX Runtime CPU 推理、流式状态和音频链路集成，
> 不代表可用于生产的识别精度。实际产品必须使用自己的数据充分训练，并替换匹配的
> ONNX、MFCC 前端系数和标签文件。

## 1. 总体架构

![AX8850 音频链路](images/framework.png)

图中的波束成形、DOA 和通过关键词控制 ASR 是架构预留项。当前分支的 KWS 将命中写入
终端日志和结果文件。实际处理顺序、CPU/NPU 分工和播放路径见「组件边界」。

## 快速开始

以下命令以 Ubuntu/Debian x86_64 开发机和可通过 SSH 访问的 AX8850 板端为例。
有与源码提交和目标板环境匹配的预编译包时，可直接解压部署。全新检出当前分支后，
请先取得匹配的发布包，或按「详细细节」第 1–3 节从源码构建。

### 1. 克隆项目和模型

```bash
git clone https://github.com/AXERA-TECH/asr-llm-tts-chain.git ax-audio-sdk
cd ax-audio-sdk

# 模型包含大文件；先安装 Git Xet，再克隆到固定目录名。
curl --proto '=https' --tlsv1.2 -sSf \
  https://raw.githubusercontent.com/huggingface/xet-core/refs/heads/main/git_xet/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git xet install
git clone https://huggingface.co/AXERA-TECH/models-for-asr-chain
python3 scripts/fetch-m5-tts.py
```

`models-for-asr-chain/` 是独立模型仓库，也可复制一份已准备好的模型工作目录到项目根目录。
部署前确认 SenseVoice、Qwen3、CAMPPlus、KWS 前端参数和标签、Hojo NPU1 以及 M5 NPU1
资源齐全。大文件应已完成下载。当前自动部署和默认依赖检查始终包含 Hojo 运行文件，
即使 `hojo_tts.enabled: false`。若模型树里还没有 `tts/hojo-npu1/models/`，请按
[Hojo NPU1 模型编译说明](driver/tts/hojo/README.md#编译-npu1-模型)准备。
三个 CPU ONNX 模型随 SDK 提供，位于 `driver/cpu/models/`。

### 2. 解压预编译包

完整构建生成 `build_release_<YYYYMMDD-HHMMSS>_<12位Git提交号>.tar.gz`。日期时间为构建
完成时的开发机本地时间。如果构建开始时有已跟踪文件的未提交修改，版本带 `-dirty`，
表示仅凭提交号无法还原该包的源码。请选择没有 `-dirty` 标记的完整包并核对版本。归档
纳入 Git 后，包内 `commit` 仍指向构建时的源码提交，发布归档提交可以比源码提交更新。

```bash
archive=/path/to/build_release.tar.gz  # 换成实际归档路径
version_info="$(tar -xOzf "$archive" build/VERSION)"
printf '%s\n' "$version_info"
source_commit="$(printf '%s\n' "$version_info" | sed -n 's/^commit=//p')"
git diff --exit-code --stat "$source_commit" HEAD -- . \
  ':(top,exclude)build_release.tar.gz' ':(top,exclude)build_release_*.tar.gz'
```

确认版本信息完整且上述比较没有差异后，在项目根目录解压。

```bash
tar -xzf "$archive"
```

当前完整包包含主管线、ALSA 前端、Qwen3、Hojo 和 M5 worker，CPU 前端动态库、ONNX Runtime、
WeTextProcessing 动态库和中英文归一化规则，以及 `build/VERSION`。CPU ONNX 随源码交付，
板端模型及 KWS 的前端参数和标签按第 1 步准备。

### 3. 准备板端并部署到 AX8850

先登录板端安装运行依赖（以下按 `root` 登录，无需 `sudo`）：

```bash
ssh root@192.168.1.100
apt-get update
apt-get install -y alsa-utils ca-certificates curl lame python3
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
uv --version
exit
```

`uv` 需在部署前安装到 `/usr/local/bin`，部署脚本的非交互 SSH 会话也需要找到它。
回到开发机项目根目录，将板端地址和部署目录替换为实际值后执行：

```bash
TARGET=root@192.168.1.100 TARGET_DIR=/opt/ax-audio-sdk ./scripts/deploy-ax8850.sh
```

### 4. 查看并配置音频设备

登录板端，首次同步 Python 3.12 环境和页面依赖，再启动配置页面：

```bash
ssh root@192.168.1.100
cd /opt/ax-audio-sdk
uv sync --locked
./scripts/check-target-deps.sh
arecord -l
aplay -l
./scripts/start-ui.sh
```

在局域网浏览器访问 `http://<板端IP>:7870`（APM 子页面为 `7871`），按实际的采集和
播放设备保存配置。完整链路的采集和播放都设为 `48000` Hz，通道数按设备能力填写。
优先使用 `hw:CARD=<声卡名>,DEV=0` 绑定设备，参见「输入硬件」。

### 5. 使用脚本开启运行

在板端另一个终端执行：

```bash
cd /opt/ax-audio-sdk
./scripts/run-target.sh
```

默认配置下，`ASR -> Qwen3 -> M5-TTS chain is ready` 表示该组合已启用。请确认日志中没有
`failed to start SenseVoice` 或 ALSA 启动错误，再实际说一句话，核对转录、Qwen 回复和播报。
识别和合成状态可在 `http://<板端IP>:7862` 查看。`run-target.sh` 默认启用状态页，
缺少 `uv` 时会在启动主管线前退出；只运行主管线可用
`RUNTIME_UI_ENABLED=0 ./scripts/run-target.sh`。

运行环境要求见「详细细节」的环境表，板端准备和运行说明见第 4–5 节；第 1–3 节的
交叉编译依赖和步骤仅在自行编译时需要。KWS 默认开启，示例权重仅供链路验证；
仅需 ASR/LLM/TTS 时建议设 `kws.enabled: false`，详见「已知限制与后续方向」。

## 详细细节

下面以 Ubuntu/Debian x86_64 开发机、可通过 SSH 访问的 AX8850 板卡为例。编译产物只能
在 AArch64 AX8850 板端运行。板端固件、AX Engine 动态库和编译时使用的 AX8850 Board
SDK 应保持同一版本，并确认板端已切换为 `BIG_LITTLE`（2+1）VNPU 模式；切换模式后
按板端提示重启。

### 1. 准备开发机

使用匹配的预编译包时，按「快速开始」第 2 步解压，随后按第 4–5 节准备板端、部署并运行。
以下开发机依赖供从源码构建使用。

开发机构建要求与板端运行基线如下；板端版本是已验证环境，其他环境需核对 ABI 兼容性：

| 环境 | 组件 | 要求 / 已验证基线 | 依据 |
| --- | --- | --- | --- |
| 开发机 | CMake | ≥ 3.16 | `driver/llm/CMakeLists.txt`、`driver/tts/hojo/CMakeLists.txt` |
| 开发机 / 板端页面 | Python | ≥ 3.12；项目 `.python-version` 固定为 3.12，可由 `uv` 管理 | `pyproject.toml`、`.python-version` |
| 开发机 / 板端页面 | uv | 开发机生成 WeText 规则，板端启动配置页和状态页。页面依赖用 `uv sync --locked` 同步 | `scripts/prepare-wetext.sh`、`scripts/start-ui.sh`、`scripts/run-target.sh` |
| 开发机 | AArch64 GCC / g++ | Ubuntu 22.04 板端使用 GCC 11.x 与 Jammy ARM64 sysroot；其他环境按用户态匹配 | 下方工具链说明与板端 GCC 11.4 基线 |
| 开发机 | 交叉编译依赖 | ARM64 libc 开发头文件、libgcc、Linux UAPI 头文件和 binutils（如 `libc6-dev-arm64-cross`、`libgcc-11-dev-arm64-cross`、`linux-libc-dev-arm64-cross`、`binutils-aarch64-linux-gnu`） | 完整的 GCC / g++ 交叉工具链与 sysroot |
| 开发机 | ALSA 开发包 | ARM64 `alsa/asoundlib.h` 与 `libasound.so` | `libasound2-dev:arm64` 或板端配套 sysroot |
| 板端 | 系统 / glibc | 已验证 Ubuntu 22.04 / glibc 2.35；产物所需 GLIBC 版本不得高于板端 | `/etc/os-release`、`getconf GNU_LIBC_VERSION` |
| 板端 | libstdc++ | 已验证提供到 `GLIBCXX_3.4.30`；产物所需版本不得高于板端 | `libstdc++.so.6` |
| 板端 | ALSA | 已验证 1.2.6.1（arm64）；采集/播放检查需 `alsa-utils` | `libasound2`、`arecord`、`aplay` |
| 板端 | 系统 Python | 启动配置页的端口检查需要可用的 `python3`；页面本身使用 uv 的 Python 3.12 | `scripts/start-ui.sh` |
| 开发机 / 板端 | AX 运行时 | Board SDK 须与板端固件配套，板端需 `/soc/lib`，核心库建议按 SHA-256 对齐 | `libax_sys.so`、`libax_engine.so`、`libax_interpreter.so` |

产物依赖 AX 动态库；版本不符可能表现为 `dlopen` 失败或段错误，日志不一定直接提示
版本问题。配套 SDK 的获取与 SHA-256 对比见第 2 节。

安装 Git、CMake、AArch64 交叉编译器及 ARM64 ALSA 开发包。下面是 Ubuntu/Debian
Multi-Arch 的便捷方案：

```bash
sudo dpkg --add-architecture arm64
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake curl file git git-lfs openssh-client tar unzip \
  gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libasound2-dev:arm64
git lfs install
```

上述包会提供 `aarch64-linux-gnu-gcc/g++`、ALSA 头文件及通常位于
`/usr/lib/aarch64-linux-gnu/libasound.so` 的 ARM64 链接库。用下面的命令确认，而不要把
x86_64 的 `libasound.so` 传给交叉编译器：

```bash
aarch64-linux-gnu-g++ --version
cmake --version
dpkg -L libasound2-dev:arm64 | grep '/libasound\.so$'
```

若遇到 `bits/wordsize.h` 缺失、汇编器 `as: not found` 等错误，先检查 ARM64 libc、
libgcc、Linux UAPI 头文件与 binutils 是否齐全，并核对 sysroot 和编译器版本；
不要混用不同发行版的交叉开发包。

交叉编译成功不代表产物一定与板端 C/C++ 运行库兼容。这里需要分别匹配两套内容：

- `AX650_SDK_ROOT` 中的 AX 头文件和动态库必须匹配板端固件/驱动版本；
- 交叉编译器和 sysroot 必须匹配板端用户态的 glibc、libstdc++ 和 ALSA ABI。

先在板端检查实际环境，不要仅根据开发机发行版或 BSP 仓库名称推断：

```bash
uname -a
cat /etc/os-release
gcc --version | head -n 1
getconf GNU_LIBC_VERSION
dpkg-query -W libc6 libstdc++6 libasound2 2>/dev/null
strings /usr/lib/aarch64-linux-gnu/libstdc++.so.6 \
  | grep -oE 'GLIBCXX_[0-9.]+' | sort -Vu | tail -n 1
cat /proc/ax_proc/version 2>/dev/null
readelf -p .comment /soc/lib/libax_engine.so 2>/dev/null
```

当前已验证的一块 AX8850N 板卡环境为 Ubuntu 22.04、GCC 11.4、glibc 2.35、
`GLIBCXX_3.4.30`、ALSA 1.2.6.1 和 AX 驱动/固件 V3.10.2。其内核与 AX Engine 库由
Arm GNU Toolchain 9.2.1 编译，但应用程序应使用与 Ubuntu 22.04 用户态兼容的 GCC 11
交叉工具链和 Jammy ARM64 sysroot。最终产物的 `GLIBC_*`/`GLIBCXX_*` 要求不能高于
板端提供的版本。

AX8850N BSP SDK `v1.45.0_p39` 自带 README 推荐 Arm GNU Toolchain 9.2-2019.12；该建议
适用于与它配套的 BSP/固件，不能据此假定其 `msp/out` 动态库与更高版本板端固件兼容。

确认板端确实与 `v1.45.0_p39` 配套时，按该 BSP 的说明安装工具链：

```bash
mkdir -p "$HOME/opt"
wget https://developer.arm.com/-/media/Files/downloads/gnu-a/9.2-2019.12/binrel/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu.tar.xz
tar -xJf gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu.tar.xz -C "$HOME/opt"
export PATH="$HOME/opt/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu/bin:$PATH"
```

如果开发机发行版不支持 Multi-Arch，也可使用与板端匹配的 AArch64 sysroot；其中必须
包含 `alsa/asoundlib.h` 和 ARM64 `libasound.so`。标准 sysroot 的 `usr/include`、
`usr/lib/aarch64-linux-gnu` 等常见布局会被自动识别；非标准布局可分别通过
`ALSA_INCLUDE_DIR`、`ALSA_LIBRARY` 指定。工具链被解包到用户目录且不能自动定位其
sysroot 时，再设置 `CROSS_SYSROOT`，构建脚本会向直接编译和全部 CMake 子构建传递
`--sysroot`。

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)。下文使用它选择 Python
3.12、准备 WeText 规则和同步页面依赖。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

### 2. 获取源码、模型和 AX8850 Board SDK

```bash
git clone https://github.com/AXERA-TECH/asr-llm-tts-chain.git ax-audio-sdk
cd ax-audio-sdk

# 模型包含大文件；先安装 Git Xet，再克隆到固定目录名。
curl --proto '=https' --tlsv1.2 -sSf \
  https://raw.githubusercontent.com/huggingface/xet-core/refs/heads/main/git_xet/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git xet install
git clone https://huggingface.co/AXERA-TECH/models-for-asr-chain
uv run --no-project --python 3.12 python scripts/fetch-cpu-frontend.py
uv run --no-project --python 3.12 python scripts/fetch-m5-tts.py

# 如需在开发机运行配置页面，按 uv.lock 同步依赖。
uv sync --locked
```

模型准备要求见「快速开始」第 1 步。ARM64 ONNX Runtime 默认放在 `build/deps/onnxruntime/`，
也可用 `ONNXRUNTIME_ROOT` 指向已有的 SDK。WeText 板端动态库及中英文规则在选定工具链后准备。

从板卡厂商提供的、与板端固件匹配的 SDK 包获取 `include/` 和 `lib/`。AX-Pi Pro
可参考官方 [AX8850N BSP SDK](https://github.com/AXERA-TECH/ax650n_bsp_sdk)；下面的版本
只是公开示例，实际项目应优先使用板端配套版本：

```bash
mkdir -p "$HOME/opt"
git clone --depth 1 --branch v1.45.0_p39 \
  https://github.com/AXERA-TECH/ax650n_bsp_sdk.git "$HOME/opt/ax650n_bsp_sdk"
export AX650_SDK_ROOT="$HOME/opt/ax650n_bsp_sdk/msp/out"
test -d "$AX650_SDK_ROOT/include" && test -d "$AX650_SDK_ROOT/lib"
```

如果板端将配套头文件和运行库安装在 `/soc/include`、`/soc/lib`，可直接同步一份用于
链接，避免误用其他固件版本的公开 BSP。下列操作不会修改板端；执行前将示例 IP 替换
为实际地址：

```bash
mkdir -p "$HOME/opt/ax650-board-sdk"
ssh root@192.168.1.100 'tar -C /soc -cf - include lib' \
  | tar -C "$HOME/opt/ax650-board-sdk" -xf -
export AX650_SDK_ROOT="$HOME/opt/ax650-board-sdk"

# 至少对比三个核心库；本地和板端结果必须一致。
sha256sum "$AX650_SDK_ROOT"/lib/libax_{engine,interpreter,sys}.so
ssh root@192.168.1.100 'sha256sum /soc/lib/libax_{engine,interpreter,sys}.so'
```

### 3. 交叉编译

整体构建脚本读取 `AX650_SDK_ROOT`。沿用第 2 节已核对版本的 SDK，下面任选一组
交叉编译环境。使用 Multi-Arch 安装 ALSA 时，可指定头文件和 ARM64 库路径。

```bash
test -d "$AX650_SDK_ROOT/include" && test -d "$AX650_SDK_ROOT/lib"
export ALSA_INCLUDE_DIR=/usr/include
export ALSA_LIBRARY=/usr/lib/aarch64-linux-gnu/libasound.so
export CC=aarch64-linux-gnu-gcc CXX=aarch64-linux-gnu-g++
```

使用板端配套工具链/sysroot 时，命令形式如下；编译器名称以实际工具链为准：

```bash
export PATH="$HOME/opt/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu/bin:$PATH"
export AX650_SDK_ROOT="$HOME/opt/ax650n_bsp_sdk/msp/out"
export CROSS_SYSROOT=/path/to/aarch64-sysroot
# ALSA_SYSROOT 默认继承 CROSS_SYSROOT；也可单独指向另一个含 ALSA 的 sysroot。
export CC=aarch64-none-linux-gnu-gcc CXX=aarch64-none-linux-gnu-g++
```

Ubuntu 22.04/GCC 11 板端对应的命令形式为：

```bash
export AX650_SDK_ROOT=/path/to/sdk-synced-from-board-soc
export CROSS_SYSROOT=/path/to/ubuntu-jammy-arm64-sysroot
export CC=aarch64-linux-gnu-gcc-11 CXX=aarch64-linux-gnu-g++-11
```

使用同一套工具链准备 WeText 板端动态库，再执行整体构建。

```bash
./scripts/prepare-wetext.sh --arm64 && ./scripts/build.sh
```

检查发布所需的八个构建产物和 WeText 动态库。`file` 的 ELF 架构应为 AArch64。

```bash
artifacts=(audio-pipeline run-alsa-apm qwen3-worker hojo-tts-resident m5-tts-worker
           libfastenhance.so libten-vad-cpu.so libonnxruntime.so.1 libwetext_processor_c.so)
ls -l "${artifacts[@]/#/build/}"
file "${artifacts[@]/#/build/}"
```

完整构建成功后，`Release packaged:` 会给出项目根目录中新包的路径。包内有上述产物、
`build/VERSION`、相关许可证和声明、`build/wetext-notices.txt`，以及模型目录中四个 WeText
归一化 FST。`build/VERSION` 记录完整提交、Git 版本和带时区的构建日期。SDK 源码、配置、
CPU ONNX 和各板端推理模型按「快速开始」第 1 步一并准备。

新包生成并通过可读性检查后，脚本会删除项目根目录中的历史 `build_release_*.tar.gz`
及旧的 `build_release.tar.gz`，只保留本次生成的包。编译或打包失败时会保留历史包。
缺少 ALSA 开发文件、AX SDK 或 ARM64 ONNX Runtime 时可能只编译部分目标，构建脚本会
跳过打包。缺少 WeText 清单中的文件会导致打包失败。

解压前按「快速开始」第 2 步核对包内版本，再按第 4–5 节部署、配置并运行。

部署前还应检查运行库版本要求。下面输出中的最高版本不能高于板端提供的版本：

```bash
readelf --version-info build/audio-pipeline | grep -oE 'GLIBC(X{2})?_[0-9.]+' | sort -Vu
readelf --version-info build/qwen3-worker | grep -oE 'GLIBC(X{2})?_[0-9.]+' | sort -Vu

# 在 AX8850 板端执行
getconf GNU_LIBC_VERSION
strings /usr/lib/aarch64-linux-gnu/libstdc++.so.6 2>/dev/null \
  | grep -oE 'GLIBCXX_[0-9.]+' | sort -Vu | tail -n 1
```

若 `build.sh` 显示 `skipped run-alsa-apm`，说明 ALSA 头文件或 `ALSA_LIBRARY` 不正确；
若显示 `skipped AX650 runtime components`，请核对 `AX650_SDK_ROOT` 下的 `include/` 和
`lib/`。若显示 `skipped CPU frontend assets`，请准备好 ARM64 ONNX Runtime 后重新构建。

### 4. 准备板端并部署

首次部署前，先在 AX8850 板端安装 ALSA 工具、MP3 编码器和 `uv`。以下命令假定以
`root` 登录，因此不使用 `sudo`：

```bash
apt-get update
apt-get install -y alsa-utils ca-certificates curl lame python3
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
uv --version
```

如果板端软件源没有 `lame`，也可安装带 `libmp3lame` 编码器的 FFmpeg；没有 MP3
编码器时，识别仍可运行，但话段不会归档为 MP3。这里把 `uv` 安装到
`/usr/local/bin`，确保部署脚本的非交互 SSH 会话也能找到它。`uv` 必须在第一次部署前
可用，因为部署脚本最后会在板端执行依赖检查。

回到开发机，推荐先配置 SSH 公钥，然后增量部署。将示例 IP 和目录替换为实际值：

```bash
ssh-copy-id root@192.168.1.100
TARGET=root@192.168.1.100 \
TARGET_DIR=/opt/ax-audio-sdk \
./scripts/deploy-ax8850.sh
```

脚本按大小和 SHA-256 增量传输生产文件及模型，随后在板端迁移配置、对 `run-alsa-apm`
执行 `ldd`，并检查运行清单与 `uv`。
若只能使用密码登录，可先在开发机安装 `sshpass`，再设置
`SSH_PASSWORD='板端密码'`；不要把密码写入 README、脚本或 Git。

### 5. 配置并运行

在板端工程目录首次同步 Python 环境并检查依赖：

```bash
cd /opt/ax-audio-sdk
uv sync --locked
./scripts/check-target-deps.sh
arecord -l
aplay -l
```

在板端终端 A 启动配置页面：

```bash
cd /opt/ax-audio-sdk
./scripts/start-ui.sh
```

浏览器访问 `http://<板端IP>:7870` 配置完整音频链路，WebRTC APM 子页面默认使用
`7871` 端口。根据 `arecord -l`、`aplay -l` 的结果核对采集/播放设备和通道数，将两个
采样率都设为 `48000` Hz 后保存。配置写入 `config/sdk-config.yaml`，程序启动后修改不会实时生效，
需要重启主管线。页面默认监听所有网卡且没有登录认证，仅应暴露在可信局域网中。

在板端终端 B 启动实时链路：

```bash
cd /opt/ax-audio-sdk
./scripts/run-target.sh
```

浏览器访问 `http://<板端IP>:7862` 可查看 KWS、ASR、Qwen3 和当前 TTS 的运行结果。按
`Ctrl+C` 停止链路；`run-target.sh` 会同时停止它启动的状态页面。端口被占用时可参考
“配置页面”和“板端运行”章节通过环境变量修改。若不需要状态页面，可执行
`RUNTIME_UI_ENABLED=0 ./scripts/run-target.sh`，此时主管线运行不依赖 `uv`。

### 脚本速查

| 脚本 | 执行位置 | 用途 |
| --- | --- | --- |
| `scripts/fetch-cpu-frontend.py` | 开发机 | 准备固定版本的 ARM64 ONNX Runtime。 |
| `scripts/compile-hojo-npu1.py` | 开发机 | 校准 Hojo 声学子图并编译为 NPU1，组装 13 个模型和部署校验清单。 |
| `scripts/fetch-m5-tts.py` | 开发机 | 下载并校验上游 NPU1 模型、INT8 权重表和参考音频。 |
| `scripts/prepare-wetext.sh` | 开发机 | 生成中英文口语化规则，编译板端或本机 C++ 动态库。 |
| `scripts/compile-m5-npu1.py` | 开发机 | 用 Pulsar2 8.0 复现旧版 M5 NPU1 子图。 |
| `scripts/build.sh` | 开发机 | 交叉编译生产组件到 `build/`；完整构建后生成含日期和 Git 版本的预编译包，并清理历史发布包。 |
| `scripts/deploy-ax8850.sh` | 开发机 | 通过 SSH 增量部署生产白名单，校验文件并在板端执行依赖检查。 |
| `scripts/migrate-config.sh` | 开发机或 AX8850 板端 | 迁移旧版模型路径和 TTS 配置，保留自定义设置并创建备份。 |
| `scripts/check-target-deps.sh` | AX8850 板端 | 检查默认运行清单中的文件可读性和 `uv`，提示 ALSA、`aplay` 和 MP3 编码器的状态。 |
| `scripts/start-ui.sh` | 开发机或 AX8850 板端 | 启动主配置页（默认 `7870`）和 APM 配置页（默认 `7871`）；只修改 YAML，不启动音频链路。 |
| `scripts/run-target.sh` | AX8850 板端 | 设置运行时动态库路径，启动 C++ 主管线及状态页（默认 `7862`），并统一处理退出信号。 |
| `scripts/clean-history.sh` | AX8850 板端 | 删除配置所指向的转录、LLM、TTS、临时音频、MP3 和说话人历史；不删除模型与配置。 |

### 组件边界

```text
ALSA 采集（48 kHz, S16_LE）
        │ 10 ms 帧
        ▼
run-alsa-apm ── WebRTC APM（AEC/NS/AGC/高通）
        │ stdout：单声道 48 kHz S16_LE
        ▼
audio-pipeline（C++）
        ├─ KWS：降噪前旁路监听，48→16 kHz，10 ms/帧，外部状态流式推理
        ├─ FastEnhance：48 kHz、512 samples/hop，实时降噪
        │       └─ 可选监听：增强音频经 stdin 回写 APM，输出到 ALSA 播放设备
        ├─ 63 tap 低通 + 3:1 抽取：48 kHz → 16 kHz
        ├─ TEN-VAD：默认 16 ms hop，独立 worker 和缓冲队列
        └─ 话段累积 → WAV 临时文件 → SenseVoice → transcript.txt + MP3
                                      └─ Cell 内净文本 → Qwen3（NPU2）→ llm.txt
                                                               └─ WeTextProcessing → 分段 → M5-TTS（NPU1）→ 流式 PCM
                                                                      └─ 24→48 kHz → 与监听信号混音 → ALSA
```

| 层次 | 组件 | 主要职责 |
| --- | --- | --- |
| 设备/前端 | `build/run-alsa-apm`（源码在 `driver/alsa_briage/`） | 打开 ALSA，逐 10 ms 处理 WebRTC APM。`--stdout` 输出处理后的左声道 PCM，采样率随采集配置。 |
| 管线编排 | `framework/audio_pipeline.cpp` | 连接子进程、调度 FastEnhance/VAD/ASR、管理话段和退出冲刷。 |
| 降噪 | `driver/ns` + `driver/cpu/models/fastenhance_48k.onnx` | ONNX Runtime CPU，48 kHz STFT/ISTFT 与流式 GRU 状态。 |
| KWS | `driver/kws` + `driver/cpu/models/kws_75k_streaming.onnx` | 降噪前的 75k 外部状态流式监听，在独立低优先级线程使用 ONNX Runtime CPU。队列拥塞时丢弃旧帧并重置状态。前端系数和标签来自 `models-for-asr-chain/kws`。 |
| VAD | `build/libten-vad-cpu.so` + `driver/cpu/models/ten-vad.onnx` | 保留 TEN-VAD 的特征处理和循环状态，使用 ONNX Runtime CPU 推理。 |
| ASR | `driver/asr/sensevoice` + `libax_asr_api.so` | 管线通过共享库直接调用 SenseVoice，绑定 NPU2（BIG 双核）。 |
| LLM | `driver/llm` + `models-for-asr-chain/llm/qwen3-1.7b` | 可选的 Qwen3-1.7B AX8850/NPU2 常驻 worker。 |
| TTS | `driver/tts/m5` + `models-for-asr-chain/tts/m5-npu1-int8` | 默认使用 M5-TTS，在 LITTLE/NPU1 合成并逐块送入 ALSA 队列。配置支持切换到 Hojo。 |
| 说话人 | `driver/campplus` + `models-for-asr-chain/campplus/campplus.axmodel` | 默认关闭的 AX8850 NPU1 CAMPPlus 流式 embedding；每 0.75 s 采样一次，话段结束后聚类并持久化 SpeakerTable。VAD 拼接点用于净化跨拼接点的 embedding 窗口，并校正二次语音分割边界。 |
| 配置 | `framework/configui`、`config/sdk-config.yaml` | 一个 YAML 配置源；页面保存采用临时文件和原子替换。`audio-pipeline` 解析全量配置，`run-alsa-apm` 只解析 `audio`、`buffers`、`apm` 和必要的 `runtime` 字段。 |

AX Engine 以 `BIG_LITTLE`（2+1）模式运行。SenseVoice 与 Qwen3 在 BIG/NPU2
（affinity `0x1`）按输入顺序完成识别和生成。当前 TTS 和可选的 CAMPPlus 在
LITTLE/NPU1（affinity `0x2`）使用独立的锁。CPU 前端不占用 VNPU。

M5 播报线程在启动时加载 WeTextProcessing C++ 动态库与中英文规则。Qwen 文本流中的数字、百分数、
金额、日期和网址在表达式边界明确后完成口语化，再进入分段器。比如 `12.5%` 在中文回复里读成
「百分之十二点五」，`example.com` 读成「example 点 com」。完成分段后立即提交 NPU1 合成，PCM 逐块进入
播放队列。界面和 `llm.txt` 保留 Qwen 原文。切换到 Hojo 时，每段 WAV 生成后即入播放队列。

本机可运行 `./scripts/prepare-wetext.sh --host` 安装 C++ 动态库，然后运行
`./framework/m5/tests/run_stream_test.sh --wetext` 验证跨 token 口语化以及 Qwen 结束前的 M5 提交。
板端启动直接使用编译后的动态库与规则文件。
Hojo 超出 `hojo_tts.backlog_threshold` 时清空积压子帧并播放对应音色的慢说提示。常驻 Hojo 在终端记录每段
合成耗时、音频时长和 RTF。编译方式见 [Hojo 运行器](driver/tts/hojo/README.md)。
M5 的流式实现见 [M5-TTS 运行器](driver/tts/m5/README.md)。

### KWS 模型与替换要求

KWS 从 WebRTC APM 输出、FastEnhance 降噪输入之前旁路取音，在独立低优先级线程中把
48 kHz PCM 转成 16 kHz、每 10 ms 生成一帧 MFCC，并通过 ONNX Runtime CPU 执行外部状态流式推理。主管线使用有界队列；KWS 来不及处理时丢弃旧帧并重置
流式状态，不让监听任务反向阻塞降噪、VAD 或 ASR。

随包网络共有 **74,736 个可训练参数（约 75k）**，输出 8 类，类别 0/1 固定为
`_silence_` 和 `_unknown_`。当前随包权重未充分训练，仅适合功能和性能冒烟测试；其
验证集结果不能作为产品精度指标。用户应使用目标关键词、真实麦克风、噪声和远近场
数据重新训练、验证并导出兼容的 float32 ONNX。

替换模型时同步准备以下三个文件，并在同一份配置中更新路径。

- `kws.model_path`：匹配 MFCC 配置和六个外部状态的 float32 ONNX。
- `kws.frontend_path`：与训练时完全一致的窗函数、Mel、DCT 和归一化系数 `frontend.bin`。
- `kws.labels_path`：逐行标签文件；前两行必须是 `_silence_`、`_unknown_`，其余顺序必须
  与模型输出维度一致。

当前 C++ 运行时固定检查 40 维 MFCC、8 类输出和 6 组外部状态。如果用户改变类别数、
特征维度或状态数量，还需要同步修改并重新构建 `driver/kws`，不能只在 Gradio 页面中
改路径。后处理可在“KWS 监听”页面配置概率阈值、连续稳定帧数和触发冷却时间；只有
消抖后的类别 2 及以上结果会写入终端及 `kws.output_file`。

完整链路使用单声道 48 kHz、16-bit little endian 原始 PCM 连接 `run-alsa-apm --stdout`
和 `audio-pipeline`。APM 输出遵循采集配置，完整链路的采集和播放均应设为 48 kHz。
启用扬声器播放和 `fastenhance.monitor_enabled` 后，增强后的 PCM 由独立线程回写
APM 的 reverse stream。TTS 的 24 kHz 单声道输出会转成 48 kHz；开启监听时与增强信号
饱和相加，否则单独播放。最终信号既作为 AEC 播放参考，也送到
`audio.playback.device`；播放线程异常不会改变 VAD/ASR 主数据流。

## 2. 目录结构

```text
.
|--- config/
|    |--- sdk-config.yaml             # 默认运行配置，可通过 CONFIG 指定其他文件
|    |--- default-config.yaml         # 迁移和首次部署使用的模板
|    |--- aarch64-linux.ini           # 交叉编译约定
|--- framework/
|    |--- audio_pipeline.cpp          # C++ 主管线
|    |--- configui/                    # Gradio 配置/运行状态页面和配置解析器
|    |--- m5/                          # M5 流式调度、文本归一化和测试
|--- driver/
|    |--- alsa_briage/                 # ALSA + WebRTC APM 前端
|    |--- apm/                         # 随 SDK 提供的 WebRTC APM 头文件/库
|    |--- cpu/                         # CPU 前端构建、ONNX Runtime 头文件和模型
|    |    |--- models/                 # FastEnhance、KWS、TEN-VAD 的 ONNX
|    |--- kws/                         # CPU KWS 运行时
|    |--- ns/                          # FastEnhance CPU C API 与 DSP
|    |--- vad/                         # TEN-VAD CPU 源码与 C API
|    |--- asr/
|    |    |--- sensevoice/             # AX8850 ASR 适配库和头文件
|    |--- llm/                          # Qwen3 runner、常驻 worker 与 AX-LLM 源码
|    |--- tts/m5/                       # M5-TTS NPU1 常驻程序与上游资源清单
|    |--- tts/hojo/                     # Hojo NPU1 运行器与构建依赖
|--- models-for-asr-chain/             # 独立模型仓库，放在项目根目录
|    |--- kws/artifacts/ax650/         # CPU KWS 使用的 frontend.bin 和 labels.txt
|    |--- campplus/                    # CAMPPlus AXModel
|    |--- ns/
|    |    |--- fastenhance/             # 旧版 FastEnhance AXModel
|    |--- vad/
|    |    |--- ten-vad/                # 旧版 TEN-VAD AXModel
|    |--- asr/
|    |    |--- sensevoice/             # SenseVoice AXModel、词表和 tokenizer 资源
|    |--- llm/
|    |    |--- qwen3-1.7b/              # Qwen3-1.7B NPU2 分层 AXModel
|    |--- tts/
|    |    |--- hojo-npu1/                # Pulsar2 生成的 Hojo NPU1 模型
|    |    |--- m5/                       # 上游 M5 模型和参考音频
|    |    |--- m5-npu1-int8/             # 上游 NPU1 模型、INT8 主机权重和参考音频
|    |    |--- wetext/                  # M5 使用的中英文归一化 FST
|--- build/                            # 构建产物（不保证已预生成）
|--- scripts/                          # 构建后检查、部署、启动和清理脚本
```

## 3. 输入硬件

音频采集支持符合标准 USB Audio Class（UAC）协议的设备。设备通过 AX8850 的 USB
接口接入后，由 ALSA 负责枚举和采集；SDK 不要求厂商专用 SDK 或额外的 USB 驱动。
常见可用设备包括：

- USB 外置声卡（Line-in、麦克风输入等）；
- USB 麦克风阵列和会议麦克风；
- 支持 UAC 的 Type-C 耳机或 Type-C 转 USB 音频适配器；
- 其他在 Linux ALSA 中显示为 `hw:*` 或 `plughw:*` 的 UAC 采集设备。

如果设备同时提供播放端点，可以将其配置为 `audio.playback.device`，用于监听增强
后的音频或提供 AEC 的播放参考。完整链路使用 48 kHz S16_LE，采集和播放采样率均设为
`48000`。默认配置使用双声道设备，APM 向主管线输出处理后的左声道。设备通道数按实际
ALSA 能力配置。

接入板端后先确认 ALSA 是否识别设备：

```bash
arecord -l                         # 查看采集卡和设备编号
aplay -l                           # 查看播放卡和设备编号
# 将 <采集声卡名> / <播放声卡名> 替换为上面输出中 card N: 后、方括号前的标识。
arecord -D 'hw:CARD=<采集声卡名>,DEV=0' -f S16_LE -r 48000 -c 1 -d 3 /tmp/uac-test.wav
aplay -D 'hw:CARD=<播放声卡名>,DEV=0' /tmp/uac-test.wav
```

数字卡号会随 USB 枚举顺序变化，例如重启后从 card 4 变为 card 3。建议在配置中也按
声卡名绑定：`audio.capture.device: hw:CARD=<采集声卡名>,DEV=0`、
`audio.playback.device: hw:CARD=<播放声卡名>,DEV=0`。设备号 `DEV=0` 也需按实际结果修改；
有多个同名 USB 设备时，需先核对 ALSA 标识是否能区分它们。

若播放音量过低，先查看声卡混音控件；存在 `DAC VOLUME` 时可按已验证设备的设置调整：

```bash
amixer -c '<播放声卡名>' scontrols
amixer -c '<播放声卡名>' sset 'DAC VOLUME' 150
```

`DAC VOLUME` 的名称和取值范围依声卡而定，`150` 是已验证设备的参考值。

根据实际枚举结果修改 `config/sdk-config.yaml` 中的
采集和播放设备、通道数和采样率。若设备对精确硬件参数
有限制，可先使用 `plughw:*` 验证链路，再调整为稳定的 `hw:*` 配置。

自制音频采集设备可以参考 `https://github.com/zzwang859/STM32F407_USB_Audio_48Khz_8ch_screen` 其中有完整的软硬件实现。

## 4. 编译

### 主机侧准备

- Linux 主机、CMake、Make 和与板端固件 ABI 匹配的 AArch64 交叉编译器（脚本默认
  名称为 `aarch64-linux-gnu-g++`；已验证的 Ubuntu 22.04 板端使用 GCC 11.x，
  BSP 推荐的 GCC 9.2 需按配套固件与用户态另行核对）。
- 目标板 sysroot 中的 ALSA 头文件和 ARM64 `libasound.so`，用于生成
  `run-alsa-apm`；不能链接开发机的 x86_64 ALSA 库。
- AX8850 Board SDK（包含 `include/`、`lib/`），用于构建 Qwen3、TTS 和 CAMPPlus 运行器。
- ARM64 ONNX Runtime，用于 KWS、FastEnhance 和 TEN-VAD。完整打包还需要 WeTextProcessing
  板端动态库和中英文归一化规则。

APM 预编译库已位于 `driver/apm`。可以使用系统安装的 ARM64 ALSA 开发包，也可以使用
板端配套 sysroot。完整构建及发布条件见「详细细节」的「交叉编译」。

### Hojo 专用 ax-llm

Hojo 运行器使用下面这套源码与补丁，可随 `scripts/build.sh` 构建。

| 项目 | 固定值 |
| --- | --- |
| 上游仓库 | `https://github.com/AXERA-TECH/ax-llm.git` |
| 本地源码 | `driver/tts/hojo/third_party/ax-llm` |
| 基线提交 | `dfc4ff38bc187de6e99464bcbf9ef4bfa4c11fb4` |
| 必需补丁 | `driver/tts/hojo/third_party/patches/ax-llm-core.patch` |
| 补丁 SHA-256 | `29791565b7b40be48d93865a6e0fa9736762a509f77f29cb3b09e5406df70338` |

补丁修改 `LLM.cpp`、`LLM.hpp` 和 AX8850 model runner，实现 Hojo 所需的生成 token、
隐藏状态及 KV Cache 重置接口。缺少补丁或使用其他 ax-llm 基线时，程序可能仍能成功
加载并生成 WAV，但实际音频会成为错乱语音或杂声；这不是可忽略的 ABI 警告。

`driver/tts/hojo/CMakeLists.txt` 将该源码单独编译成静态库
`hojo_axllm_runtime`，并链接到 `hojo-tts-resident`。
Qwen3 继续使用 `driver/llm/third_party/ax-llm`。两份运行时分别位于不同可执行进程，
可以共存，但禁止把 Hojo 改回 Qwen3 的 ax-llm 构建目标。

全新检出的 SDK 已包含构建所用的 Hojo 源码。需要单独重建上游基线或审查补丁时，
在 SDK 根目录执行以下命令，在临时目录检出上游并应用补丁。

```bash
hojo_src="$(mktemp -d)/ax-llm"
hojo_patch="$PWD/driver/tts/hojo/third_party/patches/ax-llm-core.patch"
git clone https://github.com/AXERA-TECH/ax-llm.git "$hojo_src"
git -C "$hojo_src" checkout --detach dfc4ff38bc187de6e99464bcbf9ef4bfa4c11fb4
git -C "$hojo_src" submodule update --init --recursive
sha256sum "$hojo_patch"
git -C "$hojo_src" apply "$hojo_patch"
git -C "$hojo_src" rev-parse HEAD
git -C "$hojo_src" status --short
```

在临时检出应用补丁后，最后一条命令应只显示 `LLM.cpp`、`LLM.hpp`、
`ax_model_runner_ax650.cpp` 和 `ax_model_runner_ax650.hpp` 四个文件被修改。
SDK 中的 Hojo 源码还包含 NPU1 绑核改动。升级或替换 Hojo 的 ax-llm 时，应同时移植
补丁和该集成改动，并通过常驻进程连续合成及完整
`ASR → Qwen3 → Hojo` 链路测试后才能使用。

### 构建命令

```bash
cd ax-audio-sdk

# 推荐显式指定板端 SDK、完整 sysroot 和 C/C++ 编译器；版本以板端用户态为准
export AX650_SDK_ROOT=/path/to/ax650-board-sdk
export CROSS_SYSROOT=/path/to/aarch64-sysroot
export CC=aarch64-linux-gnu-gcc-11 CXX=aarch64-linux-gnu-g++-11
./scripts/prepare-wetext.sh --arm64 && ./scripts/build.sh
```

若编译器自带 sysroot，可沿用「交叉编译」中的相应环境设置。完整产物和发布包的核对方法
见该节。直接在 CMake 或 IDE 中配置 Qwen3 时，用 `AX650_SDK_DIR` 指向含 `include/`
和 `lib/` 的板端 SDK，并传入 AArch64 工具链文件。

```bash
cmake -S driver/llm -B build/qwen3-worker-standalone \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/driver/llm/toolchains/ax650-aarch64.cmake" \
  -DAX650_SDK_DIR=/path/to/ax650-board-sdk
cmake --build build/qwen3-worker-standalone --target qwen3-worker -j2
```

FastEnhance 也可以单独重建：

```bash
ONNXRUNTIME_ROOT=build/deps/onnxruntime \
CROSS_SYSROOT=/path/to/aarch64-sysroot \
CXX=aarch64-linux-gnu-g++ ./driver/ns/build-fastenhance.sh
```

## 5. AX8850 板端部署

### 自动部署（推荐）

`scripts/deploy-ax8850.sh` 只处理生产运行白名单，并用文件大小和 SHA-256 比较
开发机与板端文件；已存在且内容相同的模型不会重复传输。变更文件先写入板端同目录
的临时文件，校验成功后再原子替换。随后在板端迁移配置，对 `build/run-alsa-apm` 执行
`ldd`，再运行 `check-target-deps.sh`。默认目标为 `root@10.126.29.18`，目标目录为
`/root/asr-chain`，均可通过环境变量覆盖。

默认 `DEPLOY_CONFIG=preserve` 会以板端现有配置为基础迁移。首次部署从默认模板创建运行
配置。旧配置中的出厂 CPU 模型路径、TTS 资源路径和部分旧默认值会更新，缺少的 KWS 段
及新增 ASR/TTS 参数会补齐。迁移按实际修改创建相应备份，例如 `.pre-kws.bak` 和
`.pre-m5-npu1-int8.bak`。部署后可查看迁移输出确认修改。

```bash
TARGET=root@192.168.1.20 \
TARGET_DIR=/opt/ax-audio-sdk \
./scripts/deploy-ax8850.sh
```

使用密码登录时可提供 `SSH_PASSWORD`（更推荐配置 SSH 公钥）：

```bash
SSH_PASSWORD='***' TARGET=root@192.168.1.20 ./scripts/deploy-ax8850.sh
```

只有明确需要用开发机配置覆盖板端配置时才使用：

```bash
DEPLOY_CONFIG=replace SSH_PASSWORD='***' ./scripts/deploy-ax8850.sh
```

### 手动部署

建议直接使用 [自动部署脚本](scripts/deploy-ax8850.sh)。手动部署时从同一版本的 SDK、
构建产物和已准备好的模型中复制运行文件，保持以下相对路径。

```text
build/audio-pipeline
build/run-alsa-apm
build/libfastenhance.so
build/qwen3-worker
build/hojo-tts-resident
build/m5-tts-worker
driver/apm/lib/libwebrtc-audio-processing-2.so.1
build/libten-vad-cpu.so
build/libonnxruntime.so.1
driver/asr/sensevoice/lib/libax_asr_api.so
config/default-config.yaml
config/sdk-config.yaml                         # 有自定义板端配置时保留现有文件
scripts/{run-target,check-target-deps,migrate-config,clean-history,start-ui}.sh
.python-version
pyproject.toml
uv.lock
framework/configui/{apm-config-ui,sdk-config-ui,runtime-ui}.py
driver/cpu/models/fastenhance_48k.onnx
driver/cpu/models/ten-vad.onnx
driver/cpu/models/kws_75k_streaming.onnx
models-for-asr-chain/kws/artifacts/ax650/{frontend.bin,labels.txt}
models-for-asr-chain/campplus/campplus.axmodel
models-for-asr-chain/asr/sensevoice/{sensevoice.axmodel,tokens.txt,am.mvn,
  chn_jpn_yue_eng_ko_spectok.bpe.model}
models-for-asr-chain/llm/qwen3-1.7b/{config.json,post_config.json,qwen3_tokenizer.txt,
  model.embed_tokens.weight.bfloat16.bin,qwen3_post.axmodel,
  qwen3_p128_l0_together.axmodel ... qwen3_p128_l27_together.axmodel}
driver/tts/m5/npu1-model-manifest.txt
driver/tts/m5/wetext-runtime-files.txt
driver/tts/hojo/runtime-files.txt
```

再按以下三个清单补充资源。即使选择 M5-TTS，默认依赖检查也会检查 Hojo 条目。

- [M5 NPU1 模型清单](driver/tts/m5/npu1-model-manifest.txt)。第三列路径相对于
  `models-for-asr-chain/tts/m5-npu1-int8/`，含模型、权重、参考音频和许可文件。
- [WeText 运行清单](driver/tts/m5/wetext-runtime-files.txt)。路径相对于 SDK 根目录，含
  `build/libwetext_processor_c.so`、许可说明和四个中英文 FST。
- [Hojo 运行清单](driver/tts/hojo/runtime-files.txt)。路径相对于 SDK 根目录，含 NPU1 模型及
  配套资源。如果准备了积压提示音，一并复制 `models-for-asr-chain/tts/hojo/notices/*.wav`。

手动复制运行库和模型时，随包已有的 ONNX Runtime、TEN-VAD 和 M5 许可证及声明也按原路径保留。

板端首次运行前，按「准备板端并部署」安装 `uv` 等依赖，再执行迁移和检查。

```bash
cd /opt/ax-audio-sdk                 # 按实际目录修改
chmod +x build/{audio-pipeline,run-alsa-apm,qwen3-worker,hojo-tts-resident,m5-tts-worker} scripts/*.sh
./scripts/migrate-config.sh
./scripts/check-target-deps.sh
```

检查脚本验证固定清单中的文件可读，并检查 `uv`。ALSA 库、`aplay` 和 MP3 编码器缺失时
会告警。动态库能否在目标板加载还需结合 `ldd` 和运行日志确认。若系统的精简 FFmpeg
没有 `libmp3lame`，可安装板端 `lame`。

```bash
apt-get update && apt-get install -y lame
```

## 6. 板端运行

### 实时运行

确认 `config/sdk-config.yaml` 中的 ALSA 设备、通道数与声卡一致，且采集和播放都为
`48000` Hz，然后启动。

```bash
cd /opt/ax-audio-sdk
./scripts/run-target.sh
```

`run-target.sh` 会设置 `LD_LIBRARY_PATH`，同时启动 `build/audio-pipeline` 和 Gradio
运行状态页面。状态页面默认监听 `0.0.0.0:7862`，读取同一份配置中的输出路径，显示
消抖后的 KWS 关键词（不显示 silence/unknown）、
全部 SenseVoice 识别历史、全部 Qwen3 响应历史，以及当前 TTS 最新合成 WAV 的播放器。
局域网访问地址为 `http://<板端IP>:7862`。也可指定配置：

```bash
CONFIG=/opt/ax-audio-sdk/config/board.yaml ./scripts/run-target.sh
```

状态页面可通过环境变量调整；调试时也可显式关闭：

```bash
RUNTIME_UI_PORT=7865 RUNTIME_UI_REFRESH_SECONDS=2 ./scripts/run-target.sh
RUNTIME_UI_ENABLED=0 ./scripts/run-target.sh
```

主管线退出时，`run-target.sh` 会同步停止它启动的状态页面，不会留下后台 Gradio
进程。Hojo 播放器显示最近完成的 `latest-*.wav`，队列状态显示待合成和待播放段数。
M5-TTS 每轮完成后会更新输出目录中的 `latest.wav`。页面显示
从 Qwen3 本轮开始到首个合成请求、首块 PCM 和文本完成的时间，以及请求是否在文本完成前提交。
`keep_wav: false` 时仍保留这一个文件供运行页面试听。

或直接运行主程序（适合调试路径和动态库问题）：

```bash
export LD_LIBRARY_PATH="$PWD/build:$PWD/driver/apm/lib:$PWD/driver/vad/lib:$PWD/driver/asr/sensevoice/lib:/soc/lib:/opt/lib"
./build/audio-pipeline --config config/sdk-config.yaml
```

停止时按 `Ctrl+C`。主管线走中止分支，等待已入队的 VAD 和结果任务收尾，随后停止 APM
子进程。尚未提交的话段可能丢失。文件输入自然读到 EOF 时，主管线才会冲刷尾部缓冲和
已累积的有效语音。

### 仅运行 APM 前端

用于检查 ALSA 和 WebRTC APM：

```bash
./build/run-alsa-apm config/sdk-config.yaml
```

启用 `runtime.playback_enabled` 时，该模式把处理后的音频播放到配置设备。独立 APM 支持
8/16/32/48 kHz，采集与播放采样率须一致。`--stdout` 输出与采集配置同采样率的单声道
二进制 PCM，可重定向到文件。

```bash
./build/run-alsa-apm --stdout config/sdk-config.yaml > /tmp/capture.pcm
```

输入源可在主 Gradio 页的“ALSA 输入/监听”标签中选择。文件输入要求 PCM S16_LE WAV，
WAV 声道数和采样率从文件头读取；采样率与 `audio.capture.sample_rate_hz` 不同时，使用
WebRTC sinc 重采样器自动转换后再送入 APM。文件不存在或格式不受支持时，
`run-alsa-apm` 会报错并退出。等价的手工配置如下：

```yaml
runtime:
  input: file
  input_wav: /path/to/test.wav
  file_input_mode: realtime  # realtime 按文件时长；batch 不等待音频时钟
```

文件读完后 APM 前端正常退出，主管线会冲刷剩余的 FastEnhance/VAD/识别数据。批量模式
仍按 WebRTC APM 所需的 10 ms 帧切分，但尽快送入处理链，不与 WAV 播放时长对齐。

## 7. 配置要点

默认使用 `config/sdk-config.yaml`。也可通过 `CONFIG` 为 `run-target.sh` 和 `start-ui.sh`
指定配置文件。修改后需重启管线才会生效。

| 配置组 | 关键字段 | 说明 |
| --- | --- | --- |
| `audio` | `capture.device`、`playback.device`、`capture.sample_rate_hz`、`playback.sample_rate_hz`、各自的 `channels` | 完整链路采集和播放都设为 `48000`。独立 APM 支持 8/16/32/48 kHz，且采集与播放采样率相同。 |
| `buffers` | `period_ms`、`alsa_buffer_ms`、`application_buffer_ms` | ALSA 周期、设备缓冲和应用队列。板端出现丢帧时优先增大应用缓冲。 |
| `apm` | `aec`、`ns`、`agc1`、`agc2`、`gain_adjustment` | WebRTC 前端处理。AEC 需要正确的播放参考和设备时延。 |
| `fastenhance` | `enabled`、`model_path`、`library`、`monitor_enabled` | 默认加载 `build/libfastenhance.so`。启用扬声器播放时，`monitor_enabled` 控制增强音频是否进入播放混音。 |
| `kws` | `enabled`、`model_path`、`frontend_path`、`labels_path`、`threshold`、`stable_frames`、`cooldown_ms` | 降噪前旁路使用 CPU ONNX 监听。默认模型位于 `driver/cpu/models/`，前端系数和标签位于独立模型目录。 |
| `vad` | `library`、`model_path`、`hop_ms`、`threshold`、`min_speech_ms` | TEN-VAD 在 CPU 上运行，控制语音判定和话段切分。 |
| `campplus` | `enabled`、`logging_enabled`、`model_path`、`min_cluster_size`、`merge_cosine`、`speaker_match_threshold` | 启用后按 1.5 s 窗口/0.75 s 步长提取 embedding，话段结束后统一使用 `merge_cosine` 进行凝聚式聚类，再与 `speaker_table_path` 中的长期说话人中心匹配。每个 WAV 同时生成 `<WAV文件名>.joins.txt`，记录 VAD 去除静音后各段语音的拼接点（16 kHz 样本索引和毫秒位置）。一个 embedding 窗口覆盖一个拼接点时，拼接点位于前半窗则清零其前部、位于后半窗则清零其后部；覆盖至少两个拼接点时，清零首个拼接点之前和最后一个拼接点之后的数据。聚类后的 speaker 变化边界吸附到最近的拼接点。`logging_enabled` 将聚类详情追加到 `/tmp/ax-audio-sdk/campplus.log`，不在终端打印。 |
| `asr` | `library`、`model_path`、`language`、`npu_core` | 主管线直接加载 SenseVoice 共享库。资源目录应指向 `models-for-asr-chain/asr`，适配器会追加 `sensevoice/`。`npu_core` 固定为 `1`，对应 BIG/NPU2。`language` 默认 `zh`，另支持 `auto`、`en`、`yue`、`ja` 和 `ko`。 |
| `llm` | `enabled`、`model_path`、`system_prompt`、`stream_tokens`、`npu_lock_file` | Qwen3 与 SenseVoice 使用 NPU2。`stream_tokens` 控制终端逐 token 日志，启用 TTS 时流式文本始终可用。`queue_capacity` 控制待处理输入切片的 Cell FIFO，`0` 表示无界。 |
| `m5_tts` | `enabled`、`runner`、`model_path`、`npu_lock_file`、`prompt_wav`、`prompt_text`、`max_frames`、`keep_wav`、`output_dir`、`playback_gain`、`text_normalization`、`normalizer_library`、`normalizer_model_dir` | 流式播报需要启用 Qwen3。默认开启 WeTextProcessing 口语化。NPU1 锁由 M5 与可选的 CAMPPlus 共用，须与 NPU2 锁不同。参考 WAV 最长 4.8 秒，转写须与参考音频匹配。 |
| `hojo_tts` | `enabled`、`model_path`、`npu_lock_file`、`english_voice`、`chinese_voice`、`keep_wav` | Hojo NPU1 按段输出 WAV。 |
| `output` | `temp_dir`、`text_file`、`mp3_dir`、`mp3_encoder` | WAV 是识别和编码的临时输入。成功编码或找不到可用编码器时删除临时 WAV，编码执行失败时保留 WAV。 |
| `runtime` | `input`、`input_wav`、`file_input_mode`、`apm_binary`、`playback_enabled` | `input` 可选 `alsa`/`file`，文件模式可选 `realtime`/`batch`。`playback_enabled` 控制 ALSA 扬声器输出。关闭后 M5 仍可合成并更新最新 WAV。 |

需要让 SenseVoice 自动判断输入语音的语言时，在 Gradio 的“默认语言”中填写 `auto`，或者直接修改配置：

```yaml
asr:
  language: auto
```

保存配置后需要重启音频主管线才能生效。

`llm.reset_context: true` 会把每条 ASR 文本作为独立请求；设为 `false` 时，worker 会
保留此前的 user/assistant 对话历史和 KV cache，直到进程退出或上下文窗口耗尽。

启用 `llm.translation_mode` 后，管线只检查 ASR 裸文本的前 10 个 UTF-8 字符：其中包含
中文字符时，在文本前附加 `llm.zh_to_en_prompt` 并为输出添加 `[en]`；否则按英文处理，
附加 `llm.en_to_zh_prompt` 并为输出添加 `[zh]`。附加提示词可在 Gradio 页面中修改。
两个方向还会自动附加对应语言的“只输出译文，禁止解释、分析、前缀、引号和思考过程”约束。
随附配置默认开启翻译模式。关闭后使用配置中的语音助手提示词。

ASR 进入 LLM 前先移除元数据，再按 Unicode 统计非空白字符。只有字符数严格大于
`llm.min_asr_characters`（默认 5），并且标点/符号占比严格小于
`llm.max_asr_punctuation_ratio`（默认 0.5），才提交给 LLM。全角标点、引号、破折号、
省略号、符号和 emoji 都计入标点/符号；原始 ASR 历史仍保留，丢弃原因记录在运行日志中。

默认启用 M5-TTS。切换到 Hojo 时，将 `m5_tts.enabled` 设为 `false`、
`hojo_tts.enabled` 设为 `true`，然后重启主管线。Hojo 按 Qwen 翻译结果的语言选用预置音色。
如果沿用旧配置，启动前运行 `./scripts/migrate-config.sh`。部署脚本也会执行迁移。
迁移会将启用的 CuteTTS 切换到 M5-TTS，并保留显式启用的 Hojo 配置。

## 8. 配置页面（可选）

基于 Gradio 实现的图形化配置页面，可逐单元配置模块参数，旁路或者启用模块用来对比效果或者调试音频链路。 主机或板端需要 Python 3.12 及项目依赖。使用 `uv` 安装依赖后启动：

```bash
cd ax-audio-sdk
uv sync --locked
./scripts/start-ui.sh
```

配置页面只使用标准库和两个第三方包：`gradio`、`pyyaml`（另含 `httpx` 走 SOCKS
代理时需要的 `socksio`），均已通过 `uv add` 写入 `pyproject.toml` 并锁定在
`uv.lock`。迁移环境时复制这两个文件后执行 `uv sync --locked` 即可复现最小可运行环境。

`scripts/deploy-ax8850.sh` 会把配置页面所需文件按主机端相同的相对目录部署到板端
（`scripts/start-ui.sh`、`pyproject.toml`、`uv.lock`、`.python-version`、
`framework/configui/apm-config-ui.py`、`framework/configui/sdk-config-ui.py`、
`framework/configui/runtime-ui.py`）。
板端按「准备板端并部署」安装 `uv` 和系统 `python3`，首次执行一次
`uv sync --locked`（aarch64 会自动下载对应 wheel），
之后在板端工程根目录运行 `./scripts/start-ui.sh` 即可打开配置页面。

通过脚本启动时的默认页面：

- 主配置页：`http://127.0.0.1:7870`
- APM 配置页：`http://127.0.0.1:7871`
- 运行状态页：`http://127.0.0.1:7862`（由 `run-target.sh` 自动启动）

主配置页和 APM 页端口可通过环境变量修改，例如：

```bash
MAIN_PORT=7880 APM_PORT=7881 ./scripts/start-ui.sh
```

也可以分别启动并指定端口：

```bash
uv run python framework/configui/sdk-config-ui.py \
  --config config/sdk-config.yaml --host 0.0.0.0 --port 7870 --apm-port 7871
uv run python framework/configui/apm-config-ui.py \
  --config config/sdk-config.yaml --host 0.0.0.0 --port 7871
```

页面只编辑同一个 YAML 文件的相应字段，并保留其他配置。保存后必须重启板端管线。
主页面的 WebRTC APM 跳转链接会沿用当前浏览器地址中的协议和主机名，
并把端口替换为 `--apm-port`；本机和局域网 IP 访问无需分别配置。
主配置页内的“Qwen3 LLM”标签页包含模型加载、内存保护、生成采样、上下文和 Cell FIFO
全部选项。“Hojo TTS”页提供总开关、音色和 WAV 保留选项。“M5-TTS”页提供总开关、参考音频、生成帧数、播放增益和 WAV
保留选项。系统提示词支持多行输入，保存时会使用 C++ 配置解析器可读取的转义标量。

只更新板端配置而不重新部署全部文件时：

```bash
scp config/sdk-config.yaml root@192.168.1.20:/opt/ax-audio-sdk/config/sdk-config.yaml
```

## 9. 输出、日志与排障

- 转录文本追加写入 `output.text_file`。普通话段格式为
  `[YYYYMMDD-HH-MM-SS-mmm --> YYYYMMDD-HH-MM-SS-mmm] 识别结果`。CAMPPlus 产生说话人分段时，
  每段以 `说话人ID@时间 识别结果` 写入。MP3 仍按整个 VAD 话段归档。
- 话段 WAV 临时写入 `output.temp_dir`；MP3 写入 `output.mp3_dir`，文件名包含起止时间。
- 启用 LLM 后，提示和完整响应追加到 `llm.output_file`；启用
  `llm.stream_tokens` 时，每个 token 还会通过 `[llm:stream]` 回调即时写到运行日志。
- Hojo 每段 WAV 生成后立即入播放队列，并记录合成时间、音频时长和 `RTF`。
- 启用 M5-TTS 后，PCM 分块以 24 kHz 单声道输出，主管线转换为 48 kHz 后立即播放。
  成功完成后原子更新 `m5_tts.output_dir/latest.wav`，开启 `keep_wav` 时另保留历史文件。
- 检测到 TTS 起音的回复各输出一条 `[latency]` 日志，`segment` 对应 VAD 话段，`reply` 对应
  Qwen 回复。依次记录 VAD 提交到 ASR 开始、ASR 执行、ASR 结束到 Qwen 提交、Qwen 首 token
  和到 TTS 提交的耗时，以及 TTS 首 PCM、混音、ALSA 写入和预计播放时间。全程耗时为
  `vad_to_alsa_play_ms`。起音以增益后的 TTS 样本达到 −45 dBFS 峰值为准，并用 ALSA 的
  `snd_pcm_delay` 估算该样本到达播放位置的时刻。`qwen_to_tts_ms` 是 Qwen 首 token 和
  首 token 到 TTS 两段耗时的合计。
- 主管线按播放采样率定时送出 PCM，主程序驱动的 ALSA 监控播放软件队列各限制在 40 ms 左右。
  `monitor_to_alsa_write_ms` 可用于排查这段路径上的积压。
- 退出时输出 FastEnhance/TEN-VAD 的调用次数、平均/最大耗时和相对实时输入时长的 CPU 计算占用；正常
  运行期间不打印 TEN-VAD 的逐 hop 概率，仅在处理失败时输出错误。
- KWS 命中在终端以 `[kws] <关键词> confidence=<概率>` 输出，同时追加到
  `kws.output_file` 供运行状态 Gradio 页面读取。只有通过概率阈值、连续稳定帧和
  冷却时间滤波的类别 2 及以上结果会输出。
- `cannot load ...`：检查配置中的动态库路径和 `LD_LIBRARY_PATH`。
- `AX Engine BIG_LITTLE init failed`：确认板端固件支持 BIG_LITTLE，且切换 VNPU 模式后
  已按提示重启。
- `Backend start failed` 或 ALSA 超时：先用 `aplay -l`/`arecord -l` 确认设备名，再检查
  采样率、通道数和 `libasound.so`。
- 增强监听无声：确认 `fastenhance.monitor_enabled: true`，观察日志中的
  `monitor stdin received`、`playback zero-filled` 和 FastEnhance 首次 hop 错误。
- 没有 MP3 时，检查是否已安装 `lame` 或带 `libmp3lame` 的 FFmpeg。找不到可用编码器时，
  主管线保留转录、跳过 MP3 并删除临时 WAV。编码器运行失败时，临时 WAV 会保留。

清理历史输出（不会删除配置和模型）：

```bash
# 先预览配置指向的 KWS/ASR/LLM/TTS/MP3/说话人输出
DRY_RUN=1 ./scripts/clean-history.sh

# 确认后执行
./scripts/clean-history.sh
```

为避免与写入竞争，检测到 `audio-pipeline` 运行时清理脚本会拒绝执行。通常应先停止
链路；只有明确接受运行中删除输出的风险时才使用 `FORCE=1`。

## 10. 已知限制与后续方向

- `kws.enabled` 默认开启。示例权重仅用于验证链路集成，安静环境中也可能误触发。此前一次
  部署评估记录约 15 次/分，实际频率随模型、输入和阈值变化。仅需 ASR/LLM/TTS 时可设 `kws.enabled: false`；
  需要评估时建议 `kws.threshold: 0.95`、`kws.stable_frames: 5`，这些设置不能替代充分训练。
- `output.max_mp3_storage_mb` 已纳入配置解析，但当前结果 worker 不会自动按容量淘汰旧 MP3；
  可通过 `scripts/clean-history.sh` 手动清理输出目录。
- M5-TTS 按可播分段提交，每段内持续生成 PCM。已播报的文本无法随最终回复的修订回滚。
  如果最终回复修订了已提交分段，主管线记录原因并停止补播该轮的剩余文本。
- `driver/asr/sensevoice` 中的 `libax_asr_api.so` 与 AX8850 运行时 ABI 绑定，只能在匹配的
  AArch64 板端环境使用。
