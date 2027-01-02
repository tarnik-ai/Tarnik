<div align="center">

[English](../../README.md) · **简体中文**

# Tarnik AI Inference Engine

本仓库提供本地推理引擎、命令行、HTTP API 和内置聊天页。[Tarnik AI Studio](https://github.com/tarnik-ai/tarnik-studio) 是独立的桌面管理与交互应用。Tarnik AI Benchmark（代号 Trident）是评测平台和网站。

Tarnik 保留了 qwen4_fast 的命令和缓存路径。主线 Linux SM86 源码构建默认使用 Rust 服务端、Rust Host 和原生 CUDA 内核。已发布的 v0.6.1 保留原来的启动方式。下方性能数据来自原项目的历史测试。

[![Release](https://img.shields.io/github/v/release/tarnik-ai/Tarnik?include_prereleases&label=release&color=0ea5e9)](https://github.com/tarnik-ai/Tarnik/releases)
[![License](https://img.shields.io/badge/license-Apache%202.0-22c55e)](../../LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS-64748b)](#快速开始)
[历史基准](../BENCHMARKS.md)
[![Hugging Face Weights](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b)](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)

[快速开始](#快速开始) · [模型下载](#模型与量化下载) · [n-gram](#n-gram-下载与选择) · [显卡支持](#gpu-架构与显卡系列) · [实测速度](#实测速度) · [精度与 KLD](#精度与-kld) · [编程工具与第三方 UI](#编程工具与第三方-ui) · [硬件指南](#硬件指南) · [文档](#文档)

</div>

---

## 快速开始

- **[0.7.3 源码版](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.3)** 聊天界面标明局部解码速度及计时覆盖率。比较速度前请核对[计时范围](../api-usage-timings.md#decode-coverage)。[实例遥测](../api-telemetry.md#last-completed-request) 可区分思考预算耗尽和循环保护，Rust 服务端会逐行记录启动配置。
- **[0.7.2 源码版](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.2)** 修复 CUDA IQ 加载视觉投影时显存不足的问题。使用 GPU 视觉时，引擎先加载视觉模块，再分配专家权重。使用 CPU 视觉时，给 Rust 启动器传入 `--mmproj 路径 --vision-cpu`，编码器权重只占用系统内存。参见[启动预览](../../rust/README.md#build-and-preview)。
- **[0.7.1 正式版](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.7.1)** 统一使用 `tarnik`，保留 `qwen4` 别名。Linux SM86 升级时请运行 `bash tools/tarnik-linux-sm86.sh build`，再按下文安装命令。每个用户只管理一个后台服务，切换端口或服务端前请执行 `tarnik stop`。
- **正式版 [0.6.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.1)** 新增 `--cors`、Responses 和 Messages 图像输入、[生成中实时遥测](../api-telemetry.md#live-generation)及 [CUDA IQ 可选缓存模式](../native-stdin.md)。请用同一提交构建服务端和推理进程。参见[实测结果和限制](../../upstream-assets-research-report.md#工作区实施与验收)。
- **上一版 [0.6.0](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.6.0)** 新增 Rust 命令行、TOML 配置和 [Agent-Venus 直读说明](../gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq)。详见[双语更新记录](../../CHANGELOG.md)。
- **历史版 [0.5.1](https://github.com/tarnik-ai/Tarnik/releases/tag/v0.5.1)** 保留源码和 Windows 安装包。升级前请保留旧版目录和配置，回退时用原来的推理进程和服务端重新启动。
- **[0.5.0-rc.2 灰度候选](../releases/0.5.0/RELEASE-READINESS.md)** 对应 `f75adc0`，沿用 Python 服务端与原生引擎。等[发布页](https://github.com/tarnik-ai/Tarnik/releases)提供同一标签的归档与校验文件后，再按灰度说明安装或回退。该候选不含 Rust 预览。

0.7.3 提供源码、[Linux SM86 构建启动脚本](https://github.com/tarnik-ai/Tarnik/blob/v0.7.3/tools/tarnik-linux-sm86.sh)和校验文件。请按[安装说明](../../install.md)从同一标签构建，复用已有模型。

**从 0.6.0 升级前**，若要监听非回环地址或允许网页跨域访问，请先设置 `QWEN4_API_KEY`。

### Linux 模型目录

`run-*.sh` 示例依赖 `tools/launch_paths.sh`，请保留源码目录结构。`QWEN4_MODELS_DIR` 指向含 `tokenizer-compat/` 的模型目录，默认为 `./models`。如需共享资源，将 `QWEN4_GGUF_DIR` 指向含 `ngram/`、`DFlash2/` 及对应模型子目录（如 `GSQ-RCO-GGUF/`）的目录。视觉示例使用 `Visual/mmproj-F16-Unsloth.gguf`。

也可以在模型目录的 `Qwen4-35B-A3B.root` 文件中写一行共享目录绝对路径。显式设置的 `QWEN4_GGUF_DIR` 优先。未使用共享布局时，脚本仍支持旧的 `iq3_xxs/` 和 GGUF 路径。以上设置适用于 Shell 示例，Venus 请按[模型说明](../gguf-trunk.md#agent-venus-gsq-rco-iq3_xxs)指定权重及配套文件。

### 其他版本的预编译安装方式

以下命令依赖对应平台的预编译引擎，不适用于 0.6.0、0.6.1、0.7.1、0.7.2 和 0.7.3 源码版。仅当目标发布页提供对应平台的安装包和校验文件时才可使用。

**Linux 与 macOS（Apple Silicon Metal 3.1）：**
```bash
curl -fsSL https://raw.githubusercontent.com/tarnik-ai/Tarnik/main/install.sh | bash
```

**Windows（PowerShell）：**
```powershell
irm https://raw.githubusercontent.com/tarnik-ai/Tarnik/main/deploy.ps1 | iex
```

安装器会校验下载包的 SHA-256，复用已有模型。启动后访问 `http://127.0.0.1:8080/version` 核对引擎版本。[API 调用示例](../../README.md#getting-started)。

### 日常命令（`tarnik`）

主线统一使用 `tarnik`，永久保留 `qwen4` 别名。新构建使用 `tarnik_iq`，继续识别 `qwen4_fast_iq`、历史安装包和 `QWEN4_*`。已发布的 0.6.1 沿用原有入口。

Linux SM86 构建后执行 `bash tools/tarnik-linux-sm86.sh install`，将 `~/.local/bin` 加入 `PATH`。程序和资源一起安装到 `~/.local/lib/tarnik/versions/`，可脱离源码目录运行。升级前运行 `tarnik stop`。[安装与回滚说明](../../install.md#安装和移除用户命令)。其他平台可在项目环境执行 `python3 tools/scaffold.py --install-shim` 并保留源码目录。Windows 将数据目录下的 `bin` 加入 `PATH`。

新用户默认使用 `~/.tarnik/`。只要 `~/.qwen4_fast/` 存在就优先沿用，即使两个目录同时存在也不会自动迁移或复制权重。`--models-dir` 优先于 `QWEN4_MODELS_DIR` 和已保存的路径。`tarnik doctor` 分别列出权重缓存、主模型实际目录和文件名。缺少 `.complete.json` 表示无法按下载清单核对文件大小，和推理时的 KV 缓存无关。

引擎和权重就绪后，在目标项目目录运行以下命令。先预览 Codex 配置，确认后用 `--write` 写入。

```bash
tarnik api --host 127.0.0.2 --port 18222
tarnik status
tarnik connect codex
tarnik connect codex --write
tarnik stop
```

安装 [Rust CLI 和服务端](../../rust/README.md#cli-and-profiles)后，可用 `tarnik preview` 预览启动参数，`tarnik profiles` 列出配置，`tarnik import SCRIPT` 导入启动命令，`tarnik hardware` 查询硬件。

| 命令 | 说明 |
|---|---|
| `tarnik` / `tarnik opencode` | 选择客户端，或复用后台服务并在项目中启动 OpenCode |
| `tarnik chat` / `tarnik --phone` | 打开本地浏览器聊天界面，或开启 Tailscale/局域网手机端（Bearer 令牌 + 二维码） |
| `tarnik connect <tool>` / `tarnik doctor` | 一键接入 Claude Code、Codex、Pi、Hermes、Cline（`--write` / `--check`）；环境自检 |
| `tarnik update` / `tarnik stop` | 仅更新有对应平台安装包的预编译引擎，服务脚本需另行匹配版本。停止后台守护进程并释放显存 |

### Rust 服务端与回退

在 Linux SM86 机器上执行 `bash tools/tarnik-linux-sm86.sh build`。主线脚本完成构建和检查后，`tarnik` 的 IQ 启动命令和 `run-*.sh` 会选择配套的 Rust 服务端和推理进程。构建不会覆盖已有的根目录原生引擎。需要另行构建回退引擎时执行 `bash tools/build_iq.sh`。 用 `rust/target/release/qwen4_fast_iq --version` 检查配套引擎。旧版标记只有版本号，升级后请重新构建。单独替换服务端、CLI 或推理进程后，也需要重新构建配套程序。

仅构建服务端和命令行工具可用以下命令，无需模型或 GPU。

```bash
cargo build --manifest-path rust/Cargo.toml --locked --release -p tarnik-server -p tarnik-cli
rust/target/release/tarnik-server --version
rust/target/release/tarnik --help
```

`tarnik preview --config 文件.toml --validate-models` 可检查启动参数和模型头。将 `preview` 换成 `serve` 即可前台启动。配置文件中的相对路径以该文件所在目录为基准。

已有匹配的原生引擎、权重和分词器时，先停止自己启动的实例。若 `tarnik` 绑定当前目录，使用 `tarnik serve --rust` 在前台启动，`--rust` 紧跟 `serve`。按 Ctrl+C 退出。已准备好原生引擎和 Python 环境时，使用 `tarnik serve --python` 切回 Python。示例脚本可显式设置 `QWEN4_PYTHON=./.venv/bin/python`。手动安装可按 [Rust 服务端说明](../../rust/README.md#build-and-preview)直接运行可执行文件。

暂无 GPU 时可做 [Linux CPU 验证](../../rust/README.md#reproduce-on-linux-without-a-gpu)。[EXLR8 文本示例](../../rust/exlr8/README.md)覆盖 Qwen4 和 Mistral 5 Nano 的实验路径。验证使用合成张量，真实权重的生成质量与 GPU 性能仍待测试。

### 浏览器访问和跨域设置

以下设置从 0.6.1 起生效。Python 和 Rust 服务端在未设置 API Key 时只能监听回环地址。本机客户端和服务自带的同源聊天页可以免密使用。其他网页即使同在 `localhost`，只要端口不同也不能跨域调用。无密钥时显式启用 CORS 会导致启动失败。

通过环境变量 `QWEN4_API_KEY` 设置密钥后，`--host 0.0.0.0` 默认允许任意 HTTP(S) 网页来源，其他监听地址默认允许本机回环网页来源。**所有跨域 API 请求都要提供有效密钥**，包括从浏览器访问 `127.0.0.1` 的请求。允许的 `OPTIONS` 预检无需密钥。

- `--cors https://ai.tarnik.au` 仅允许该网站跨域访问。多个来源用英文逗号分隔，需包含协议和非默认端口，不含路径。
- `--cors none` 关闭跨域。`--cors '*'` 允许任意 HTTP(S) 网页来源。只向信任的网站提供密钥。
- 显式配置替换默认来源。优先级从高到低为命令行 `--cors`、Rust TOML 的 `cors = "https://ai.tarnik.au"`、环境变量 `QWEN4_CORS_ORIGINS`、监听地址对应的默认值。密钥不要写入 TOML。详见[安全说明](../SAFETY.md#browser-access-and-cors)。

---

<p align="center">
  <img src="../../assets/qwen4_fast_a2a_strata.gif" alt="5 张消费级显卡同量化同机实测对比 Strata v0.2.29" width="100%" />
</p>

<p align="center">
  <img src="../../assets/a2a_rtx3090_humaneval164_1x.gif" alt="RTX 3090 同量化 1.0x 原速实测：164 题 HumanEval 55.00s vs 102.05s（1.86x 加速，151/164 精度完全持平）" width="100%" />
</p>

<p align="center">
  <img src="../../assets/qwen4_fast_gpu_bars.gif" alt="Qwen4-35B-A3B 消费级显卡解码速度对比 llama.cpp" width="100%" />
</p>

---

## 实测速度

### 5 卡同量化同机实测对比官方 `Strata v0.2.29`

在完全相同的物理机器、显卡、GGUF 权重（8/12 GB 使用 `GSQ-RCO-IQ3_XXS`，24/32 GB 使用 `UD-IQ4_XS`）、上下文长度（`32K`/`64K`）与 INT8 KV 下对比。所有 5 张显卡均通过 **`128/128 (0-DIFF PASS)`** 投机一致验证，`standard-v1` 一致性测试总分 **`53/60` vs `53/60`** 持平（工具调用 `20/20` 全过）。

| 显卡 *(功耗, CPU)* | 量化与上下文 | `std-v1` 短题解码 (`q4f` vs `Strata`) | 短题 TTFT | `std-v1` 16K 解码 | 16 题冷启动 贪心 / 采样 (`tok/s`) | 原始日志 |
|---|---|---|---:|---|---|---|
| **RTX 3070 8 GB** *(300 W)* | `IQ3_XXS`, `32K` | **154.4** vs 128.2 (**+20.5%**) | **0.162s** vs 0.410s | **142.3** vs 132.0 (+7.8%) | **176.4** (+9.9%) · **167.8** (+12.2%) | [`a2a_8gb_rtx3070`](../../benchmarks/a2a_8gb_rtx3070_iq3xxs/) |
| **RTX 4070 12 GB** *(200 W)* | `IQ3_XXS`, `64K` | **231.7** vs 217.9 (+6.3%) | **0.070s** vs 0.209s | **205.0** vs 192.4 (+6.5%) | **271.1** (+9.0%) · **260.1** (+10.3%) | [`a2a_12gb_rtx4070`](../../benchmarks/a2a_12gb_rtx4070_iq3xxs/) |
| **RTX 3090 24 GB** *(335 W)* | `UD-IQ4_XS`, `64K` | **380.6** vs 299.7 (**+27.0%**) | **0.029s** vs 0.172s | **313.9** vs 234.0 (**+34.2%**) | **428.0** (+36.5%) · **416.9** (+40.6%) | [`a2a_rtx3090`](../../benchmarks/a2a_rtx3090_ud_iq4xs/) |
| **RTX 4090 24 GB** *(300 W)* | `UD-IQ4_XS`, `64K` | **446.8** vs 399.2 (**+11.9%**) | **0.019s** vs 0.100s | **368.9** vs 342.3 (+7.8%) | **524.7** (+15.6%) · **497.1** (+18.5%) | [`a2a_rtx4090`](../../benchmarks/a2a_rtx4090_ud_iq4xs/) |
| **RTX 5090 32 GB** *(450 W)* | `UD-IQ4_XS`, `64K` | 495.7 vs **496.1** (-0.1%) | **0.016s** vs 0.183s | **443.2** vs 424.6 (+4.4%) | **589.7** (+3.4%) · **565.4** (+7.6%) | [`a2a_rtx5090`](../../benchmarks/a2a_rtx5090_ud_iq4xs/) |

- **RTX 3090 1.0× 原速长任务工程赛（同 SHA-256 `UD-IQ4_XS`，24s–102s）：** 21.7K 网关重构 + 修 4 个 Bug **`24.47s` vs `33.42s`（`1.37×`，`21/21 + 5/5` 测试全过）**；12K 多文件 DAG 工作流引擎 **`28.17s` vs `37.96s`（`1.35×`）**；完整 164 题 HumanEval **`55.00s` vs `102.05s`（`1.86×`，节省 `47.05s`，`151/164` 精度完全持平）**。三项总计 **`107.64s` vs `173.43s`（`1.61×`）**。原始日志：[`benchmarks/a2a_rtx3090_longtasks/`](../../benchmarks/a2a_rtx3090_longtasks/)。
- **Blackwell Wave 23.4 预填充升级 & 同卡 400 W RTX 5090 对比 `Basalt v0.7.2`：** 全新 `cuBLASLt` MXFP8/NVFP4 + 零精度损失 `W4A8` MoE 预填充提速 **`1.7×–2.4×`** 且相对 BF16 KLD 更低（`0.1339` vs `0.1390`），在 400 W 限功 RTX 5090 上峰值达 **`31.3K`（默认 `W4A8`）/ `37.7K`（可选 `--pf-moe-w4a4`）/ `13.4K`（1M 上下文）**。同卡对比 `Basalt v0.7.2`：`qwen4_fast` 领先 `standard-v1` 短题解码（**`655.6` vs `513.9`，`+27.6%`**）、短题 TTFT（**`0.022s` vs `0.159s`，`7.2×`**）、4K 预填充（`W4A4` **`30,674` vs `28,219`，`+8.7%`**）、采样代码编辑（**`1,163.5` vs `968.5`，`+20.1%`**）及一致性（**`10/12` vs `9/12`**）；Basalt 在 16 题总解码（`713.1 / 669.5` vs `655.2 / 634.9`）、16K–63K 预填充及空闲显存（`20.9` vs `26.5 GiB`）领先。详见 [`benchmarks/a2a_rtx5090_400w_w23_vs_basalt/SUMMARY.md`](../../benchmarks/a2a_rtx5090_400w_w23_vs_basalt/SUMMARY.md)。

### 全设备矩阵对比上游 `llama.cpp`

全部数据均在真实物理硬件上直接测得（单路确定性贪心 `temp=0`，**100% `0`-diff** 投机一致，统一使用 `chenwainuo/Qwen4-35B-A3B-qwen4_fast` 权重）。对比基线为同机编译运行的上游 `llama.cpp`（`aa16847` CUDA / `9ccc71b` Metal，`-fa 1`，≥16 GB 为 `-ngl 99`，12 GB 为最大可装入 `-ngl 30`）。

| 硬件 | 显存 / 内存 | 量化 | 原始 `T=1` | 平均输出 | 峰值 | 预填充 | 对比 `llama.cpp` | HE-164 `pass@1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (`--fp4`) | 32 GB | `NVFP4` | 388 | **1,480** | 1,714 | **28,051\*** *(35.1K W4A4)* | **6.5×** | **92.7%** *(W23)* |
| **RTX 5090** (`--fp6`) | 32 GB | `NVFP4+MXFP6` | 346 | **1,371** | 1,633 | **24,961\*** *(28.5K 峰)* | **6.0×** | 90.9% |
| **RTX PRO 4500** (`--fp4` / `--fp6`) | 32 GB | `NVFP4` / `MXFP6` | 247 / 217 | **906** / **838** | 1,051 / 1,000 | 9,022 / 8,239 | **5.8×** / **5.4×** | 90.2% / 90.9% |
| **RTX 4090** | 24 GB | `IQ3_XXS` | 178 | **780** | 1,230 | 12,069 | **5.2×** | 90.2% |
| **RTX 5080** | 16 GB | `IQ3_XXS` | 156 | **653** | 826 | 7,403 | **4.0×** | 90.9% |
| **RTX 5070 Ti** | 16 GB | `IQ3_XXS` | 152 | **617** | 770 | 6,725 | **4.1×** | 92.1% |
| **RTX 4080** | 16 GB | `IQ3_XXS` | 151 | **615** | 780 | 6,974 | **5.5×\*** | 89.6% |
| **RTX 3090** | 24 GB | `IQ3_XXS` | 162 | **564** | 1,042 | 5,444 | **4.3×** | 90.9% |
| **RTX 3090** *(4-bit 默认)* | 24 GB | `UD-IQ4_XS` | 153 | **560** | 667 | 2,872 | **4.3×** | **95.1%** |
| **RTX 5060 Ti** | 16 GB | `IQ3_XXS` | 106 | **402** | 490 | 3,543 | **4.2×** | 89.0% |
| **RTX 3080 Ti** | 12 GB | `IQ3_XXS` | 114 | **307** | 364 | 1,421 | **30.7×** | 91.5% |
| **RTX 5070** | 12 GB | `IQ3_XXS` | 65 | **221** | 274 | 1,219 | **7.0×** | 92.7% |
| **RTX 4070** *(Wave 12.5 A2A)* | 12 GB | `IQ3_XXS` | 116 | **465** *(271 16P)* | 386 | 4,207 | **1.55×** *(vs Strata HE)* | 91.5% |
| **RTX 3070** *(Wave 12.5 A2A)* | 8 GB | `IQ3_XXS` | 71 | **176** *(16P 贪心)* | 243 | 2,896 | **+9.9%–20.5%** *(vs Strata)* | — |
| **RTX 3060** | 12 GB | `IQ3_XXS` | 55 | **178** | 203 | 811 | **155×\*** | 91.5% |
| **Apple M2 Pro** *(Metal 3.1 W12/13)* | 16 GB 统一内存 | `IQ3_XXS` | **19.4** *(W13)* | **56.6** *(W12)* | **69.8** | **214.4** *(pp8192)* | **4.3×** *(6.8× Metal)* | 91.5% |

- **Apple Silicon Metal Wave 13 进展：** 裁剪草稿词表（`98K + 特殊 token 尾段`）将 `DFlash2` 草稿耗时压至 **`5.65 ms`**（GPU `5.42 ms`），`SamLookup` 后缀自动机 `T=64` 爆发验证将代码编辑接受率提升至 **`14.07×`**（`+47%`），`2×2` 预填充 `sgMMA` 达 **`214.4 tok/s`**（`pp8192`），原始 `NoSpec` 达 **`19.4 tok/s`** 且安全锁定 **`9.76 GiB`** 常驻内存上限（`10/10 0-Diff`），而原生 `llama.cpp` `-ngl 99` 在 16 GB Mac 上直接 OOM 崩溃。
- **完整 17 设备榜单**（含 `L40S`、`RTX A6000`、`RTX 4070 Ti SUPER`、`RTX 4070 Ti`、`RTX 2000 Ada`）、宿主机说明（`*`）及 `2K → 1M` 长上下文大海捞针数据见 **[`docs/BENCHMARKS.md`](../BENCHMARKS.md)** 。

---

## 精度与 KLD

### 相对官方未压缩 BF16（`Qwen/Qwen4-35B-A3B`）的双轨精确 KL 散度

全量 `248,320` 词表 FP32 `KL(P_bf16 || P_quant)` 实测（**WikiText-2 raw** `4,088` 位置 & **Assistant Chat** `1,873` 仅助手输出位置）。原始 JSON：[`benchmarks/quality/kld_vs_bf16.json`](../../benchmarks/quality/kld_vs_bf16.json)。

| 量化方案 | WikiText-2 KLD | Chat KLD | Top-1 一致率 *(WT2 / Chat)* | Top-5 一致率 *(WT2 / Chat)* | 支持引擎 |
|---|---:|---:|---:|---:|---|
| **`Unsloth UD-Q4_K_M`** | **0.0612** | **0.0214** | 88.75% / **97.54%** | 99.58% / **99.95%** | `qwen4_fast_iq`（24–48 GB） |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0957** | **0.0319** | 86.30% / **96.32%** | 99.17% / **99.89%** | `qwen4_fast`（32 GB Blackwell，精确 BF16 `lm_head`） |
| **`GSQ-RCO-IQ3_XXS`** | **0.1835** | **0.0543** | 82.78% / **94.77%** | 98.02% / **99.84%** | `qwen4_fast_iq` / `qwen4_fast_metal`（8–48 GB & Mac） |

### 高难度推理、编程与工具调用实测（`1× RTX 5090`, `--fp6`）

通过本地服务 `tools/serve.py` 端到端实测。原始记录：[`benchmarks/quality/rtx5090_fp6_gpqa198_32k.json`](../../benchmarks/quality/rtx5090_fp6_gpqa198_32k.json) 与 [`benchmarks/quality/rtx5090_fp6_quality.json`](../../benchmarks/quality/rtx5090_fp6_quality.json)。

| 基准 | RTX 5090 `--fp6` | 吞吐速度 | 协议与对照说明 |
|---|---:|---:|---|
| **GPQA Diamond**（198 道研究生科学题） | **84.3%** *(167/198)* | 411 tok/s *(中位 533 · 峰值 908)* | Qwen4 官方采样（`temp=1.0, top_p=0.95, top_k=20`，`32K` 上限，`avg@1`，142 万 token）；未截断题 **91.6%**（163/178）；官方 BF16 `86.9%` 为 `64K avg@4` |
| **LiveCodeBench v6**（175 道 2025 新题） | **48.0%** *(84/175)* | 598 tok/s | `8K` 贪心上限 · Easy **43/43 (100%)** · Medium **31/52 (59.6%)** · Hard `10/80` |
| **BFCL v3 工具调用**（1,240 条提示） | **85.4%** *(1,059/1,240)* | 569 tok/s | Simple **91.8%** · Multiple **90.5%** · Parallel **85.5%** · Parallel-Multiple **81.5%** |

---

## 编程工具与第三方 UI

IQ3 等低比特模型在部分任务中可能反复思考并耗尽输出额度。建议给 `tools/serve.py` 加上 `--thinking-budget 16384`，为正式回答留出空间。根目录 `run-*.sh` 已设置此值。服务端原始默认值为 `0`，表示不单独限制思考，仍受总输出和上下文限制。详见[本分支的配置建议](../../readme-fork.md)。

**OpenCode** 为首选开箱即用体验（`tarnik opencode` 自动初始化项目并合并 `opencode.json`）。本地守护进程原生兼容 **OpenAI `/v1/chat/completions`**、**Anthropic `/v1/messages`** 与 **OpenAI `/v1/responses`**，通过 `tarnik connect <tool> [--write] [--check]` 无损接入：

- **编程代理：** OpenCode（默认）· Claude Code（`/v1/messages`）· Codex CLI（`/v1/responses`）· Pi · Hermes · Cline
- **第三方桌面/网页 UI：** 直接填写 `http://127.0.0.1:8080/v1`、密钥 `local`、模型 `qwen4-35b-a3b` 即可连接 **Strata Desktop**、**Unsloth Studio**、**Cherry Studio**、**Open WebUI**、**Chatbox** 等任意 OpenAI/Anthropic 客户端（先停止客户端自带本地模型以释放显存）。详见 **[`docs/THIRD_PARTY_UIS.md`](../THIRD_PARTY_UIS.md)**。

---

## 模型与量化下载

点击模型名查看 Hugging Face 模型卡，点击量化名下载主模型 GGUF。分片模型使用第一片作为入口，另需下表中的 n-gram 文件。

| 模型与发布者 | 量化下载 | bpw | 验证情况 |
|---|---|---:|---|
| [Qwen4-35B-A3B · ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | 3.25 | [RTX 3080 Ti GPU 生成对照](../../benchmarks/gguf-live-sm86/README.md)。 |
| [Qwen4-35B-A3B · ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 3.50 | 支持该专家格式，此文件待实测。 |
| [Qwen4-35B-A3B · Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | [Unsloth Dynamic 3.5 UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | ≈4.57 | 支持。[启动示例](../../run-UD-IQ4_XS-128k-pf8192-ngram-bf16-direct-live-gguf.sh) |
| [Swift Qwen4-35B-A3B · ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_XXS](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | 3.25 | [RTX 3080 Ti 文本和图像重放](../../benchmarks/iq-vision-prefix-sm86/README.md) |
| [Swift Qwen4-35B-A3B · ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_S](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf) | 3.50 | 该文件待实测。 |
| [Agent-Venus-35BA3B · Bartowski](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF) | [llama.cpp iMatrix IQ4_XS](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF/resolve/main/Agent-Venus-35BA3B-IQ4_XS.gguf) | 4.47 | [GPU 文本生成](../gguf-trunk.md#agent-venus-iq4_xs-on-cuda-iq) |
| [Agent-Venus-35BA3B · lavendercomputing](https://huggingface.co/lavendercomputing/Agent-Venus-35BA3B-GSQ-RCO-GGUF) | [GSQ-RCO IQ3_XXS](https://huggingface.co/lavendercomputing/Agent-Venus-35BA3B-GSQ-RCO-GGUF/resolve/e486aa4288c67f6004123e41109c1c0d4a444c5f/Agent-Venus-35BA3B-GSQ-RCO-IQ3_XXS.gguf) | 3.25 | [指定版本](../gguf-trunk.md#agent-venus-gsq-rco-iq3_xxs)通过 RTX 3080 Ti 文本及红蓝图识别冒烟测试。 |

**bpw** 表示每个权重平均占用的位数。GSQ-RCO 使用发布者口径。Bartowski 标注主体为 4.47、整文件为 4.57。Unsloth 约 4.57，按本地主模型 GGUF 第一片的张量字节数和权重数估算。各家计入的张量不同，不能据此直接推算总显存。

### n-gram 下载与选择

CUDA IQ 将 n-gram 表（PLE）与主模型分开加载。用 `--ple 路径` 指定一份匹配的表。`--ple-io ram` 将表载入内存，`--ple-io direct` 从磁盘按需读取，适合内存有限且有高速 NVMe 的机器。

| n-gram 下载 | bpw | 文件大小 | 适用情况 |
|---|---:|---:|---|
| [IQ4_NL](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/resolve/main/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf) | 4.50 | 11.52 GB | 体积最小。0.7.2 的 Venus 图文测试使用此表。 |
| [Q8_0](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | 8.50 | 21.76 GB | Bartowski Venus IQ4_XS 的 GPU 文本测试使用此表。 |
| [BF16](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf) | 16 | 40.96 GB | Swift 和 Unsloth 启动示例使用此表，建议配合 `direct`。 |

文件大小按十进制 GB 计算。Swift 第二片为 BF16 表，Unsloth UD-IQ4_XS 第二片为 IQ4_NL 表。若已有匹配的表，可直接指定路径。Venus 需要外部表，Bartowski 内嵌的 Q4_0 表不兼容。

### 文件兼容性

Bartowski 的 Venus IQ3_XXS 有 11 层 Gate/Up 类型不兼容，不能等同于已测的 lavendercomputing 文件。CUDA IQ 可读取兼容的 GGUF v3 或 Q4IQ，专家格式包括 IQ3_S；详见[文件要求](../gguf-trunk.md)和[原生兼容表](../native-compatibility.md)。视觉需要兼容的 F16/F32 投影文件，CUDA IQ 不支持 BF16 投影。

### GPU 架构与显卡系列

CUDA IQ 构建目标包括 Ampere（sm_80/86：A100、RTX 30）、Ada（sm_89：RTX 40）、Hopper（sm_90：H100）及 Blackwell（sm_120：RTX 50）；构建目标不代表每张显卡都经过实测。0.7.2 已在 Linux RTX 3080 Ti 验证；Windows、Metal、Blackwell、双 GPU、SM75 和 SM70 本次未复测。Apple Silicon 有独立的 Metal 引擎，详见[兼容表](../native-compatibility.md)。本版本提供源码和 Linux SM86 构建脚本，不包含预编译引擎。

## 硬件指南

统一权重仓库（Apache-2.0）：[`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)（24–48 GB 默认 4-bit `Unsloth UD-IQ4_XS` 权重，同时支持 `IQ3_XXS` / `Q4_K` / `Q6_K` / `Q8_0` 自定义 GGUF）。

| 显存 / 内存档位 | 代表硬件 | 权重目录与引擎 | 磁盘占用 | 推荐 KV 与最大上下文 |
|---|---|---|---:|---|
| **32 GB+ Blackwell** | RTX 5090, RTX PRO 4500 | `nvfp4/`（`qwen4_fast`） | ~45 GB | `--fp6` / `--fp4` · `64K` BF16 / `512K` FP8 / **`1M`** INT4 |
| **24–48 GB NVIDIA** | RTX 3090, 4090, A6000, L40S | `ud_iq4_xs/`（`tarnik_iq`，4-bit 默认） | ~32 GB | `64K` INT8（24 GB 占 `22.0 GiB`，100% 专家常驻显存）/ BF16（48 GB）· 可选 `--track iq3_xxs` |
| **16 GB NVIDIA** | RTX 5080, 5070 Ti, 4080, 4070 Ti S, 5060 Ti, 2000 Ada | `iq3_xxs/`（`tarnik_iq`） | ~27 GB | `64K` INT8 / **`256K`** INT4 · 100% 专家常驻显存（`14.3 GiB`） |
| **12 GB NVIDIA** | RTX 3060, 3080 Ti, 4070, 4070 Ti, 5070 *（建议 32 GB 内存）* | `iq3_xxs/`（`tarnik_iq`） | ~27 GB | `64K` INT8 / **`256K`** INT4 · 66–78% 热专家常驻显存 + Wave 12.5 混合 AVX2/PCIe |
| **8 GB NVIDIA** | RTX 3070, 4060 *（建议 32–64 GB 内存）* | `iq3_xxs/`（`tarnik_iq`） | ~27 GB | `32K` INT8 · 37.4% 热专家常驻显存 + Wave 12.5 混合 AVX2/PCIe（RTX 3070 `154–176 tok/s`） |
| **Apple Silicon 16 GB+** | M2 Pro 16 GB → M4 Ultra（Metal 3.1） | `iq3_xxs/`（`qwen4_fast_metal`） | ~27 GB | `16K` INT8（16 GB）/ `64K` INT8–BF16（24 GB+）· NVMe PLE + LRU |

---

## 文档

- **[原生引擎与格式兼容表](../native-compatibility.md)** · **[Linux Rust Host](../../rust/host/README.md)** · **[Tekken 文本分词](../../rust/tekken/README.md)**
- **[完整性能与精度评测 (`docs/BENCHMARKS.md`)](../BENCHMARKS.md)**
- **[第三方 UI 接入指南 (`docs/THIRD_PARTY_UIS.md`)](../THIRD_PARTY_UIS.md)**
- **[常见问题排查 (`docs/TROUBLESHOOTING.md`)](../TROUBLESHOOTING.md)**
- **[安全与隐私说明 (`docs/SAFETY.md`)](../SAFETY.md)**
- **[引擎回归测试矩阵](../../tests/REGRESSION.md)** · **[Apple Silicon Metal 架构规范 (`MAC_METAL_SPEC.md`)](../../MAC_METAL_SPEC.md)** · **[English README](../../README.md)**
