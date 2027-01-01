# Tarnik Community 上游资产审计与三批实施路线

审计快照为 2027-01-01 的 [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) 与 [Tarnik Community v0.6.0](https://github.com/tarnik-ai/Tarnik/tree/e9d7bdeba7b39c14095616c046b49a646f1047f0)。前三批路线和末尾索引保留实施前的判断。PR 作者的数据与容量估算仅供参考。本轮结果见[工作区实施与验收](#工作区实施与验收)和[复现步骤](#复现步骤)。`v0.6.0` 之后的前两个提交分别为 `0da4c5e`（CORS 与跨域鉴权）和 `441f724`（三批改动、测试与本报告）。后续修复与升级事项见 [0.6.1 更新记录](CHANGELOG.md)。

## 范围与方法

上游 [d0e0fcf](https://github.com/chenwainuo/qwen4_fast/commit/d0e0fcf) 共 177 个提交，Tarnik 共 454 个。`git rev-list --left-right --count e9d7bde...d0e0fcf` 为 277 和 0。上游唯一公开分支和 5 个标签均已进入历史。[97c0fa0](https://github.com/tarnik-ai/Tarnik/commit/97c0fa0) 的第二父提交为上游 HEAD。[首次 Rust 迁移](https://github.com/tarnik-ai/Tarnik/commit/6bbfb77) 之前的 `9b1a040` 已有全部上游历史和 161 个独有提交。提交祖先关系只能证明历史包含，Rust 等价性需要另行验证。

分页读取 81 个 PR、22 个 Issue，检查正文、74 条普通评论、3 份 Review、599 条文件变更和 228 次提交引用，去重得到 217 个提交。#13 和 #23 的文件列表分别有 121 和 134 条，均跨页。59 个提交对象在本地与上游历史中。未合并 PR 中 12 个不同提交通过 stable patch-id 找到本地匹配。对涉及的 155 个路径进一步筛查新增行并核对现有实现。#21、#55、#67 含 merge commit。SHA、文本重合、索引缺项均不能单独判定已实现或遗漏。

PR 有 18 个已合并、14 个关闭未合并、49 个开放（含 2 个草稿）。开放 PR 中 42 个来自 skygunner，另外 7 个为 OrpheusFei #21、renhiyama #32、antondziuin #43/#44、adikira #55、thetrung #102、Ruivalim #103。Issue 为 17 开放、5 关闭。结论优先考虑实际行为、正确性风险和适用设备。

## 第一批 · 正确性与兼容性

1. **#63 断连统计（P0，小至中）**。Python [最终写入失败测试](tests/test_serve_responses_order.py) 期望 cancelled、client_disconnect 和 1 个完成 token。Rust [generate](rust/src/generate.rs) 在终帧入队前记日志，入队失败会返回取消，[Stats::end](rust/src/info.rs) 随后生成默认报告，可能遗失 token、计时、工具状态和 response ID。保留已取得的报告，用真实可观察的通道失败作判据。队列接收不能证明客户端已收包。检查断连后及下一请求的 telemetry。
2. **#27/#61/#66/#67/#70/#83/#85 差分（中）**。对照 [options](rust/src/options.rs)、[生成](rust/src/generate.rs)、[响应](rust/src/reply.rs)、[服务](rust/src/main.rs) 和 [Python 阶段测试](tests/test_serve_phase_accounting.py)。验证两处 reasoning_budget_tokens 的优先级和 worker 参数、同批 stop 后的工具、非法工具原文跨 stop、两段 reasoning 顺序及截断、缓存命中和计时。95 token 正常触顶，96、97 在 96 触发循环时不能强添结束和答案，98 可各留 1 token。Messages 只剩 3 个 token 时检查实际发送上限和结束原因。测试缺口不直接算缺陷。
3. **#90 环境检查（小）**。[兼容修复](https://github.com/tarnik-ai/Tarnik/commit/ea02b8b) 已在 [serve.py](tools/serve.py) 处理 tokenizers 1.x compile。上游[第二份复现](https://github.com/chenwainuo/qwen4_fast/issues/90#issuecomment-8287937628) 涉及 1.0.1。本地两个 0.23.3 环境读取真实 tokenizer，`<|im_end|>` 均为 248046。复用环境要验证实际 API，避免仅检查 import 或强制降级。
4. **#40 预览（中）**。[共享启动器](rust/launch/src/lib.rs) 已有 backend、tokenizer、max_seq、sampling、prefix_cache_slots、argv，定制命令隐藏参数。补 schema_version、稳定错误和 model、ple、draft、kv 字段，兼顾 [Studio](https://github.com/tarnik-ai/tarnik-studio)、原 CLI 退出码和凭据保护。
5. **#10 后台服务（中）**。[scaffold](tools/scaffold.py) 原来主要转发目录、track、地址、端口及精度。保留用户指定的上下文和 KV，复用暖服务时检查不一致，禁止静默重启。#37、#38、#65 的主要诉求已有 [配置](rust/launch/src/config.rs) 和 [路径](tools/launch_paths.sh) 支持。#88 附件未运行。

## 第二批 · 性能与使用体验

### #44 CUDA 融合（中，优先实验）

[补丁 0de8842](https://github.com/antondziuin/qwen4_fast/commit/0de8842889bace95f05298a1dd32b187182a7433) 共 +211/−85。融合 Shared Expert Gate Dot、SwiGLU 和 Q8_1 打包，融合 DFlash2 Embedding 与 RMSNorm、卷积残差与 RMSNorm 和 Q8 输出，并调整 6144 维 SwiGLU 布局。对照 [原路径](csrc/engine_iq.cu) 与 [SM86 内核](csrc/kernels_iq_sm86.cuh)。#51–53 主要优化预填与调度，功能不同。

作者在 Windows RTX 5080 16GB、CUDA 12.8、SM120a 报告 40,481,260 字节相同、120/120 贪心一致，GSM8K 融合版 196/200 缺少基线质量对照。SM86、89 只有编译检查。[原始记录](https://github.com/antondziuin/qwen4_fast/blob/0de8842889bace95f05298a1dd32b187182a7433/benchmarks/iq_cuda_fusions/validation.txt) 同时有增减，board0 hybrid 317.2→329.7、board1 DFlash2 486.6→555.4、board2 hybrid 1056.1→1010.0、board3 DFlash2 542.2→521.5、board4 hybrid 337.1→350.4 tok/s。需要同硬件交叉配对 nospec、DFlash2、hybrid，覆盖 IQ3_XXS、UD/Venus IQ4_XS、长短提示、缓存命中和 4096/8192 分块。检查逐 token、草稿状态、寄存器和延迟。无证据的优化保持可回退。

### #32 多会话主存快照（高）

[原始 PR](https://github.com/chenwainuo/qwen4_fast/pull/32) +376/−1。[现有前缀缓存](csrc/prefix_cache.cuh) 的所有槽共享单链，未命中会失效。A 40K → A 41K → 标题 1K → B 20K → A 42K 可能重复预填。候选方案用有界 LRU 保存 QSA K/V、scale、Indexer、GDN、卷积、PLE、草稿、对齐检查点和 token 前缀。作者默认 4 slots、8192 MiB，在 RTX 4070、IQ3_XXS、512K 窗口报告 20K 冷预填约 4.2K tok/s、恢复等效 12–22K，A/B/C 的 nospec 与 hybrid 一致。部分测量早于最终补丁。

目标是缩短交替会话 TTFT，只做顺序恢复。首版默认关闭，限制主存，验证取消、容量淘汰、不同媒体、模型和参数隔离、草稿及分块一致性。未验证的驻留或视觉组合不得复用。

### #21 跨协议媒体（中）

[视觉](https://github.com/tarnik-ai/Tarnik/commit/bf0c297)、[前缀](https://github.com/tarnik-ai/Tarnik/commit/6f6c38e)、[CPU AVX2](https://github.com/tarnik-ai/Tarnik/commit/c4edb14)、[插值边界](https://github.com/tarnik-ai/Tarnik/commit/1565d31) 均已吸收。GPU/CPU Tower、IMROPE、视频、缩放及视觉前缀在 Chat 已可用。[Python](tools/serve.py) 与 [Rust](rust/src/messages.rs) 都拒绝 Responses、Messages、count_tokens 的媒体。复用已有解码与模板路径，接受 input_image 和 Base64 image，核对输入计数、工具混排及思考阶段重放，避免拓宽网络读取权限。

### #91 生成中速度（中）

[早期修正](https://github.com/tarnik-ai/Tarnik/commit/f7a9769) 删除按 SSE 事件数估计速度的逻辑。[Web UI](tools/chat_ui.html) 生成中显示 generating，完成后显示引擎测量值。按实际接受 token 和有效解码时长计算实时值。首 token 前、取消及切换请求后不得显示上一请求的速度。

### #55 K8V4（高）

[原始 PR](https://github.com/chenwainuo/qwen4_fast/pull/55) 同时改变 Windows I/O，共 +438/−60，分开验收。K 为 INT8，V 为 INT4。按[布局估算](benchmarks/iq-post-gray-j/README.md)，每层每 token 的 INT8、K8V4、INT4 载荷分别为 1088、832、576 B。相对 INT8，完整 64K、128K、256K、512K、1M 分别节省 160、320、640、1280、2560 MiB。256K、驻留 16384 时约节省 104 MiB GPU 和 640 MiB 主存，忽略对齐和附加工作区。作者在 5060 Ti 16GB 和 3090 24GB 测试过容量，质量尚无充分对照。

先做非 streaming 的独立模式，同步分配、写入、注意力、[Rust Host](rust/host/src/kv.rs)、启动校验及遥测。验证同精度推测一致性，另测相对 INT8 的长检索、数学、工具、代码和接受率。不能将容量推算当作质量验收。

## 第三批 · 平台扩展

1. **#9 WDDM（中）**。#18、#57 涉及 Windows 12GB/8GB OOM。Windows mmap 和预分配已有，大块 PLE 和冷专家仍可进入 cudaHostAllocMapped。评估普通内存加 cudaHostRegisterMapped 优先、分配失败回退并配对释放，避免部分驱动首次失败后持续失败。
2. **#55 Windows PLE（中高）**。Linux 有 O_DIRECT、pread 和线程池，Windows [当前实现](csrc/ple_table_iq.hpp) 为文件映射。`0ef7180` 引入无缓冲、Overlapped I/O、扇区对齐、线程池、256K 行 FIFO 和尾部缓冲回退。作者报告 262144 token 回放行计数和 GPU 字节比对。需要 Windows NVMe 实机验证，保留映射回退。
3. **#103 双 GPU（高）**。[作者方案](https://github.com/chenwainuo/qwen4_fast/pull/103) +544/−53，GPU1 层 0–19，GPU0 层 20–39、DFlash2 和输出头，通过 pinned 主存传递，预填双缓冲，顺序解码。要求两卡、Direct PLE、加载草稿、分块及验证宽度匹配。[Rust worker](rust/src/engine.rs) 选择单卡时会限制 CUDA_VISIBLE_DEVICES。作者在 Linux 双 RTX 3060 12GB 上短序列 21/21 一致；旧构建 8bca439 的 65K、130K、260K 冷预填 38.02、120.6、367.2 秒，重复 TTFT 1.97、1.74、1.31 秒。130K 另有约 60 秒异常等待，单卡对照只到约 8K。需要设备隔离、逐 token 和异常延迟验收。
4. **#39 混合核心（中高）**。报告设备为 i7-13700H、35W 4070 Laptop 8GB。[CPU MoE](csrc/cpu_moe_iq.hpp) 已考虑物理核心、cgroup 和 QWEN4_CPU_THREADS。识别可用性能核心、为 CUDA 主线程预留资源、避免过度自旋，需验证亲和性和笔记本功耗。
5. **#43 ElasticKV（非常高）**。[方案](https://github.com/chenwainuo/qwen4_fast/pull/43) +5952/−130，64-token 页、稳定页表、显存与固定主存分级预算、可选 SSD、跨页恢复和推测树提交、动态增长及统计。现有 [INT8 驻留](csrc/kernels_kv_stream.cuh) 使用固定主存池。作者在 5080 16GB、32769/128 MiB 和 65537/512 MiB 报告 177.7→237.3、242.9→319.2 tok/s，18 组配对、120 组静态对照。数字只比较 ElasticKV 内部驻留开关。先评估按需分配和预算，跨模式、取消与缓存正确性先于 SSD。
6. **#23/#89 SM75（高）**。作者有 Quadro RTX 6000 24GB 数据，Review 提出 Linux/Windows 安装器拒绝和 SM90 验证遗漏。须复核补丁及构建入口，正式支持暂缓，不能推及 SM70/V100。

## 已覆盖资产与复查依据

- [dea8f4e](https://github.com/tarnik-ai/Tarnik/commit/dea8f4e) 集中吸收 #51–53。#58 的 [P0-A.5 记录](benchmarks/iq-prefill-parity/p0-a5.md) 涵盖 `bd5abcd`、`b71f049`、`8b123c0`、`142fe50`。保留这些分块和草稿回归。
- #86 已拆入 [C++ Q4IQ](csrc/q4iq_file.hpp) 和 [Rust Host I/O](rust/hostio/src/lib.rs)。#97 的[下载器](tools/download_weights.py) 和[信任边界测试](tests/test_audit_trust_boundaries.py) 覆盖同源与跨源跳转。
- #101 见 `c7493bc`、`0d8d15b`、`dabd71d`、[隔离测试](tests/test_eval_isolation.py)、[KLD](tools/eval_kld.py)、[有效吞吐](tools/bench_a2a_strata.py) 和[质量评测](tools/eval_quality_suite.py)。#92–95 见 `a135e54`、`1b31501`、`4be4c8a`、[GPU 探测](rust/launch/src/device.rs)。
- 直接提交抽查包括 [d0e0fcf](https://github.com/chenwainuo/qwen4_fast/commit/d0e0fcf) 的 512 答案预留、[a8e97bc](https://github.com/chenwainuo/qwen4_fast/commit/a8e97bc) 的惩罚和循环检测、[f8c70fc](https://github.com/chenwainuo/qwen4_fast/commit/f8c70fc) 的下一轮快速路径、[647a9a6](https://github.com/chenwainuo/qwen4_fast/commit/647a9a6) 的 WDDM、[5adf188](https://github.com/chenwainuo/qwen4_fast/commit/5adf188) 的预算别名、[dbd176a](https://github.com/chenwainuo/qwen4_fast/commit/dbd176a) 的取消重置、[a44fa90](https://github.com/chenwainuo/qwen4_fast/commit/a44fa90) 的 MSVC、[18fec75](https://github.com/chenwainuo/qwen4_fast/commit/18fec75) 的 shortlist 和 PosRing、[81cb7d9](https://github.com/chenwainuo/qwen4_fast/commit/81cb7d9) 的 DDTree、Suffix Grafting、Top-64。

## 工作区实施与验收

2027-01-02，在 `e9d7bde` 基线上分阶段测试。复现最终版本时，服务端与推理进程均使用 `441f724` 的源码。测试环境为 Linux、单张 RTX 3080 Ti 12 GB（SM86）、CUDA 12.8.61 和 G++ 13.4.1。默认路径继续使用原有内核和 KV 分配策略。新实验选项均须显式选择。最明显的收益出现在轮流处理长会话时，单次解码吞吐没有稳定增益。

### 0.6.1 候选复验

两个 tokenizers 环境各运行 544 项 Python 测试，540 项通过，4 项跳过。Rust 服务对照通过 45 项，包含三种流式接口在部分输出后断连、累计计数及进程复用的检查。图像差分覆盖 Responses 和 Messages 的流式事件顺序与用量。启动预览 168 组一致，另测端口越界和设备可见性。

单卡 SM86 使用下方相同的 IQ3_XXS、BF16 PLE 与 INT8 KV。原生 Host 与 Rust Host 在三种解码模式下常规 24 对、质量题 12 对输出逐 token 一致。质量题每端严格格式仅通过 3/12，另 9 项包含额外解释或 Markdown 围栏。开启快照后长会话切换 12 对输出一致，三个模式切回时均复用 8192 token。单槽取消与淘汰、按需锁页 21 个请求的 token 与前缀计数核对通过。未据此切换默认设置。

### 第一批结果

- **断连与协议**。Rust 在收到 DONE 后尝试将终帧送入响应队列。队列关闭时保留 token 数、计时、工具统计和响应 ID，记为 `cancelled` / `client_disconnect`。入队成功只证明服务内交接成功。回归覆盖终帧接收方已关闭、预算别名、同批停止符及工具调用、思考阶段截断、缓存计数、Responses 事件顺序和 Messages 的末尾预算。
- **环境**。`deploy.sh` 和 `deploy.ps1` 共用相同的 Python 探针，实际构建微型 BPE，按需执行 `compile()`，检查词表查询、编码和解码。隔离运行 tokenizers 0.23.3、1.0.1 均通过。真实 Qwen 模板的中英文三轮输入分别得到 25、34、50 个 token，两版逐 ID 相同，`<|im_end|>` 均为 248046。PowerShell 本身未运行。
- **预览**。`--dry-run --json` 增加 `schema_version=1` 及模型、PLE、草稿、KV 字段。自定义命令隐藏 argv 和从中提取的路径。配置错误经 stderr 返回 `error.code`、`option`、`message`，无法可靠识别的选项可为空。两端 168 组有效预览一致。另测 CLI、TOML 覆盖、敏感参数隐藏和非法输入。修复了配置合并前拒绝单独覆盖 `--kv-swap-mb` 的问题，补测 7 组无效 KV 组合。
- **后台**。`tools/scaffold.py` 转发并保存 `--max-seq`、`--kv`。复用运行中服务时检查实际值，不一致会告警，服务继续运行。保留原 CORS 约束，无密钥只允许本机同源使用，有密钥的跨域实际请求仍要鉴权。

### 第二批结果

**#32 文本快照**。仅在 CUDA IQ、前缀缓存开启、INT8、无 streaming 时启用。活动链未命中后，从预算内的非活动快照选择最长可复用前缀。保存已提交的对齐 KV、scale、Indexer、检查点状态及前缀 ID。按槽数和总载荷预算淘汰旧项，超限跳过，取消时清空。默认 0 个槽。此功能在进程内保留文本历史，涉及敏感提示时需考虑保留期限。worker 仍然串行执行。

同一 Rust Host 二进制分别关闭和开启 2 槽、512 MiB 快照。先预热一轮，再执行 A → B → A → A。A 为 8,428 token，B 为 4,228 token。切回 A 时从 0 提升到复用 8,192 token，仅需预填 236 token。两种分块合计 24 对输出逐 token 一致。以下为切回请求写入 stdin 到收到第一条 `T` 的毫秒数，每模式每分块仅一个计时样本。

- 分块 4096，nospec 1761→154，DFlash2 1763→150，hybrid 1767→149。
- 分块 8192，nospec 1728→109，DFlash2 1734→113，hybrid 1741→112。
- 1 MiB 负对照无法存下快照，复用为 0，4 对输出一致。另用[单槽测试](tests/check_kv_swap.py)验证解码中取消、同进程冷恢复、两次 4096 命中和淘汰后的重新预填。

**#44 内核**。`TARNIK_IQ_FUSIONS` 为构建掩码，0 关闭，15 全开。按 nospec、DFlash2、hybrid 的顺序列出短提示的原路径→全开解码中位数，单位 tok/s。每模型每模式 8 对，共 72 对输出一致。

- GSQ-RCO IQ3_XXS 为 155.70→154.65、462.20→464.90、462.45→465.00。
- UD IQ4_XS 为 158.15→158.45、354.15→354.80、354.65→348.20。
- Agent-Venus IQ4_XS 为 150.25→149.85、331.60→331.15、331.55→328.00。
- IQ3_XXS 单项各测两模式、每模式 4 对，32 对均一致。掩码 1 共享专家门控的 nospec、hybrid 为 153.00→152.80、418.60→421.35。其余按 DFlash2、hybrid 排列，2 嵌入为 417.45→418.60、417.05→419.25，4 卷积为 417.70→418.25、418.15→418.85，8 SwiGLU 为 419.30→417.65、418.65→419.15。

最终源码又对比了掩码 0 与 15，IQ3_XXS、分块 8192、长提示 8,428 token，三模式共 12 对输出一致，分别为 143.95→143.80、281.00→281.30、280.25→281.30 tok/s。以上是开发阶段分批构建的顺序对照，使用重复的合成提示，接受率受输入影响。未做随机化交叉运行、长时间热稳定性或寄存器占用分析。保留默认关闭。

**#21 图像与 #91 遥测**。Python、Rust 对 Responses `input_image` 和 Messages Base64 `image` 复用现有视觉通路，支持 JSON、SSE 和 Messages `count_tokens`。禁止远程图片和嵌套工具媒体，视频限 Chat。用 F16 投影器、CPU 视觉编码与 CUDA 文本推理测试 128×128 纯红 PNG，两端两协议都回答红色，Messages 预估及实际输入均为 52 token。媒体差分比较 IMG/IMG2 与 GEN，JPEG 通道最大偏差 3，其余已测记录相同。`live_tokens` 按 worker token ID 统计，首 token 后至少 50 ms 且有第二个 token 才给出 `live_decode_tps`。按调用阶段清零。UI 生成中每秒轮询，空闲每五秒轮询。Node 解析两段脚本并检查 5 种显示状态，未做真实浏览器或 LAN 验收。

**#55 K8V4**。非 streaming 的 `--kv k8v4` 将 V 数据区减半，保留 K 的 INT8 和两组 scale。仅 CUDA IQ 接受该模式，自动选择不启用。C++ 与 Rust Host 在三模式的四道严格检查题上 12 对 token 相同。对照 INT8 时 6/12 序列有差异，比较器按设计退出 1。两种精度均在 8,800 token 输入中找回 `ZX-742`。数学题 K8V4 输出 `221`，INT8 追加答案文字。代码题两者均重复 `10`，JSON 题均额外输出 Markdown 围栏。四个样例不足以推断整体质量、工具能力或长上下文退化程度。

### 第三批结果与限制

- **#39 混合核心**。Linux 实机 8 个性能核和 12 个能效核。`QWEN4_CPU_PCORES=1` 在自动线程数下选用 CPU 1–7，预留一个性能核，尊重进程可用 CPU。显式正数 `QWEN4_CPU_THREADS` 优先。24 对输出一致，三模式中位数分别为 154.25→154.15、460.20→459.65、458.00→458.70 tok/s。未测笔记本功耗或 Windows 调度。
- **#43 部分实现**。Linux CUDA IQ 的 `--kv-grow` 要求 stdin 服务、INT8 和显式正数 `--kv-resident`。预留虚拟地址，在请求间按 4096 token 增长锁页主存，计入输出上限和推测空间。要求映射地址相同。首次跨多个注册区间的 DMA 报 `invalid argument`，改为按边界拆分后，16K 窗口内锁页从 42.5 增至 127.5 MiB，完整预分配为 170 MiB，固定与增长两种 streaming 分配 12 对输出一致。另测 24,577 窗口，非驻留与增长驻留各 21 个请求，逐 token 和前缀计数均一致。当前只增不缩，退出才释放。未实现完整 ElasticKV 分级预算、按页回收或 SSD 卸载。
- **#9 和 #55 Windows 原型**。编译定义 `TARNIK_WIN_REGISTER` 优先 VirtualAlloc 加 CUDA 注册，失败回退到 CUDA 锁页分配。`TARNIK_WIN_DIRECT` 为 PLE 启用对齐无缓冲重叠读取，尾块和失败路径用只读文件映射。临时 Win32 模拟测试覆盖 3 种格式、3 类 I/O 条件、27,000 次行对照、9 次越界拒绝和两种分配释放路径。另将[已有 PLE 测试](tests/ple_row_check.cpp)扩展到 Windows 实验分支，Linux 实际读取与模拟 8192 字节对齐的 Windows 读取均通过，包含 1,500 个随机批次。两个定义默认均不设置。仍需真实 Windows SDK 构建、WDDM 低内存恢复、NVMe 扇区与尾块、缓存重放和 PowerShell 部署验证。
- **#103 仅传输预检**。单卡要求双设备时退出 77，单卡双流回环 10 次传输零差异。未接入 20+20 层分割，尚需双卡验证跨设备事件、两张卡的可见性、与单卡逐 token 对照以及作者记录的长上下文停顿。
- **#23/#89 仅指令验证**。整模 SM75 构建被 `ptxas` 拒绝，现有 BF16 和部分矩阵指令要求 SM80。指令样例可编译为 SM75，在 SM86 上对 23 个 warp、3 组指令、每组每 warp 128 个结果做标量对照，零错误。未实现完整 BF16 替代路径，未放宽安装器的架构限制。SM75、SM70 和 Metal 未做整机验收。

### 既有 Agent-Venus 对照

保留 [Agent-Venus 配置](profiles/agent-venus-iq4-xs.toml) 和 [GGUF 兼容说明](docs/gguf-trunk.md)。Bartowski IQ4_XS 在两种读取器均为 834 条，使用 `ud_iq4_xs`。Bartowski IQ3_XXS 因专家类型不匹配被拒，lavender GSQ-RCO IQ3_XXS 的 834 条通过 CPU 读取。视觉仅验证 F16 投影器。

独立于融合测试的 v0.6.0 调查共 216 个请求。以下为五道均生成 384 token 的题目，每题两次热运行，按合计解码 token 与合计解码时长计算。数值按 UD / Venus 排列，单位 tok/s。Tarnik 加载草稿后的 nospec 为 143.61 / 134.85，DFlash2 为 278.75 / 222.79，hybrid 为 283.25 / 223.93。Tarnik 的 144 个请求在同模型同题下输出一致。外部 Strata 0.1.75.2 的 nospec 为 139.88 / 130.92，MTP 为 226.84 / 186.07，72 个请求的计数核对通过，重复贪心输出有差异。MTP 数据只属于 Strata。中文题输出长度不同，未纳入以上等长比较。

## 复现步骤

从仓库根目录使用 Bash。准备已安装 Python 依赖、Rust、FFmpeg、CUDA 及本地模型的环境。设 `M` 为含 `tokenizer-compat`、`ngram`、`DFlash2` 和 `GSQ-RCO-GGUF` 的目录。以下命令不下载权重，不要求替换运行中的服务。GPU 测试按顺序运行，使用独立输出目录。

```bash
export TARNIK_TOKENIZER_DIR="$M/tokenizer-compat"
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python3 -B -m unittest discover -s tests
bash rust/check.sh
python3 -B tests/check_kv_resident.py --self-check
bash -n deploy.sh && bash -n tools/build_iq.sh
shellcheck --severity=error deploy.sh tools/build_iq.sh
```

分别使用 tokenizers 0.23.3 和 1.0.1 的 Python 环境，均运行 542 项，538 通过，4 跳过。跳过项含 1 个 PowerShell 用例、3 个仅对 Rust 生效的遥测用例。`rust/check.sh` 覆盖两套服务，包括 Rust 遥测、格式、Clippy、工作区测试、生命周期、模板和媒体差分。Host 对照包含 55,582 个 KV 规划案例和 2,207,127 次分配核对。断连用例曾触发 Python `ConnectionResetError` 日志，套件退出 0。

```bash
D=$(mktemp -d)
model="$M/GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ple="$M/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
draft="$M/DFlash2/dflash2_q4.q4iq"
export NVCC=/opt/cuda-12.8/bin/nvcc CCBIN=/usr/bin/g++-13 ARCH=sm_86
TARNIK_IQ_FUSIONS=0 bash tools/build_iq.sh --rust-host "$D/base"
TARNIK_IQ_FUSIONS=15 bash tools/build_iq.sh --rust-host "$D/fused"
TARNIK_IQ_FUSIONS=0 bash tools/build_iq.sh "$D/cpp"
pair=(python3 -B tools/compare_iq_workers.py --baseline "$D/base" --model "$model"
      --tokenizer "$TARNIK_TOKENIZER_DIR" --ple "$ple" --draft "$draft")
# 0.6.1 对照使用默认关闭融合的两种 Host。
host_pair=(python3 -B tools/compare_iq_workers.py --baseline "$D/cpp" --candidate "$D/base"
           --model "$model" --tokenizer "$TARNIK_TOKENIZER_DIR" --ple "$ple" --draft "$draft")
"${host_pair[@]}" --rounds 2 --tokens 64
"${host_pair[@]}" --quality --rounds 1 --tokens 32
"${host_pair[@]}" --repeat 1050 --rounds 1 --tokens 32 --expect-resume 8192 --candidate-args --kv-swap-slots 2 --kv-swap-mb 512
"${pair[@]}" --candidate "$D/fused"
"${pair[@]}" --candidate "$D/fused" --chunk 8192 --repeat 1050 --rounds 1 --tokens 32 --expect-resume 0
for chunk in 4096 8192; do
    "${pair[@]}" --candidate "$D/base" --chunk "$chunk" --repeat 1050 --rounds 1 --tokens 32 \
        --expect-resume 8192 --candidate-args --kv-swap-slots 2 --kv-swap-mb 512
done
"${pair[@]}" --candidate "$D/base" --repeat 1050 --rounds 1 --tokens 32 \
    --resident 4096 --candidate-args --kv-grow
native=(--model "$model" --ple-gguf "$ple" --ple-io direct --ple-prefetch --dflash "$draft"
        --expert-profile profiles/expert_profile_q4ep.bin --max-seq 24577 --vram-reserve-mb 384)
python3 -B tests/check_kv_swap.py "$D/base" "${native[@]}"
python3 -B tests/check_kv_resident.py --grow --prompt-lengths 1024,8224 "$D/base" "${native[@]}"
"${pair[@]}" --candidate "$D/cpp" --kv k8v4 --quality --repeat 1460 --rounds 1 --tokens 32
"${pair[@]}" --candidate "$D/base" --candidate-kv k8v4 --quality --repeat 1460 --rounds 1 --tokens 32
```

最后一行跨精度，观察 `different` 和逐题 `passed`。脚本按 token 序列差异退出，答案格式另看 `passed`。`--candidate-args` 必须放最后。预算回退测试将 512 改成 1，同时改为 `--expect-resume 0 --modes nospec`。单项融合依次用 1、2、4、8 重新构建候选，比较时加 `--rounds 1 --tokens 32` 及前文相应的 `--modes`。替换 `--model` 可复测两种 IQ4_XS。性能核放置可通过 `QWEN4_CPU_PCORES=1` 启动 worker，核对 stderr 的 `worker CPUs`。比较调度策略时仅为候选 worker 设置该变量。

```bash
"$NVCC" -std=c++17 -ccbin "$CCBIN" -arch=sm_75 tests/check_sm75_mma.cu -o "$D/mma75"
"$NVCC" -std=c++17 -ccbin "$CCBIN" -arch=sm_86 tests/check_sm75_mma.cu -o "$D/mma86"
"$D/mma86"
"$NVCC" -std=c++17 -ccbin "$CCBIN" -arch=sm_86 tests/check_iq_bridge.cu -o "$D/bridge"
"$D/bridge" --loopback
"$D/bridge"
```

最后一行需要两张可见设备。单卡退出 77 代表跳过。

Windows 模拟数据仅为开发记录。以下为待执行的 Windows 验收命令，在已配置 MSVC 的命令提示符下，选择本地 NVMe 上的新目录。测试检查实际直接读取是否启用，然后强制切换到映射路径比对结果。若卷不支持无缓冲读取，回退本身不能通过直接读取验收。

```bat
set "D=%TEMP%\tarnik-ple-%RANDOM%-%RANDOM%"
mkdir "%D%" || exit /b 1
python tools\ple_row_golden.py --write-fixtures "%D%" || exit /b 1
cl /std:c++17 /O2 /EHsc /I. /DTARNIK_WIN_DIRECT tests\ple_row_check.cpp /Fo"%D%\rows.obj" /Fe"%D%\rows.exe" || exit /b 1
"%D%\rows.exe" "%D%"
```

整模复验需在目标系统分别构建默认、两个单开及双开版本，比较相同 GGUF 行和完整生成结果。停用实验时移除新增运行参数和环境变量，使用不带实验宏的基线构建。没有持久化 KV 格式变更或数据库迁移。

## 103 项逐条索引

条目状态是上游审计时的状态。已合并条目均在本地提交历史中。每个 PR 附当时的提交短 SHA、变更和提交页。链接对应的在线分支可能继续更新。

- [Issue #1](https://github.com/chenwainuo/qwen4_fast/issues/1) · CLOSED · 16 GB/12 GB cards: CUDA illegal memory access on prefill chunks of 17-64 tokens (d_hc_part4 undersized) — **已有，工作区至少 64 行保护，覆盖 17–64 token**
- [Issue #2](https://github.com/chenwainuo/qwen4_fast/issues/2) · OPEN · hardware requirements — **低显存路径已有，8GB/32GB 组合需实机**
- [Issue #3](https://github.com/chenwainuo/qwen4_fast/issues/3) · OPEN · Add vision/image support to qwen4_fast — **Chat 支持，另外两个入口见 #21**
- [Issue #4](https://github.com/chenwainuo/qwen4_fast/issues/4) · CLOSED · Add stateful conversation cache — **单链可用，跨会话见 #32**
- [PR #5](https://github.com/chenwainuo/qwen4_fast/pull/5) · CLOSED · feat(win,cache): Windows zero-commit UVA mmap, 16GB WDDM fixes, and HybridPrefixCache (17x multi-turn TTFT) — **WDDM 和前缀初版，后续 #6、#22** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/5/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/5/commits) `82ea6f70cf`
- [PR #6](https://github.com/chenwainuo/qwen4_fast/pull/6) · CLOSED · feat(win,cache): Windows zero-commit UVA mmap, WDDM guards, and HybridPrefixCache (17x multi-turn TTFT) — **Windows mmap 已有，缓存采用 #22** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/6/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/6/commits) `663b24f903`
- [PR #7](https://github.com/chenwainuo/qwen4_fast/pull/7) · MERGED · fix(w23): graceful fallback when cuBLASLt lacks MXFP8-VEC32 prefill support — **Blackwell cuBLASLt MXFP8 失败回退** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/7/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/7/commits) `747f3fd453`
- [PR #8](https://github.com/chenwainuo/qwen4_fast/pull/8) · CLOSED · feat(cache): Prefix cache for the next turn of a conversation, with replies identical to the uncached engine — **前缀缓存由 #22 取代** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/8/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/8/commits) `9f4f8e7915` `c25faa20e4`
- [PR #9](https://github.com/chenwainuo/qwen4_fast/pull/9) · CLOSED · fix(iq-engine): Windows WDDM mapped-host allocation poisoning breaks long-context startup — **候选，register-first 分配，见第三批** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/9/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/9/commits) `a936b0d691`
- [PR #10](https://github.com/chenwainuo/qwen4_fast/pull/10) · CLOSED · feat(scaffold): pass --max-seq/--kv through to the serve.py daemon; persist in state.json — **部分，后台上下文和 KV 持久化有缺口** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/10/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/10/commits) `2bf864ba14`
- [PR #11](https://github.com/chenwainuo/qwen4_fast/pull/11) · CLOSED · feat(iq-engine): KV streaming - host-authoritative K/V + VRAM slot pool, unlocks 512K/1M int8 with 100% expert residency on 24 GB — **主存 KV 由 #64 取代** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/11/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/11/commits) `2bf864ba14` `605dd5f105` `e80d1dc99d`
- [PR #12](https://github.com/chenwainuo/qwen4_fast/pull/12) · MERGED · Require an API key for non-loopback HTTP access — **非回环访问要求认证** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/12/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/12/commits) `5922c6d854` `a7614a3eaa`
- [PR #13](https://github.com/chenwainuo/qwen4_fast/pull/13) · MERGED · Support on-demand PLE reads and BF16/Q8_0 n-gram tables in the CUDA IQ engine — **PLE Direct、BF16、Q8_0** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/13/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/13/commits) `679bdf11e7` `1018596b48` `2ec27ce726` `11512e006f` `bfc17c0766` `7c839b9c81` `cafe772faa` `4f058e320e` `1419463434` `4a624d91a3` `d30b71c725` `0135533a16` `81c898ca10` `0b13298c3d` `196479c089` `a71e64524e` `0af0e24ef2` `ace5620822` `aeb66bc27e` `1a6882f4cb` `1b36c7ca69` `93ba2ad05d` `77220a34ff` `7b39c1cc3d` `806a22514a` `2eb7556d74`
- [PR #14](https://github.com/chenwainuo/qwen4_fast/pull/14) · MERGED · feat(serve): optional thinking budget, so a reply that only thinks still ends in an answer or tool call — **思考预算** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/14/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/14/commits) `20e88ee680`
- [PR #15](https://github.com/chenwainuo/qwen4_fast/pull/15) · MERGED · Queue hot expert metadata before cold-expert prefill transfers — **热专家元数据优先调度** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/15/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/15/commits) `55e866401e` `1fe653f45c`
- [PR #16](https://github.com/chenwainuo/qwen4_fast/pull/16) · MERGED · Accelerate sm86 INT8 QSA prefill with exact packed dequantization — **SM86 INT8 QSA 预填优化** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/16/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/16/commits) `3b5d312378` `0b682c2b55`
- [Issue #17](https://github.com/chenwainuo/qwen4_fast/issues/17) · CLOSED · serve.py: 一个停止读取的流式客户端会永久占住 EngineWorker.lock，之后所有请求排队挂死（GPU 0%） — **写入超时、取消、生命周期测试已有**
- [Issue #18](https://github.com/chenwainuo/qwen4_fast/issues/18) · OPEN · RTX 4070 12 GB (sm_89):  engine_iq.cu :1244  out-of-memory on Windows — every config fails identically right after the PLE table loads — **Windows 4070 OOM 有缓解措施，见 #9**
- [PR #19](https://github.com/chenwainuo/qwen4_fast/pull/19) · MERGED · serve: cancel generation when the HTTP client stops reading (fixes the queue-wide hang) — **取消停读客户端请求** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/19/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/19/commits) `c9366a496c`
- [Issue #20](https://github.com/chenwainuo/qwen4_fast/issues/20) · CLOSED · RTX 5090 (Windows, driver 617.42): cuBLASLt status=15 crash on first generation, both --fp4 and --fp6 — **5090 状态 15 见 #7**
- [PR #21](https://github.com/chenwainuo/qwen4_fast/pull/21) · OPEN · feat(vision): multimodal input - CLIP tower (GPU/CPU), IMROPE, video, smart_resize — **部分，视觉核心已有，待扩协议** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/21/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/21/commits) `824e6f167f` `81166410d6` `7accfbc879` `12207adbb1` `258146d6af` `87f722610a` `53af4b1036` `223a8697be` `9c59f5342f` `a819319854` `d476114216` `3b05107d8b` `635eb24b66` `1a3a2f754f` `267b9f6829` `21aae76a1b` `929bca39e1` `318f10dbc0` `1e4a766cb4`
- [PR #22](https://github.com/chenwainuo/qwen4_fast/pull/22) · MERGED · CUDA IQ: opt-in prefix reuse with single-chain checkpoint invalidation — **单链前缀缓存** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/22/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/22/commits) `2b922a10b6`
- [PR #23](https://github.com/chenwainuo/qwen4_fast/pull/23) · CLOSED · Bench/sm75 quant comparison — **暂缓正式支持 SM75，见 #89** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/23/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/23/commits) `beb307f478` `4499c14658` `3965d9be50` `b5f0ce803a` `ed36fcc03c` `a3973a7f51` `c38a133bac` `5222818d9e` `76d78c1fdb` `77d2dc5dff` `e71a7e1c02` `046bea85a9` `1447ac763c` `ad48704678` `9ce7b6ffc2` `8f920ece43` `11856b93e2` `937ffe93d5` `1f90978c24` `5381aa0c2b` `95fc832d88` `f49268aca6` `543d307a80` `d9cc1ed856` `0e4b192034` `c925f0ce99`
- [PR #24](https://github.com/chenwainuo/qwen4_fast/pull/24) · MERGED · Synchronize CUDA Top-64 tie handling in both reduction stages — **Top-64 相同分数同步** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/24/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/24/commits) `ae9a47d0ca`
- [PR #25](https://github.com/chenwainuo/qwen4_fast/pull/25) · MERGED · Fix streaming response order, split stop strings and daemon shutdown checks — **流顺序、分段停止、停止后台服务** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/25/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/25/commits) `dea65cdc7a` `27e10db676` `188e372bf5`
- [PR #26](https://github.com/chenwainuo/qwen4_fast/pull/26) · MERGED · Check complete long-context output parity separately from needle retrieval — **长上下文完整输出一致性检查** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/26/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/26/commits) `93aa2d4363`
- [Issue #27](https://github.com/chenwainuo/qwen4_fast/issues/27) · CLOSED · [serve.py] reasoning_budget_tokens ignored in both placements (v0.4.0) — per-request thinking budget has no effect — **预算别名已有，补优先级及 worker 断言**
- [PR #28](https://github.com/chenwainuo/qwen4_fast/pull/28) · MERGED · feat(windows,6gb): support --ple-io direct via unpinned Win32 mmap, unlock 6 GiB sm_86 tier, and add Win32 physical-core pinning — **Windows PLE mmap、6GB 档和物理核心绑定** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/28/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/28/commits) `bc8cabee6f`
- [PR #29](https://github.com/chenwainuo/qwen4_fast/pull/29) · MERGED · Bound JSON reads and close rejected HTTP/1.1 requests — **JSON 长度及 HTTP/1.1 拒绝处理** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/29/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/29/commits) `2b7245a425` `fd7db30702`
- [PR #30](https://github.com/chenwainuo/qwen4_fast/pull/30) · MERGED · feat(serve): expose runtime model discovery and native reasoning levels — **模型发现与原生 reasoning level** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/30/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/30/commits) `2b7245a425` `b44769fa0d`
- [PR #31](https://github.com/chenwainuo/qwen4_fast/pull/31) · MERGED · fix(iq): prevent skipped MoE prefill tiles with 4096/8192-token chunks — **大预填分块 MoE tile 完整性** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/31/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/31/commits) `004fbb6a2c`
- [PR #32](https://github.com/chenwainuo/qwen4_fast/pull/32) · OPEN · feat(cache): host-RAM whole-context KV swap for multi-session resume — **候选，多会话快照** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/32/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/32/commits) `d755ce4675` `f994b15cbe` `209bf98418`
- [PR #33](https://github.com/chenwainuo/qwen4_fast/pull/33) · MERGED · Limit preview resource loads and redact remote health details — **预览限制与远程健康信息保护** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/33/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/33/commits) `5c7b128b41` `195fd282e5`
- [PR #34](https://github.com/chenwainuo/qwen4_fast/pull/34) · MERGED · Honor Messages stops and tool counts, preserve Responses order and validate generation inputs — **Messages 停止、工具计数、Responses 顺序与参数** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/34/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/34/commits) `87b13bdde0` `e884fe511c` `41bf43f2ed` `2ed4489b7a` `ee076ba578` `9de0930376` `67a701a92e`
- [PR #35](https://github.com/chenwainuo/qwen4_fast/pull/35) · OPEN · Validate direct IQ and Metal prompts, draft vocabulary and PLE metadata — **已有，IQ/Metal prompt、草稿词表、PLE 元数据校验，Metal 待实测** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/35/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/35/commits) `75a5fc470b`
- [PR #36](https://github.com/chenwainuo/qwen4_fast/pull/36) · MERGED · feat(iq): load Qwen4 GGUF trunks directly without an offline Q4IQ conversion — **直接读取 GGUF 主模型** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/36/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/36/commits) `e464aa6e2c` `079aaf5cf2` `c2a0ff8986` `f12b5d87e6`
- [Issue #37](https://github.com/chenwainuo/qwen4_fast/issues/37) · OPEN · RFC: Unify the launch entry point and CLI options, and refactor startup, profile loading and parameter resolution — **Rust CLI、TOML、共享启动器已覆盖主要需求**
- [Issue #38](https://github.com/chenwainuo/qwen4_fast/issues/38) · OPEN · RFC: An optional GUI launcher for qwen4_fast — model selection, hardware recommendations, profiles and services — **独立 Tarnik Studio 路线**
- [Issue #39](https://github.com/chenwainuo/qwen4_fast/issues/39) · OPEN · 8 GB laptop (RTX 4070 sm_89, 35 W) benchmark vs Strata + asks: active-session KV streaming (128k–256k INT8) & hybrid P-core worker headroom — **部分，INT8 驻留已有，混合核心调度待研究**
- [PR #40](https://github.com/chenwainuo/qwen4_fast/pull/40) · OPEN · Share server launch resolution and preview worker arguments with --dry-run — **部分，预览和脱敏已有，缺稳定结构化错误和版本** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/40/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/40/commits) `6e8702e73e` `d6aa6e86ff`
- [PR #41](https://github.com/chenwainuo/qwen4_fast/pull/41) · OPEN · Expose --pf-chunk for CUDA IQ server launches — **已有，Python、Rust、TOML 暴露 pf-chunk** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/41/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/41/commits) `98def2b4b0` `45525728b5`
- [PR #42](https://github.com/chenwainuo/qwen4_fast/pull/42) · OPEN · Forward qwen4 serve to the existing foreground server — **已有，前台 serve 及 Rust 入口** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/42/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/42/commits) `d4488a1c66` `50c13aea43`
- [PR #43](https://github.com/chenwainuo/qwen4_fast/pull/43) · OPEN · Add opt-in paged KV for CUDA IQ across VRAM, pinned host memory and SSD — **候选，按需分页，SSD 后置** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/43/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/43/commits) `cb7d794932` `a65cfd0205`
- [PR #44](https://github.com/chenwainuo/qwen4_fast/pull/44) · OPEN · Fuse shared expert and DFlash2 CUDA kernels in the IQ engine — **候选，四组 CUDA 优化分别验收** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/44/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/44/commits) `0de8842889`
- [PR #45](https://github.com/chenwainuo/qwen4_fast/pull/45) · OPEN · fix(cli): safely stop manually launched serve.py pipelines on Linux — **已有，Linux 停止前检查进程身份** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/45/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/45/commits) `d655cf4d98` `32faa1438c` `c633bebd3f`
- [PR #46](https://github.com/chenwainuo/qwen4_fast/pull/46) · CLOSED · CUDA IQ: stream INT8 KV for long contexts (41% more GPU-resident experts at 256K on 12 GB, and all experts at 512K on 20GB brings large decode speed gain) — **由 #64 取代** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/46/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/46/commits) `3a41429fb2` `d94a4d6a06` `3ace205bfd` `2e98c04bb8` `2671f5c9cb`
- [PR #47](https://github.com/chenwainuo/qwen4_fast/pull/47) · CLOSED · Honor Chat Completions stop strings before emitting later tool calls (streaming and sync) — **由 #61 取代** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/47/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/47/commits) `2c80f9b093`
- [PR #48](https://github.com/chenwainuo/qwen4_fast/pull/48) · OPEN · Require a matching SHA-256 entry before qwen4 update replaces installed binaries — **已有，更新校验 SHA256 与回退** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/48/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/48/commits) `1d77b840ff` `2129305ab7`
- [PR #49](https://github.com/chenwainuo/qwen4_fast/pull/49) · CLOSED · Apply the shared POST body checks to /api/show — **由 #62 取代** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/49/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/49/commits) `6be34a9d98`
- [PR #50](https://github.com/chenwainuo/qwen4_fast/pull/50) · OPEN · Reuse the whole 8K prompt when appending 140 tokens to an aligned CUDA IQ prefix — **已有，完整 8K 命中及视觉边界** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/50/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/50/commits) `eec0eee746`
- [PR #51](https://github.com/chenwainuo/qwen4_fast/pull/51) · OPEN · Overlap cold expert staging with the resident MoE down projection during large IQ prefills — **已有，冷热专家传输与计算重叠** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/51/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/51/commits) `ab89a3d516`
- [PR #52](https://github.com/chenwainuo/qwen4_fast/pull/52) · OPEN · Use byte permutation for IQ3_S sign masks in the CUDA IQ prefill gate/up kernel — **已有，IQ3_S sign mask 字节排列** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/52/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/52/commits) `be314800ef`
- [PR #53](https://github.com/chenwainuo/qwen4_fast/pull/53) · OPEN · Avoid a full QKVZ conversion pass during CUDA IQ prefill on sm_86 — **已有，限定 SM86 的延迟 BF16 舍入** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/53/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/53/commits) `d72a154965`
- [PR #54](https://github.com/chenwainuo/qwen4_fast/pull/54) · CLOSED · Report why Responses requests stop and mark disconnected SSE clients as cancelled — **由 #63 取代** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/54/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/54/commits) `cd8694352c`
- [PR #55](https://github.com/chenwainuo/qwen4_fast/pull/55) · OPEN · PLE direct I/O on Windows (FILE_FLAG_NO_BUFFERING) + new --kv k8v4 mixed-precision KV mode — **拆分 K8V4 与 Windows 无缓冲读取** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/55/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/55/commits) `f3249b68bb` `5b9e6c719e` `faa481388d` `b3cbeda60e` `0ef718083e` `f5f6b562f1`
- [Issue #56](https://github.com/chenwainuo/qwen4_fast/issues/56) · OPEN · Should CUDA IQ greedy output stay identical across --pf-chunk 4096 and 8192? — **4096/8192 一致性见 #58**
- [Issue #57](https://github.com/chenwainuo/qwen4_fast/issues/57) · OPEN · Windows 11, RTX 4060 8 GB + 32 GB RAM, v0.4.1: engine_iq.cu:1487 out of memory right after PLE table load (same signature as #18) — **Windows 4060 OOM 有用户反馈，需本版实测**
- [PR #58](https://github.com/chenwainuo/qwen4_fast/pull/58) · OPEN · fix(iq): make prefill projections chunk-size consistent (4096-row GEMMs, tail rule, window split) — **已有，分块预填与草稿状态一致性** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/58/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/58/commits) `ac14a9b980` `a7f03748c4` `6db6214604` `c876e5e813` `f57de1278a` `3649f822ef`
- [PR #59](https://github.com/chenwainuo/qwen4_fast/pull/59) · OPEN · fix(serve): require loopback Host for local auth exemption, bound engine reads, atomic config writes — **已有，回环 Host、读取限制、配置原子写入** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/59/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/59/commits) `d452c13660` `3f54f80381` `627faffec5`
- [PR #60](https://github.com/chenwainuo/qwen4_fast/pull/60) · OPEN · ci: compile CUDA engines and gate IQ kernel stack; pin actions; fail on missing release checksums — **工作流代码已有，Actions 停用** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/60/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/60/commits) `1019e7c3aa` `3c2cea70fb` `834f6aaa9c`
- [PR #61](https://github.com/chenwainuo/qwen4_fast/pull/61) · OPEN · fix(chat): stop consuming visible text and later tool calls at the first stop string (supersedes #47) — **主体已有，补同一推测批次内 stop 后接工具** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/61/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/61/commits) `67196bcdd4` `a3bf0b7c23`
- [PR #62](https://github.com/chenwainuo/qwen4_fast/pull/62) · OPEN · fix(serve): apply shared request framing checks to /api/show (supersedes #49) — **已有，两端检查 /api/show 长度及完整性** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/62/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/62/commits) `a887e1bbb2` `22c30feead`
- [PR #63](https://github.com/chenwainuo/qwen4_fast/pull/63) · OPEN · fix(serve): distinguish Responses disconnects from completion and log stop diagnostics (supersedes #54) — **部分，Rust 终帧取消可能丢失已取得的统计** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/63/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/63/commits) `760fbc5a04`
- [PR #64](https://github.com/chenwainuo/qwen4_fast/pull/64) · OPEN · feat(iq): INT8 KV streaming with 65536-token default for eligible windows (supersedes #46) — **已有，CUDA 与 Rust Host 的 INT8 KV 驻留** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/64/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/64/commits) `3a41429fb2` `d94a4d6a06` `3ace205bfd` `2e98c04bb8` `2671f5c9cb` `8faf5ddc0c` `8b089886c7`
- [Issue #65](https://github.com/chenwainuo/qwen4_fast/issues/65) · OPEN · Why is everything in my $HOME directory? — **共享目录和配置已有，旧安装入口可统一**
- [PR #66](https://github.com/chenwainuo/qwen4_fast/pull/66) · OPEN · feat(serve): per-request usage/timings truth fields (cache_n, cached_tokens, prompt_ms) — **已有，补真实命中与提前中止的分段计时** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/66/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/66/commits) `5b8ad9dceb` `035ad0dc34` `6bf86f3e3b`
- [PR #67](https://github.com/chenwainuo/qwen4_fast/pull/67) · OPEN · fix(serve): structure tool calls only when declared; budgeted phase-rate denominators — **已有，补 stop 跨非法工具文本的回归** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/67/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/67/commits) `5b8ad9dceb` `035ad0dc34` `24ca62d210` `6bf86f3e3b` `fbd5990d8a` `0e686cc426` `7368d9a923` `5a0209944d`
- [PR #68](https://github.com/chenwainuo/qwen4_fast/pull/68) · OPEN · feat(serve): mirror server and engine diagnostics to a log file — **已有，日志镜像和凭据保护** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/68/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/68/commits) `982228794d` `a1a648e86f` `02515324ec`
- [PR #69](https://github.com/chenwainuo/qwen4_fast/pull/69) · OPEN · feat(engine): print the build identity at startup — **已有，独立构建标识** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/69/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/69/commits) `d7855f11ef`
- [PR #70](https://github.com/chenwainuo/qwen4_fast/pull/70) · OPEN · fix(serve): report Responses truncation and stop dropping thinking on /v1/responses — **已有，补多段推理、工具与截断组合** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/70/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/70/commits) `760fbc5a04` `1c5cabc8d6` `dd0a21c538` `c6748f3d4d` `fbccc368f8`
- [PR #71](https://github.com/chenwainuo/qwen4_fast/pull/71) · OPEN · fix(gguf): read past FLOAT64 metadata arrays in direct IQ loading — **已有，两种读取器支持 FLOAT64 数组** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/71/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/71/commits) `ab0415a503`
- [PR #72](https://github.com/chenwainuo/qwen4_fast/pull/72) · OPEN · fix(pack): reject truncated GGUF tensors and preserve the previous Q4IQ on failure — **已有，拒绝截断 GGUF 和 Q4IQ 原子写入** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/72/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/72/commits) `fed4a5e42b` `5bcb3eeb1d`
- [PR #73](https://github.com/chenwainuo/qwen4_fast/pull/73) · OPEN · fix(train): keep the DFlash baseline when the final checkpoint scores worse — **已有，训练保留最佳 checkpoint** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/73/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/73/commits) `571d4b0782` `1d55bd32ac`
- [PR #74](https://github.com/chenwainuo/qwen4_fast/pull/74) · OPEN · fix(bench): preserve published hardware records when raw logs are incomplete — **已有，拒绝残缺日志覆盖已发布成绩** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/74/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/74/commits) `c8a43f4d8b`
- [PR #75](https://github.com/chenwainuo/qwen4_fast/pull/75) · OPEN · fix(web): label sampled GPQA and show measured HumanEval coverage per device — **已有，GPQA 抽样标记与 HumanEval 覆盖率** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/75/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/75/commits) `9093cda844`
- [PR #76](https://github.com/chenwainuo/qwen4_fast/pull/76) · OPEN · feat(bench): separate the thinking budget from the benchmark output limit — **已有，思考预算与总输出分离** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/76/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/76/commits) `7d1dd8fc04`
- [PR #77](https://github.com/chenwainuo/qwen4_fast/pull/77) · OPEN · test(ple): verify physical read counts when a repeated row spans two blocks — **已有，跨块重复 PLE 行读取检查** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/77/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/77/commits) `a405263e99`
- [PR #78](https://github.com/chenwainuo/qwen4_fast/pull/78) · OPEN · test(sampling): check the raw Top-64 boundary and rejection distribution independently — **已有，Top-64 和拒绝采样独立验证** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/78/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/78/commits) `c86678788d`
- [PR #79](https://github.com/chenwainuo/qwen4_fast/pull/79) · OPEN · fix(metal): respect the expert cache budget and finish short speculative tails — **已有，Metal 缓存预算与生成尾段，待实机** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/79/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/79/commits) `e487a46be6`
- [PR #80](https://github.com/chenwainuo/qwen4_fast/pull/80) · CLOSED · fix(eval): fail incomplete parity runs and distinguish measurements from quality gates — **由 #101 整合** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/80/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/80/commits) `88b71bd6e8`
- [PR #81](https://github.com/chenwainuo/qwen4_fast/pull/81) · CLOSED · fix(eval): match parallel BFCL calls one to one and preserve numeric precision — **由 #101 整合** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/81/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/81/commits) `32bcef1196`
- [PR #82](https://github.com/chenwainuo/qwen4_fast/pull/82) · CLOSED · fix(eval): isolate generated Python and read LiveCodeBench data without unpickling objects — **由 #101 整合** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/82/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/82/commits) `7d33d7d3c1`
- [PR #83](https://github.com/chenwainuo/qwen4_fast/pull/83) · OPEN · fix(serve): count tokens at the thinking guard boundary and keep answer reserve independent — **主体已有，补 95–98 token 边界** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/83/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/83/commits) `6e3f7c5db6`
- [PR #84](https://github.com/chenwainuo/qwen4_fast/pull/84) · OPEN · fix(iq): finish short speculative tails without losing the remaining context — **已有，接近上下文末尾的短推测** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/84/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/84/commits) `4077cf2220`
- [PR #85](https://github.com/chenwainuo/qwen4_fast/pull/85) · OPEN · fix(messages): report max_tokens when the input leaves less context than requested — **已有，补 Messages 仅剩 3 个 token** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/85/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/85/commits) `a35fdd8aaf`
- [PR #86](https://github.com/chenwainuo/qwen4_fast/pull/86) · OPEN · fix(iq): validate the Q4IQ directory and tensor extents before loading weights — **已有，版本、目录、名称及范围校验拆入独立读取器** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/86/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/86/commits) `44b3ec186d`
- [PR #87](https://github.com/chenwainuo/qwen4_fast/pull/87) · OPEN · fix(cuda): align IQ single-token MoE rounding and exclude padded DFlash rows — **已有，单 token MoE 舍入和排除草稿 padding** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/87/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/87/commits) `2884ce5064`
- [Issue #88](https://github.com/chenwainuo/qwen4_fast/issues/88) · OPEN · I have written a GUI for "Serving" — **第三方 GUI 只作交互参考，未执行附件**
- [Issue #89](https://github.com/chenwainuo/qwen4_fast/issues/89) · OPEN · Feature request: NVIDIA Turing (sm_75) support for qwen4_fast_iq on Quadro RTX 5000 16 GB — **暂缓正式支持，见 #23**
- [Issue #90](https://github.com/chenwainuo/qwen4_fast/issues/90) · OPEN · Fresh install broken: tokenizers 1.0.0 removed token_to_id, serve.py tokenizer fallback crashes — **已有 compile 兼容，补复用环境功能检查**
- [Issue #91](https://github.com/chenwainuo/qwen4_fast/issues/91) · OPEN · Chat UI shows misleadingly low tok/s while generating (correct only after the reply finishes) — **已有最终速度，缺实际生成中速度**
- [Issue #92](https://github.com/chenwainuo/qwen4_fast/issues/92) · OPEN · Windows: stray console windows while the server runs (nvidia-smi flashes every ~2 s, engine console stays open) — **已有，Python 与 Rust 隐藏 Windows 子进程窗口**
- [Issue #93](https://github.com/chenwainuo/qwen4_fast/issues/93) · OPEN · qwen4 stop on Windows can misreport a running daemon as "not signalable" (os.kill(pid, 0) is not a safe liveness probe) — **已有，WaitForSingleObject 检查进程**
- [Issue #94](https://github.com/chenwainuo/qwen4_fast/issues/94) · OPEN · After setup the `qwen4` command is not found (shim directory is not added to PATH) — **已有，输出实际可执行路径**
- [Issue #95](https://github.com/chenwainuo/qwen4_fast/issues/95) · OPEN · qwen4 --status / --stop crash with UnicodeEncodeError when stdout is not Unicode-capable — **已有，终端编码回退**
- [PR #96](https://github.com/chenwainuo/qwen4_fast/pull/96) · OPEN · fix(engine): bounds-check Blackwell PLE shards and overflow-safe IQ PLE head range — **已有，Blackwell 分片、IQ 范围和 Windows 64 位定位** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/96/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/96/commits) `7469621a1c`
- [PR #97](https://github.com/chenwainuo/qwen4_fast/pull/97) · OPEN · fix(download): strip Authorization on cross-origin HF redirects — **已有，跨源下载删除 Authorization，同源/跨源回归** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/97/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/97/commits) `be17741167`
- [PR #98](https://github.com/chenwainuo/qwen4_fast/pull/98) · OPEN · docs: correct stale feature claims and benchmark labels — **主要说明及性能指标已修正** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/98/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/98/commits) `4fff485464`
- [PR #99](https://github.com/chenwainuo/qwen4_fast/pull/99) · OPEN · ci: package and upload macOS arm64 Metal artifact — **macOS ARM64 工作流已有，Actions 停用** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/99/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/99/commits) `ab2ff15af4` `a527693616`
- [PR #100](https://github.com/chenwainuo/qwen4_fast/pull/100) · OPEN · test(serve): prevent false passes in disconnect-cancel checks — **已有，断连回归与 Rust worker 生命周期测试** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/100/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/100/commits) `9088caf159`
- [PR #101](https://github.com/chenwainuo/qwen4_fast/pull/101) · OPEN · fix(eval): acceptance integrity and completion gating (consolidates #80/#81/#82) — **已有，隔离、完整性、评分与证据校验** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/101/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/101/commits) `35aaa162dc` `6b525ebdc1` `a22d163463`
- [PR #102](https://github.com/chenwainuo/qwen4_fast/pull/102) · OPEN · fix(serve): expose --vram-reserve-mb via QWEN4_VRAM_RESERVE_MB to prevent silent Wave 9 mirroring at near-fit VRAM — **已有，两端支持 QWEN4_VRAM_RESERVE_MB** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/102/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/102/commits) `fff2547ecc`
- [PR #103](https://github.com/chenwainuo/qwen4_fast/pull/103) · OPEN · Add an experimental two-GPU layer split for the CUDA IQ engine — **候选，实验性双 GPU 分层** · [补丁](https://github.com/chenwainuo/qwen4_fast/pull/103/files) · [提交](https://github.com/chenwainuo/qwen4_fast/pull/103/commits) `9ff363fb05` `8c823505cc` `8bca43968b` `eb9b402d02` `58d896c981`
