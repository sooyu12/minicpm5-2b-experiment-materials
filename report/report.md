---
title: MiniCPM5-2B 本地推理优化：量化、KV Cache 与连续批处理
course: 《计算机组成与体系结构》课程项目报告
author: 蒲思宇
student_id: "2024141530125"
cover_fields:
  - 题目编号: "#__（题目一 · MiniCPM）"
date: auto
abstract: |
  本文以 2.5B 参数的开源模型 MiniCPM5-2B 为对象，在单台 8 GB 显存的 RTX 4060 Laptop 笔记本上，比较了 Hugging Face Transformers bf16 基线与 llama.cpp CUDA 下的推理优化效果。优化手段包括 GGUF 权重量化（F16 / Q8_0 / Q4_K_M）、FlashAttention、KV cache 量化（q8_0 / q4_0）和连续批处理。统一测法下，Q8_0 与 Q4_K_M 的单流 decode 吞吐分别为 81.0–84.6 和 121.3–130.4 tok/s，相对基线（21.8–27.1 tok/s）提升 3.1–3.7 倍和 4.8–5.6 倍；p2048 的 TTFT 从 1085.8 ms 降至 303.4 / 318.4 ms。F16 对照表明引擎切换与量化各贡献约一半的加速。WikiText-2 困惑度由 11.4382 变为 11.3669（Q8_0）和 11.8809（Q4_K_M）；KV cache 量化在 32K 上下文下节省 617 / 972 MiB 显存，PPL 变化为 +0.002% / +1.58%。连续批处理在 16 并发下将聚合吞吐提高到单流的 6.31 倍。结合 Roofline、有效带宽与 kernel launch 剖析，本文对各配置的收益来源与适用边界给出了定量解释。
keywords: [MiniCPM5-2B, 大模型推理, 量化, KV cache, 连续批处理, Roofline]
numbering: cn
---

题目编号与名称：#__（题目一 · MiniCPM：AI 推理与搜索）

**队员信息**（贡献份额无需填写，将由教师侧 AI 分析三仓库 commit / PR 历史核定）

| 角色 | 姓名 | 学号 |
| --- | --- | --- |
| 组长 | 蒲思宇 | 2024141530125 |
| 组员 1 | —（1 人组） | — |
| 组员 2 | —（1 人组） | — |
: 队员信息

**仓库信息**（三仓库一律 public，评分结束后方可转私有）

| 项目 | 链接 |
| ------------------------ | ---------------------------------------- |
| 上游原始仓库（fork 来源） | https://github.com/OpenBMB/MiniCPM（fork：https://github.com/sooyu12/MiniCPM） |
| 核心仓库（代码 + commit 历史） | https://github.com/sooyu12/minicpm5-2b-inference-opt |
| 资料仓库（文档 / 资料 / 日志） | https://github.com/sooyu12/minicpm5-2b-experiment-materials |
| 向上游 PR | https://github.com/OpenBMB/MiniCPM/pull/406 |
: 仓库信息

# 背景与选题

大模型本地推理的性能主要受显存带宽和显存容量约束。自回归解码每生成一个 token 都需要读取全部权重：MiniCPM5-2B 有 2.5B 参数，bf16 权重约 5.03 GB，而 RTX 4060 Laptop 的显存为 8 GB，标称带宽约 256 GB/s。按 Roofline 模型估算，单流解码的算术强度约为 $2N / 5.03\,\mathrm{GB} \approx 1$ FLOP/Byte，远低于拐点，属于典型的访存受限；同时，8 GB 显存也限制了上下文长度与并发数，KV cache 大小和推理框架的算子开销都会直接影响实际性能。

本项目选择题目（一）AI 推理与搜索中的 MiniCPM。MiniCPM5-2B 采用标准 Llama 结构（42 层，16 个 Q 头与 2 个 KV 头的 GQA，131K 上下文），权重以 Apache-2.0 许可发布，官方提供 GGUF 量化权重（F16 / Q8_0 / Q4_K_M），llama.cpp 等推理引擎可以直接使用。该题与课程中的 Roofline、存储层次和 CPI 等分析模型对应，实验规模也适合在单台笔记本上复现。

实验范围分为两部分。基础版完成统一测法的基准框架、HF Transformers bf16 基线、llama.cpp 下 F16 / Q8_0 / Q4_K_M 的对照以及 WikiText-2 PPL 验证；进阶版进一步测试 KV cache 量化、连续批处理、FlashAttention 开关和 Roofline 有效带宽分析，并剖析 HF 基线的 kernel launch 开销。

# 方法与系统结构

**基线系统。** 基线按照模型卡 quickstart 实现：以 bf16 加载官方权重（revision d51d4c66…），默认 SDPA 注意力、fp16 KV cache、batch 为 1。transformers 5.27 默认会加载需要 triton 的 hub kernels，实验中关闭（`use_kernels=False`），以保持纯 PyTorch 参考实现。为分别统计 prefill 与 decode，实验没有直接调用 `generate`，而是手写贪心循环：先做一次 prefill 得到首个 token，之后每步输入 1 个 token 并传回上一步的 cache（transformers 5.x 中缓存接口为 `cache=`）。每段前后执行 `torch.cuda.synchronize()`，用 `perf_counter` 计时；显存同时记录 torch 的峰值分配与 pynvml 的整卡占用。

**优化系统。** 采用官方预编译 llama.cpp build b13562（Windows x64，CUDA 12.4 运行时）和官方 GGUF 权重，优化手段包括四类：

1. 权重量化：以 Q8_0（2.68 GB）和 Q4_K_M（1.56 GB）替代 F16（5.04 GB），每 token 权重读取字节降为 53% 和 31%；
2. 引擎优化：使用 llama.cpp 的融合算子、CUDA Graph 与 FlashAttention（`-fa on`），并用 `llama-bench` 测 kernel 级 prefill / decode；
3. KV cache 量化：`-ctk/-ctv` 选 q8_0 或 q4_0。对 42 层、2 个 KV 头、128 维的模型，每 token 的 KV 字节数为 $2 \times 42 \times 2 \times 128 \times$ 每元素字节，fp16 下为 43,008 B（42 KiB），q8_0 与 q4_0 约为 22.8 KB 和 12.1 KB；
4. 连续批处理：llama-server 以 `--parallel 16` 同时处理 1/2/4/8/16 个请求。

**访存模型。** 单流 decode 每 token 需读取权重与当前上下文的 KV，算术强度约 $2N/(W_{\mathrm{bytes}} + \mathrm{KV}_{\mathrm{read}})$，在三种权重格式下约为 1–3 FLOP/Byte，处于显存带宽受限区；prefill 的计算量随 prompt 长度线性增长，算术强度很快超过拐点，属于计算受限。对应的理论上限与实测对照见第四节。

**数据流。** 系统结构与数据流如图 1 所示。固定输入为 WikiText-2 raw test 的切片（128 / 512 / 2048 / 4096 token，长上下文 8192 / 16384 仅用于 llama.cpp），文本与哈希保存在核心仓库 `data/prompts/prompts.json`。生成统一采用贪心解码并固定输出 256 token，避免提前遇到 EOS 影响统计。llama.cpp 侧通过 `/v1/completions` 流式接口在客户端记录 TTFT 与各 token 到达时刻，同时保存服务端 `timings` 作为对照（两者 decode 速率差小于 0.5%）；GPU 状态由 pynvml 每 50 ms 采样一次。所有原始结果以 JSON 写入资料仓库 `results/raw/`，再由 `08_analyze.py` 生成表和图。

![系统结构与数据流](figures/fig_system.png)

# 实验设置

硬件与软件环境如表 3 所示，均为本机实测。模型与数据的来源、版本和许可见表 4，所有权重下载后均核对 SHA256。

| 项目 | 配置 |
| ------------ | ---------------------------------------------- |
| CPU | Intel Core i9-14900HX（8 P-core + 16 E-core，24 核 32 线程，L3 36 MB） |
| 内存 | 32 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8 GB（8187 MiB），驱动 617.71（CUDA UMD 13.4） |
| 操作系统 | Windows 11 家庭中文版 x64（10.0.26300） |
| 基线软件 | Python 3.12.4；PyTorch 2.10.0+cu128；Transformers 5.27.1；accelerate 1.16.0 |
| 优化软件 | llama.cpp build b13562（1.2.0-dev，commit d0a75b31，CUDA 12.4 x64 预编译）；cudart 12.4 |
| 实测 GPU 基础性能 | bf16 GEMM 21.83 TFLOPS；显存拷贝 204.2 GB/s（读+写）；GEMV 240.5 GB/s（权重读） |
: 硬件与软件环境

| 资源 | 来源与版本 | 许可 |
| -------------- | ------------------------------------------ | -------------- |
| MiniCPM5-2B 权重 | Hugging Face `openbmb/MiniCPM5-2B`，commit `d51d4c66…`（safetensors 5,033,557,096 B） | Apache-2.0 |
| GGUF 量化权重 | `openbmb/MiniCPM5-2B-GGUF`，commit `8ad02b78…`（Q8_0 2,679,710,688 B；Q4_K_M 1,561,318,368 B；F16 5,039,006,688 B） | Apache-2.0 |
| 评测数据 | Hugging Face `Salesforce/wikitext`，`wikitext-2-raw-v1` test，commit `b08601e0…` | CC BY-SA 3.0 / GFDL |
| 推理引擎 | llama.cpp b13562，https://github.com/ggml-org/llama.cpp | MIT |
: 模型、数据来源与许可

**测法与口径。** TTFT 为请求发出到首个生成 token 到达的时间；prefill 吞吐为 prompt token 数除以 prefill 耗时（llama.cpp 取服务端 `timings`，并与客户端 TTFT 对照）；decode 吞吐为（输出 token 数 − 1）除以首末 token 时间差，并用服务端 `predicted_per_second` 校验；峰值显存取 pynvml 50 ms 采样的最大值，以及相对空闲（开始前 1 s 采样的中位数）的增量，HF 另记录 torch 峰值分配。每个配置预热 1–2 次后正式测量 5 次（长上下文与批处理为 3 次），报告 5 次中位数与 [min, max]，并计算变异系数（CV）。失败或 OOM 的运行记入结果文件的 `failures` 字段，不丢弃。

**PPL 口径。** 使用 WikiText-2 raw test 前 64 个 2048-token 窗口，与 `llama-perplexity` 的默认算法一致：每个窗口的首 token 替换为 BOS，仅对后半段（位置 1025–2047，共 1023 个 token）计分，保证每个被评 token 至少有 1024 token 上下文，合计 65,472 个计分 token。HF 侧采用同一口径，并将 LM head 分块计算以控制显存。实验初期 HF 侧对整窗 2047 个 token 计分得到 13.29，与 llama-perplexity 的结果不可比；核对 llama.cpp 源码后统一为上述口径，同时将评测文本按 LF 写入并确认两侧分词序列完全一致。

实验配置矩阵如表 5 所示。

| 配置 ID | 引擎 | 权重 | FA | KV | 目的 |
| -------------------- | -------------- | ---------- | ------ | ---------- | ---------------- |
| `HF-bfloat16` | HF Transformers | bf16 | SDPA | fp16 | 官方基线 |
| `L-f16` | llama.cpp | F16 | on | f16 | 引擎对照（不量化） |
| `L-q8_0` | llama.cpp | Q8_0 | on | f16 | 8-bit 量化 |
| `L-q4_k_m` | llama.cpp | Q4_K_M | on | f16 | 4-bit 量化 |
| `L-q8_0-kvq8_0` / `kvq4_0` | llama.cpp | Q8_0 | on | q8_0 / q4_0 | KV cache 量化（32K 上下文池） |
| `L-q8_0-faoff` | llama.cpp | Q8_0 | off | f16 | FlashAttention 对照 |
| `batch-q8_0` | llama-server | Q8_0 | on | f16 | 连续批处理（并发 1–16） |
: 实验配置矩阵

# 结果与分析

## 单流吞吐、延迟与显存

单流测试条件为 batch = 1、贪心解码、固定输出 256 token，取 5 次中位数。decode 吞吐与加速比见表 6 和图 2，TTFT 与 prefill 吞吐见表 7 和图 3，显存见表 8 和图 4。

| 配置 | p128 | p512 | p2048 | p4096 |
| ---------------- | ---------- | ---------- | ---------- | ---------- |
| HF bf16（官方基线） | 25.38 (1.00×) | 27.10 (1.00×) | 21.83 (1.00×) | — |
| llama.cpp F16 | 48.34 (1.90×) | 48.26 (1.78×) | 47.30 (2.17×) | 46.01 |
| llama.cpp Q8_0 | 83.71 (3.30×) | 84.57 (3.12×) | 80.97 (3.71×) | 76.84 |
| llama.cpp Q4_K_M | 130.39 (5.14×) | 128.84 (4.75×) | 121.28 (5.56×) | 110.77 |
: 单流 decode 吞吐（tok/s）及相对 HF bf16 的加速比

| 配置 | p128 | p512 | p2048 | p4096 | prefill p512 | prefill p2048 |
| -------------- | ------ | ------ | ------ | ------ | ---------- | ---------- |
| HF bf16 | 50.0 | 127.9 | 1085.8 | — | 4002 | 1886 |
| llama.cpp F16 | 34.3 | 76.6 | 324.1 | 719.4 | 7142 | 6625 |
| llama.cpp Q8_0 | 53.9 | 89.4 | 303.4 | 665.1 | 7749 | 7080 |
| llama.cpp Q4_K_M | 42.7 | 88.0 | 318.4 | 723.9 | 7365 | 6651 |
: 单流 TTFT（ms）与 prefill 吞吐（tok/s）

| 配置 | 权重 | torch 峰值分配 (p2048) | nvidia-smi 峰值 | Δ over idle |
| -------------- | -------- | -------------- | ---------------- | -------------- |
| HF bf16 | 5.03 GB | 5586 | 6283–7124 | — |
| llama.cpp F16 | 5.04 GB | — | 6160–6239 | 4740–4819 |
| llama.cpp Q8_0 | 2.68 GB | — | 4333–4437 | 2863–2967 |
| llama.cpp Q4_K_M | 1.56 GB | — | 3379–3381 | 1841–1843 |
: 显存对比（MiB；HF 为 torch 峰值分配与 nvidia-smi 观测值，llama.cpp 为相对空闲的峰值增量）

![单流 decode 吞吐（误差棒为 5 次重复的 [min, max]）](figures/fig_decode_throughput.png)

![TTFT 随 prompt 长度的变化（横轴为对数刻度）](figures/fig_ttft.png)

![p2048 的峰值显存（HF 为 torch 峰值分配，llama.cpp 为相对空闲的增量）](figures/fig_memory.png)

从 decode 吞吐看，HF bf16 基线在 p128 / p512 / p2048 上为 25.38 / 27.10 / 21.83 tok/s。llama.cpp F16 为 48.34 / 48.26 / 47.30 / 46.01 tok/s（相对基线 1.90 / 1.78 / 2.17 倍），Q8_0 为 83.71 / 84.57 / 80.97 / 76.84 tok/s（3.30 / 3.12 / 3.71 倍），Q4_K_M 为 130.39 / 128.84 / 121.28 / 110.77 tok/s（5.14 / 4.75 / 5.56 倍）。权重由 5.03 GB 降至 2.68 GB 和 1.56 GB，decode 吞吐相应上升，与访存受限的判断一致。Q4_K_M 的字节数约为 Q8_0 的 58%，吞吐只高约 50%（121.3 对 81.0），低于字节数反比 1.72 倍，说明其反量化开销抵消了部分带宽收益。

F16 对照用于分离引擎与量化的贡献：不量化时仅切换引擎即有 1.78–2.17 倍提升；相对 F16，Q8_0 再提升约 1.7 倍，Q4_K_M 再提升约 1.5 倍，两者贡献大致相当。

TTFT 方面，短 prompt（p128）下 HF 为 50.0 ms，与 Q8_0 的 53.9 ms 接近，固定开销占主导；prompt 变长后差距扩大，p512 为 127.9 ms 对 89.4 ms，p2048 为 1085.8 ms 对 303.4 ms（Q4_K_M 为 318.4 ms），p4096 下 Q8_0 为 665.1 ms。p2048 的 prefill 吞吐由 1886 tok/s 提升至 7080 / 6651 tok/s。prefill 属于计算受限阶段，量化并不减少计算量，这部分收益主要来自 llama.cpp 的 GEMM 与 FlashAttention。

显存方面，HF 的 torch 峰值分配为 4834–5586 MiB，整卡观测峰值为 6283–7124 MiB；llama.cpp 相对空闲的峰值增量为 F16 4740–4819 MiB、Q8_0 2863–2967 MiB、Q4_K_M 1841–1843 MiB。以 Q8_0 为例，权重 2556 MiB 加上 `-c 8192` 预留的 fp16 KV cache 336 MiB，约 2892 MiB，与实测一致；Q4_K_M 的 1489 + 336 ≈ 1825 MiB 也与实测吻合。Q8_0 / Q4_K_M 相对 bf16 将峰值显存降低约 42% / 61%，为长上下文或更多并发留出了空间。HF 在 p4096 时峰值达到 8119 MiB，接近 8 GB 上限，TTFT 达数十秒且波动较大，判断为显存不足引起的换页，因此正式对比中 HF 仅测到 p2048。

稳定性方面，各配置重复测量的 CV 一般在 2–5%。首次完整运行 HF 基线时后台仍在下载 F16 权重，CV 达到 10–16%，关闭后台任务后重跑，表中为干净重跑的数据。p16384 的 TTFT 有一次 7.36 s 的离群值（中位数 4.14 s），原始数据均保留在资料仓库中。

## 困惑度（PPL）

统一口径下（后半窗计分，64 个窗口，65,472 个 token）各配置的 PPL 见表 9 和图 5。

| 配置 | PPL | 相对 HF bf16 |
| ----------------------------- | -------- | ------------------------ |
| HF bf16 基线 | 11.4382 | — |
| llama.cpp F16（KV f16） | 11.3578 | −0.70% |
| llama.cpp Q8_0（KV f16） | 11.3669 | −0.62% |
| llama.cpp Q4_K_M（KV f16） | 11.8809 | +3.87% |
| llama.cpp Q8_0 + KV q8_0 | 11.3671 | −0.62%（相对 Q8_0 f16 KV：+0.002%） |
| llama.cpp Q8_0 + KV q4_0 | 11.5469 | +0.95%（相对 Q8_0 f16 KV：+1.58%） |
: WikiText-2 困惑度（越低越好）

![WikiText-2 困惑度对比（虚线为 HF bf16 基线）](figures/fig_perplexity.png)

F16 与 Q8_0 的 PPL 分别为 11.3578 和 11.3669，与 HF bf16 的 11.4382 相差不到 0.7%（略低，处于数值精度与注意力实现差异的范围），可认为 Q8_0 基本无损。Q4_K_M 为 11.8809，较基线高 3.87%，是 5 倍以上吞吐的代价；对质量敏感时宜选用 Q8_0。KV cache 量化中，q8_0 的 PPL 为 11.3671，相对 f16 KV 仅高 0.002%；q4_0 为 11.5469，高 1.58%，以小幅质量代价换取更大的显存节省。

## FlashAttention 对照

在 Q8_0 权重、ctx 8192 下开关 FlashAttention 的结果见表 10 和图 6。

| 配置 | p512 | p2048 | p4096 |
| -------- | ------------------ | ------------------ | ------------------ |
| FA on | 89.4 / 84.57 | 303.4 / 80.97 | 665.1 / 76.84 |
| FA off | 91.0 / 81.64 | 470.8 / 76.51 | 1280.2 / 72.75 |
| FA 收益 | ~1.0× / +3.6% | 1.55× / +5.8% | 1.92× / +5.6% |
: Q8_0、ctx 8192：FlashAttention 开/关（TTFT ms / decode tok/s）

![FlashAttention 开/关对 TTFT 与 decode 吞吐的影响（Q8_0，ctx 8192）](figures/fig_flash_attention.png)

p512 时开关 FA 的 TTFT 接近（91.0 ms 对 89.4 ms），短 prompt 主要由固定开销决定；prompt 变长后差异明显，p2048 的 TTFT 由 470.8 ms 降至 303.4 ms（1.55 倍），p4096 由 1280.2 ms 降至 665.1 ms（1.92 倍），decode 吞吐也提升 3.6–5.8%。FlashAttention 通过分块与在线 softmax 避免显式存储 $L \times L$ 注意力矩阵，减少了注意力阶段的显存读写，上下文越长收益越明显。

## Roofline 与有效带宽

GPU 微基准实测结果为：bf16 GEMM（4096³）21.83 TFLOPS，512 MiB 显存拷贝 204.2 GB/s（读+写），512 MiB 矩阵的 bf16 GEMV 240.5 GB/s；RTX 4060 Laptop 的标称显存带宽约 256 GB/s。p2048 时 bf16 / F16、Q8_0、Q4_K_M 的 decode 算术强度约为 0.98、1.82、3.04 FLOP/Byte，均远低于约 85 FLOP/Byte 的拐点，处于访存受限区；按带宽估算的吞吐上限分别为 50.9、95.5、164.0 tok/s。表 11 给出了实测 decode 速率及对应的有效带宽（decode 速率乘以每 token 的权重与 KV 字节数）。

| 配置 | 权重 | 理论上限 (tok/s) | 实测 decode (p2048) | 有效带宽 | 占 256 GB/s |
| ---------------- | -------- | --------- | --------------- | ---------- | ---------- |
| HF bf16 | 5.033 GB | 50.9 | 21.83 | ≈112 GB/s | 44% |
| llama.cpp F16 | 5.039 GB | 50.8 | 47.30 | ≈243 GB/s | 95% |
| llama.cpp Q8_0 | 2.680 GB | 95.5 | 80.97 | ≈225 GB/s | 88% |
| llama.cpp Q4_K_M | 1.561 GB | 164.0 | 121.28 | ≈201 GB/s | 78% |
: p2048 单流 decode 的实测与 Roofline 对照

![p2048 decode 的有效显存带宽利用率](figures/fig_bandwidth_util.png)

F16 在 p2048 的有效带宽约 243 GB/s（标称的 95%），Q8_0 约 225 GB/s（88%）。在短上下文的 `llama-bench tg128` 中，F16 为 50.10 tok/s（约 252.5 GB/s，98.6% 标称），Q8_0 为 89.27 tok/s（约 239 GB/s，93%），两种格式已接近显存带宽上限。Q4_K_M 在 p2048 为 201 GB/s（78%），`tg128` 为 139.64 tok/s（约 218 GB/s，85%），字节数最少但有效带宽较低，原因应是反量化指令的额外开销。HF 基线仅利用 44% 的标称带宽，提升空间主要在软件层面。

## HF 基线的 kernel launch 开销

为分析 HF 基线带宽利用率偏低的原因，在 p2048 下用 `torch.profiler` 记录了 5 个 decode step，并单独测量了 30 个未开启 profiler 的 step（`11_profile_hf_launch.py`）。未开 profiler 时 decode step 的中位数为 47.8 ms（约 20.9 tok/s，与基线 21.8 tok/s 一致）。profiler 统计显示，每个 decode step 约有 2332 次 CUDA kernel launch：transformers 5.x 的 Llama 实现中 RMSNorm、RoPE、SiLU 以及各类逐元素运算均为独立算子，没有融合。Windows 上单次 launch 的 CPU 开销约为数微秒到十余微秒（profiler 下 `cudaLaunchKernel` 统计约 17.4 ms/step），累计后与 GPU 计算时间处于同一量级，GPU 有较多时间在等待下一个 kernel。由于 profiler 会放大 kernel 时长（记录到 77.5 ms/step，已超过实际墙钟时间），此处以未开 profiler 的 47.8 ms 与 launch 次数为主要依据，并结合 44% 的有效带宽相互印证。

llama.cpp 使用融合算子与 CUDA Graph（日志中 `USE_GRAPHS = 1`），每 token 的 kernel 数大幅减少，F16 的有效带宽达到 95%。因此即使不量化，仅切换引擎（HF → F16）也可获得 1.78–2.17 倍的 decode 提升。这可以看作 CPI / 指令开销在软件框架层面的体现：单个算子调用的固定开销被每步 2332 次调用放大到了数十毫秒。

## KV cache 量化

| KV 类型 | p2048 decode | p8192 decode | p16384 decode | 峰值Δ (MiB) | 相对 f16 省显存 | PPL |
| ---------- | ------------ | ------------ | ------------- | ----------- | -------------- | ------- |
| f16 | 81.05 | 75.51 | 66.31 | 3821 | — | 11.3669 |
| q8_0 | 77.90 | 66.79 | 55.99 | 3204 | −617 MiB | 11.3671 |
| q4_0 | 77.45 | 65.37 | 54.22 | 2849 | −972 MiB | 11.5469 |
: Q8_0 权重、ctx 32768 下 KV cache 量化对比（3 次中位数；峰值Δ为 p16384 时相对空闲的增量）

![KV cache 量化（32K 上下文池）：左为显存峰值增量，右为 decode 吞吐](figures/fig_kv_quant.png)

32768 个 token 的 fp16 KV 按公式计算为 $43{,}008 \times 32{,}768 = 1.31$ GiB（1344 MiB），q8_0 为 714 MiB，q4_0 为 378 MiB，理论上分别节省 630 MiB 和 966 MiB。实测 p16384 时的峰值增量从 3821 MiB 降至 3204 MiB（省 617 MiB）和 2849 MiB（省 972 MiB），与理论值基本一致（峰值绝对值受桌面程序占用影响，故采用相对空闲的增量）。

KV 量化的代价是长上下文下注意力需要反复读取并反量化 KV：p8192 的 decode 由 75.51 降至 66.79 / 65.37 tok/s（慢 11.5% / 13.4%），p16384 由 66.31 降至 55.99 / 54.22 tok/s（慢 15.5% / 18.2%），TTFT 略升 3–5%，p512 / p2048 等短上下文受影响较小（4–7%）。结合 PPL 结果，KV q8_0 几乎无损且 32K 上下文可省 0.6 GB，适合在 8 GB 显卡上开启长上下文；KV q4_0 可省近 1 GB，但需接受 PPL 上升 1.6% 以及长上下文 decode 慢 15–18%。若仅追求单流速度，仍以 f16 KV 最佳。

## 连续批处理

| 并发 N | 聚合 tok/s | 相对 N=1 | 每请求 TTFT (ms) | 每请求 E2E (ms) | 峰值 GPU (MiB) |
| ------ | ---------- | -------- | -------------- | -------------- | -------------- |
| 1 | 79.7 | 1.00× | 81.4 | 1605.6 | 5320 |
| 2 | 144.3 | 1.81× | 116.8 | 1765.3 | 5320 |
| 4 | 242.6 | 3.04× | 285.8 | 2101.4 | 5332 |
| 8 | 384.8 | 4.83× | 495.9 | 2637.2 | 5334 |
| 16 | 502.5 | 6.31× | 1105.2 | 4014.5 | 5336 |
: Q8_0、`--parallel 16 --ctx-size 32768` 下的并发请求扩展（p512 输入、128 输出，3 次中位数）

![连续批处理扩展：聚合吞吐随并发数变化（虚线为理想线性扩展）](figures/fig_batching.png)

并发由 1 增至 16 时，聚合输出吞吐从 79.7 提升到 502.5 tok/s，为单路的 6.31 倍；但每翻一倍的收益递减（2 路 1.81 倍、4 路 3.04 倍、8 路 4.83 倍、16 路 6.31 倍），16 路时约为理想线性（16 倍）的 39%。原因是权重读取被多请求分摊后，GEMM 与注意力计算、KV 读写及调度占比上升，瓶颈从纯访存转为计算与带宽混合受限，这与 Amdahl 定律的预期一致。延迟方面，单请求 TTFT 从 81 ms 增至 1105 ms（约 13.6 倍），E2E 从 1.6 s 增至 4.0 s（2.5 倍），适合多用户或离线批量场景，交互式单用户仍宜使用单流。

峰值显存几乎不随并发变化（5320–5336 MiB），因为 llama-server 在启动时已按 `-c 32768` 预分配 KV 池（16 个 slot，每个 2048 token，已在 `/props` 中确认），并发的显存代价在启动阶段支付。上下文长度与并发数共同决定 KV 池大小，这也是 KV 量化对长上下文和多并发的意义：32K 池下 f16 需 1.34 GiB，q8 为 0.71 GiB，q4 仅 0.38 GiB。

## 与课程模型的对照

| 课程模型 / 概念 | 本项目对应 |
| -------------------- | ------------------------------------------------------------ |
| Roofline（访存墙与算力墙） | decode 的 AI 约 1–3 FLOP/B，远低于约 85 FLOP/B 的拐点，F16 / Q8_0 有效带宽达 95% / 88% 标称；prefill 的 AI 随长度线性增长，计算受限，收益来自 FA 与 GEMM 而非量化 |
| 存储层次与数据复用 | 量化减少权重字节（5.03→2.68→1.56 GB）；KV 量化减少每 token 缓存字节（43→22.8→12.1 KB）；FlashAttention 减少注意力中间矩阵读写；批处理把一份权重读取复用于 N 个 token |
| CPI / 指令开销 | HF 基线每 token 约 2332 次 kernel launch，CPU 发射与 GPU 计算同量级（47.8 ms/step，有效带宽仅 44% 标称）；融合算子与 CUDA Graph 显著降低每 token 开销 |
| Amdahl 定律 | 并发 1→16 吞吐 6.3×（理想 16×）；权重读取被分摊后其余共享部分成为新瓶颈；单请求延迟同步上升 |
| 性能测量方法 | 预热、重复、中位数与 [min, max]、CV；客户端/服务端计时交叉验证；原始数据落盘与 SHA256 校验；贪心解码保证可复现 |
: 课程模型与实测结果的对照

# 结论

在 8 GB 显存的 RTX 4060 Laptop 上，MiniCPM5-2B 官方 HF Transformers bf16 基线单流 decode 为 21.8–27.1 tok/s；使用 llama.cpp 并配合量化后，Q8_0 达到 81.0–84.6 tok/s（3.12–3.71 倍），Q4_K_M 达到 121.3–130.4 tok/s（4.75–5.56 倍），p2048 的 TTFT 从 1085.8 ms 降至 303.4 / 318.4 ms，峰值显存相对 bf16 降低约 42% / 61%。F16 对照（不量化）为 46.0–48.3 tok/s（1.78–2.17 倍），说明引擎切换与量化各贡献了约一半的加速。主要结论如下：

1. **量化与吞吐**：权重字节由 5.03 GB 降至 2.68 GB、1.56 GB，decode 吞吐随之提升；Q4_K_M 字节数约为 Q8_0 的 58%，吞吐仅高约 50%，差额来自反量化开销。
2. **质量**：统一口径下 HF bf16 的 PPL 为 11.4382，F16 为 11.3578（−0.70%），Q8_0 为 11.3669（−0.62%），Q4_K_M 为 11.8809（+3.87%）；KV q8_0 为 11.3671（相对 Q8_0 f16 KV 仅 +0.002%），KV q4_0 为 11.5469（+1.58%）。Q8_0 基本无损，Q4_K_M 以约 4% 的 PPL 上升换取近 5 倍速度，KV q8_0 几乎没有质量代价。
3. **机理**：decode 处于 Roofline 的显存带宽受限区。F16 在 `tg128` 下达到 50.10 tok/s（权重读取约 252.5 GB/s，98.6% 标称带宽），p2048 有效带宽约 243 GB/s（95%）；Q8_0 约 225 GB/s（88%）；Q4_K_M 约 201 GB/s（78%），反量化 kernel 仍有优化空间。HF 基线仅达 44% 标称带宽，主要受每 token 约 2332 次 kernel launch 的 CPU 发射开销限制。
4. **KV cache 量化**：32K 上下文下 q8_0 / q4_0 分别节省 617 MiB / 972 MiB 显存，与 43 / 22.8 / 12.1 KiB/token 的理论值吻合；代价是长上下文 decode 慢 11–18%，PPL 仅变化 +0.002% / +1.58%。
5. **连续批处理与 FlashAttention**：并发 1→16 时聚合吞吐提升 6.31 倍，单请求 TTFT 增至 13.6 倍、E2E 增至 2.5 倍，16 并发扩展效率约为理想线性的 39%；FlashAttention 对 p4096 的 TTFT 贡献 1.92 倍。

**完成情况。** 基础版与进阶版均已完成：统一基准框架、HF 基线（p128 / p512 / p2048）、llama.cpp 的 F16 / Q8_0 / Q4_K_M 对照、WikiText-2 PPL、KV cache 量化（32K 池，8K / 16K 长上下文）、连续批处理（并发 1 / 2 / 4 / 8 / 16）、FlashAttention 对照、Roofline 与有效带宽分析、HF 基线 kernel launch 剖析。

**不足与下一步。** HF 的 p4096 因 8 GB 显存压力未纳入（仅保留 llama.cpp 的结果）；PPL 只用了 64 个窗口，也未做下游任务（如 MMLU / C-Eval 子集）的准确率验证；vLLM（WSL2）、DSpark 投机解码以及 AWQ/GPTQ 等 PyTorch 侧量化方案尚未测试，主要受时间和网络下载限制；实验仅在 Windows 11 上完成，Linux 下 HF 的 launch 开销较低，它与 llama.cpp 的差距可能缩小。此外，已向上游 OpenBMB/MiniCPM 提交文档 PR #406（补充 FlashAttention、KV cache 量化与连续批处理的消费级 GPU 说明），目前处于 OPEN 状态，尚未合并。

**实践建议。** 在 8 GB 消费级显卡上，日常使用推荐 Q8_0 + f16 KV + `-fa on`，速度、质量与显存较为均衡；显存或吞吐优先时可选 Q4_K_M（接受约 4% 的 PPL 上升）；需要 32K 长上下文或多并发时，KV 选 q8_0（几乎无损）或 q4_0；多用户服务可使用 `llama-server --parallel N` 提升吞吐，但需注意单请求延迟会变长，交互式场景仍应保持单流。

# AI 使用说明

本项目在编写基准测试与分析脚本、排查环境与接口问题、报告文字润色与 LaTeX 排版时使用了 AI 编码助手（OpenCode，模型 DeepSeek V4.1 Flash）。脚本部分由我提出测法与需求，AI 协助给出初稿和修改建议，我在本机实际运行、调试并核对结果；调试阶段借助它定位了 transformers 5.x 的 `cache=` 接口变化、hub kernels 加载失败和下载限速等问题；报告中的数据、结论由我整理确认，AI 协助文字润色与排版。全部实验数据均在本机实测，原始记录保存在资料仓库；代码通过 21 项 pytest 单元测试，客户端与服务端计时相互验证（decode 速率差小于 0.5%），模型与量化权重均核对 SHA256。AI 未生成、修改或编造任何实验数据。
