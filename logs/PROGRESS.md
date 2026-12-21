# 过程日志（PROGRESS）

记录实验过程：每一步做了什么、命令、结果、遇到的问题与处理方式。原始数据在 `results/raw/`。

## 2026-12-20（北京时间）

- 阅读课程要求 & 模板套件；确认单人完成、选题 MiniCPM（题目一·AI 推理与搜索）。
- 探测本机：i9-14900HX（24C/32T）、32GB RAM、RTX 4060 Laptop 8GB、Windows 11；WSL2 Ubuntu 24.04（32 vCPU、15GB RAM）。
- 探测上游与数据源：HF / hf-mirror / ModelScope 均可访问；`OpenBMB/MiniCPM` 仓库活跃（2026-12-14 仍有合并），open issues 27 个；llama.cpp 最新 Windows CUDA 构建 b13562。
- 确认模型：openbmb/MiniCPM5-2B（bf16, 5.03GB, Apache-2.0），GGUF 提供 F16 / Q8_0 / Q4_K_M；架构 42 层、16Q/2KV GQA、vocab 130560、131072 上下文 → KV cache 42KB/token (fp16)。
- 建本地仓库：`core/`（代码）与 `materials/`（资料）。
- 开始下载：CUDA 版 PyTorch（torch 2.10.0+cu128，2.87GB）、MiniCPM5-2B bf16 + GGUF（Q8_0、Q4_K_M）、llama.cpp b13562 CUDA 12.4 预编译包。

### 下载过程中的问题与处理

- 初始下载：HF 使用 Xet 通道速度约 1MB/s 且连接不稳定；GitHub Release 单连接约 380KB/s。
- 测速（2026-12-21 00:00 前后）：ModelScope 单/多连接约 4.4–4.8 MB/s（最快且稳定）；hf-mirror、
  GitHub 直连、PyTorch 官方源在并发时被压到 0.01–0.4 MB/s；总出口带宽约 4.8–6 MB/s。
- 处理 1：模型权重改从 **ModelScope** 下载（`OpenBMB/MiniCPM5-2B`、`OpenBMB/MiniCPM5-2B-GGUF`），
  按 API 给出的 SHA256 校验；已实测校验通过。
  - MiniCPM5-2B：11 个文件全部下载，`model-00000-of-00001.safetensors` 5,033,557,096 B，
    SHA256 `14fb8e7f…64402c` 校验通过（2026-12-21 00:03:57）。
- 处理 2：总带宽有限 → 下载串行化：模型 bf16 → torch wheel（CUDA 2.10.0+cu128）→ pip 依赖 →
  llama.cpp 预编译包 → GGUF（Q4_K_M、Q8_0、F16，按需）。
- 处理 3：GitHub 大文件下载在约 30 MB 后限速；后续尝试短连接/低并发重试。

## 2026-12-21 凌晨

- 00:03:57 `MiniCPM5-2B` bf16 权重（ModelScope）下载并校验完成（5,033,557,096 B）。
- 00:13:26 GGUF `Q4_K_M` 完成；00:22:40 GGUF `Q8_0` 完成（均 SHA256 校验通过）。
- llama.cpp b13562 Windows CUDA 12.4 预编译包 + cudart 12.4 下载并解压到 `work/tools/llama-b13562`；
  `llama-server --list-devices` 实测识别：`CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8187 MiB, 7106 MiB free)`。
  （中途先下 31MB 的 Vulkan 包校验 CLI 帮助，Vulkan 版保留在 `work/tools/llama-b13562-vulkan` 未用于正式数据。）
- Python 依赖：venv 中装好 transformers 5.27.1 / tokenizers 0.23.3 / accelerate 1.16.0 / matplotlib 3.11.2 等；
  CUDA 版 PyTorch 2.10.0+cu128 wheel（2,734.6 MB，NJU 镜像）安装成功，`torch.cuda.is_available()=True`。
  - 注：transformers 5.27 会自动从 HF Hub 加载 hub kernels（需要 triton/WSL 等），基线统一以 `use_kernels=False` 关闭，保持纯 PyTorch 参考路径。
- 生成 WikiText-2 冻结 prompt 集：p128/p512/p2048/p4096/p8192/p16384；评测语料 `wikitext2_test_raw.txt`
  1,285,622 字符（4358 行，datasets-server 分页获取，速率限制已用节流处理）。
- 首次基准数据：
  - llama-bench（CUDA，FA on）：Q8_0 pp512 7067 tok/s、tg128 87.7 tok/s；Q4_K_M tg128 138.7 tok/s。
  - llama-server 单流：Q8_0 p128→p4096 decode 84.5→76.8 tok/s；Q4_K_M 130.5→111.2 tok/s。
  - 批处理（Q8_0，p512/128 out，parallel 16）：并发 1→16 聚合吞吐 79→517 tok/s（约 6.4×），峰值显存 5.33GB。
  - KV cache 量化（Q8_0 权重，ctx 32768）：f16 / q8_0 已测；q8_0 KV 长上下文 decode 略慢（p8192 66.8 vs 75.5 tok/s）但显存更低（待分析脚本核对）。
- HF Transformers 基线调试（重要发现）：
  - transformers 5.x 使用 `cache=`（`past_key_values` 弃用）；修正后 p128 decode ~12.5 tok/s。
  - 诊断（torch.profiler）：HF eager 每生成 1 token 约发起 **2332 次 kernel launch**（Windows 每次 ~28µs CPU），
    CPU 发射约 65ms/step；GPU 实际计算约 23.7ms/step（bf16 GEMM 峰值实测 22.6 TFLOPS、拷贝带宽 214GB/s）。
    → 基线是 **CPU launch 开销受限**（GPU 利用率低），这也是后续 llama.cpp 融合 kernel 收益的一部分，报告中如实分析。
- 正在跑完整 HF 基线（p128/p512/p2048/p4096，warmup 2 + reps 5）。

## 2026-12-21（最终阶段）

- 01:18 首次 HF 基线完成，但 CV 10–16%（>5%）、p4096 TTFT 46 s 且峰值显存 8119 MiB；查明期间 F16 后台下载
  （CPU/IO 干扰）且 p4096 触发显存分页。→ 清理后**重跑 HF 基线 p128/p512/p2048**：decode 25.38/27.10/21.83 tok/s，
  CV 2–5%，p4096 不纳入 HF（保留说明）。
- HF 调试发现：transformers 5.x 用 `cache=` 取代 `past_key_values`；`use_kernels=False` 关闭 hub kernels（liger 需 triton）。
- 补做 GPU 微基准（GEMM 21.83 TFLOPS、拷贝 204.2 GB/s、GEMV 240.5 GB/s）与 HF 发射剖析
  （每 decode step 约 2332 次 kernel launch；未剖析 step 47.8 ms）。
- 补做 llama-bench KV 量化（q8_0/q4_0）、FA 开关对照（Q8_0，ctx 8192：p2048/p4096 TTFT 1.55×/1.92×）。
- PPL 口径排查：发现 HF 侧原为全窗计分（13.29）而 llama-perplexity 只对窗口后半段计分；核实语料 CRLF 不是原因
  （改为 LF-only 写入脚本）；将 HF PPL 改为与 llama-perplexity 完全一致（后半窗 1023 token + 首 token 替换为 BOS），
  重跑：HF bf16 11.4382；Q8_0 11.3669；Q4_K_M 11.8809；KV q8_0 11.3671；KV q4_0 11.5469。
- 06:43 F16 GGUF 下载完成（SHA256 校验通过）。补跑 F16：llama-bench tg128 50.10 tok/s（≈252.5 GB/s，98.6% 标称带宽）；
  server 单流 p128..p4096 decode 48.34/48.26/47.30/46.01，TTFT 34.3/76.6/324.1/719.4 ms，Δpeak 4740–4819 MiB；
  PPL 11.3578。
- 创建 GitHub 仓库（gh 设备码登录 sooyu12）：umbrella fork sooyu12/MiniCPM、核心仓库 minicpm5-2b-inference-opt、
  资料仓库 minicpm5-2b-experiment-materials（均 public）；提交作者邮箱改为 GitHub noreply。
- 上游 PR：OpenBMB/MiniCPM #406（docs: consumer-GPU tips for FlashAttention, KV-cache quantization and batching）OPEN。
- 报告：report/报告.tex（ctexart，按老师模板格式）经 xelatex 编译为 17 页 PDF，逐页检查并修复 Overfull；
  report/答题框.md 为学习通答题框提交文本。
- analyze.py 重写：主图仅含主配置、新增 KV 量化图与 FA 图、PPL 图、带宽利用率图、系统结构图；21 项单元测试通过。
- 交付前审计：重新跑 pytest（21 passed）与 analyze/图脚本（重复运行无 diff）；写脚本从 raw JSON 重算 40+ 个关键数字并与
  README/答题框/TeX/PDF 逐一核对（全部一致）；PDF 文本扫描无占位符、无本机路径；统一修正 KV q4_0 的 p16384 显存数字为
  2849 MiB（相对 f16 省 972 MiB，原表误用了 2889/932）；报告与答题框改写为第一人称的叙述口吻并补充真实过程
  （HF 基线因后台下载干扰重跑、PPL 口径排查、F16 下载中断重试等）。
- 报告改版：按课程 `course-report` skill 重排（front matter + 管道表 + 图题），生成 cover → 目录 → 摘要 → 正文
  （18 页，罗马/阿拉伯页码；表 1–14、图 1–9 自动编号）；语言改为平实书面叙述，AI 使用说明精简为一段；
  答题框同步更新。
- 按要求微调封面与页眉：封面只保留课程名、题目、姓名、学号（去掉题目编号与写作日期）；页眉文字与横线去掉，
  页脚页码保留；用 skill 的本地副本修改 build_report.py（支持省略 date）与模板（headrulewidth=0）后重新生成 18 页 PDF。
