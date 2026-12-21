# 资料仓库：MiniCPM5-2B 推理优化（课程项目）

本仓库是《计算机组成与体系结构》课程项目的**资料仓库**（文档 / 资料 / 日志 / 原始数据 / 报告）。

- 核心仓库（代码、基准测试框架、测试、结果汇总）：https://github.com/sooyu12/minicpm5-2b-inference-opt
- 上游原始仓库（fork 来源）：https://github.com/OpenBMB/MiniCPM （fork：https://github.com/sooyu12/MiniCPM）
- 向上游 PR：https://github.com/OpenBMB/MiniCPM/pull/406

## 目录结构

```
docs/          要求整理、选题分析、实验设计、AI 使用记录
sources/       模型/数据/工具的来源、版本、许可与引用；third_party/ 存许可证原文
results/raw/   每次实验的原始结果 JSON（由核心仓库脚本生成；含 meta/runs/summary/failures）
results/summary.md  汇总表（核心仓库 analyze.py 的副本）
env.md         本机硬件/软件/模型版本与 SHA256 记录
logs/PROGRESS.md  实验过程日志（每一步做了什么、发现、问题与处理）
figures/       报告用图（与核心仓库 results/figures 同步）
report/        最终报告：report.md（course-report 排版源文件）、报告.pdf、答题框.md（学习通提交文本）
```

## 数据与模型来源（摘要）

| 资源 | 来源 | 版本 / commit | 许可 |
|---|---|---|---|
| MiniCPM5-2B 权重 | https://huggingface.co/openbmb/MiniCPM5-2B | `d51d4c66ed6602a87bb6db31e61f0517e04cac22` | Apache-2.0 |
| MiniCPM5-2B GGUF | https://huggingface.co/openbmb/MiniCPM5-2B-GGUF | `8ad02b786ab81e33d465e1c80562640c55ab2877` | Apache-2.0 |
| WikiText-2 评测数据 | https://huggingface.co/datasets/Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` | CC BY-SA 3.0 / GFDL |
| llama.cpp | https://github.com/ggml-org/llama.cpp | build `b13562`（win-cuda-12.4-x64 预编译） | MIT |

详细出处、许可与引用见 `sources/licenses.md` 与 `sources/references.md`。

## 关键结果速览

- 单流 decode（tok/s）：HF bf16 25.4 / 27.1 / 21.8（p128/512/2048）；llama.cpp F16 48.3 / 48.3 / 47.3；
  Q8_0 83.7 / 84.6 / 81.0（3.12–3.71×）；Q4_K_M 130.4 / 128.8 / 121.3（4.75–5.56×）。
- PPL（WikiText-2，与 llama-perplexity 同口径）：HF bf16 11.4382；F16 11.3578；Q8_0 11.3669；
  Q4_K_M 11.8809；Q8_0 + KV q8_0 11.3671；Q8_0 + KV q4_0 11.5469。
- KV 量化（32K 池）：省 617 MiB（q8_0）/ 972 MiB（q4_0）；长上下文 decode 慢 11–18%。
- 批处理（Q8_0，--parallel 16）：并发 1→16 聚合吞吐 79.7→502.5 tok/s（6.31×）。
- FlashAttention：p4096 TTFT 1.92×；p2048 1.55×。
- Roofline：F16/Q8_0 有效带宽 95% / 88% 标称（256 GB/s）；HF 基线仅 44%，受每 token 2332 次
  kernel launch 限制。
