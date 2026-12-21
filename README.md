# 资料仓库：MiniCPM5-2B 推理优化（课程项目）

本仓库是《计算机组成与体系结构》课程项目的**资料仓库**（文档 / 资料 / 日志 / 原始数据）。

- 核心仓库（代码、基准测试脚本、测试、结果汇总）：见课程项目提交信息中的「核心仓库」链接。
- 上游原始仓库（fork 来源）：https://github.com/OpenBMB/MiniCPM

## 目录结构

```
docs/        要求整理、选题分析、实验记录与说明
sources/     模型/数据/工具的来源、版本、许可与引用信息
results/raw/ 每次实验的原始结果 JSON（由核心仓库脚本生成）
logs/        实验过程日志（PROGRESS.md）与命令输出
figures/     报告用图（由核心仓库分析脚本从 raw 数据生成）
```

## 数据与模型来源（摘要）

| 资源 | 来源 | 版本 / commit | 许可 |
|---|---|---|---|
| MiniCPM5-2B 权重 | https://huggingface.co/openbmb/MiniCPM5-2B | `d51d4c66ed6602a87bb6db31e61f0517e04cac22` | Apache-2.0 |
| MiniCPM5-2B GGUF | https://huggingface.co/openbmb/MiniCPM5-2B-GGUF | `8ad02b786ab81e33d465e1c80562640c55ab2877` | Apache-2.0 |
| WikiText-2 评测数据 | https://huggingface.co/datasets/Salesforce/wikitext | 详见 `sources/licenses.md` | 详见 `sources/licenses.md` |
| llama.cpp | https://github.com/ggml-org/llama.cpp | build `b13562` (prebuilt win-cuda-12.4-x64) | MIT |

详细出处、许可与引用见 `sources/licenses.md` 与 `sources/references.md`。
