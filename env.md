# 实验环境记录（env）

探测日期：2026-12-20（北京时间 UTC+8）。所有值均为本机实测。

## 硬件

| 项目 | 实测值 |
|---|---|
| 型号 | 联想笔记本电脑（Windows 11 家庭中文版，版本 10.0.26300，x64） |
| CPU | Intel Core i9-14900HX（8 P-core + 16 E-core，24 核 32 线程，L3 36MB） |
| 内存 | 32 GB（探测时可用约 20.6 GB） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 显存，驱动 617.71（CUDA UMD 13.4） |
| 磁盘 | D 盘剩余约 433 GB（实验目录与模型均放 D 盘） |
| WSL2 | Ubuntu 24.04.5 LTS，内核 6.18.33.2-microsoft-standard-WSL2，32 vCPU / 15GB RAM，可识别 4060 GPU |

## 软件与工具链

| 项目 | 版本 / 状态 |
|---|---|
| Python（全局） | 3.12.4（D:\Lenovo\python3\python.exe） |
| 项目虚拟环境 | `work\venv`（Python 3.12.4，pip 26.3.1，独立于全局环境） |
| git | 2.50.1.windows.1 |
| gh CLI | 未安装 |
| pandoc | 已安装（pandoc 3.9，来自旧实验 env.local.md） |
| XeLaTeX | TeX Live 2025，course-report 环境就绪（旧实验 env.local.md 实测） |
| GitHub 账号状态 | 待用户找回/注册 |

## 模型与数据

| 资源 | 位置 / 版本 | 大小 | 许可 |
|---|---|---|---|
| MiniCPM5-2B bf16 | openbmb/MiniCPM5-2B @ d51d4c66… | 5,033,557,096 B | Apache-2.0 |
| MiniCPM5-2B GGUF Q8_0 | openbmb/MiniCPM5-2B-GGUF @ 8ad02b78… | 2,679,710,688 B | Apache-2.0 |
| MiniCPM5-2B GGUF Q4_K_M | 同上 | 1,561,318,368 B | Apache-2.0 |
| MiniCPM5-2B GGUF F16 | 同上（按需） | 5,039,006,688 B | Apache-2.0 |
| llama.cpp | b13562，win-cuda-12.4-x64 | ~407 MB + cudart 391 MB | MIT |

（下载/安装完成后补充最终校验值与实际软件版本。）
