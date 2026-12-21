# 实验环境记录（env）

探测/实验日期：2026-12-20 ～ 2026-12-21（北京时间 UTC+8）。所有值均为本机实测。

## 硬件

| 项目 | 实测值 |
|---|---|
| 型号 | 联想笔记本电脑（Windows 11 家庭中文版，版本 10.0.26300，x64） |
| CPU | Intel Core i9-14900HX（8 P-core + 16 E-core，24 核 32 线程，L3 36 MB） |
| 内存 | 32 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8 GB（8187 MiB），驱动 617.71（CUDA UMD 13.4） |
| 磁盘 | 模型与工作目录在 D 盘（433 GB 空闲） |
| WSL2 | Ubuntu 24.04.5 LTS（WSL2，内核 6.18.33.2），32 vCPU / 15 GB RAM，可识别 4060（未用于主实验） |

## 软件与工具链（最终实测）

| 项目 | 版本 / 状态 |
|---|---|
| Python（全局） | 3.12.4（D:\Lenovo\python3\python.exe） |
| 项目虚拟环境 | `work\venv`（Python 3.12.4，pip 26.3.1，独立于全局环境） |
| 基线框架 | torch 2.10.0+cu128（CUDA 12.8 运行时，wheel 2,734.6 MB）；transformers 5.27.1；accelerate 1.16.0；tokenizers 0.23.3；safetensors 0.8.0；huggingface_hub 2.8.0 |
| 分析/测试 | matplotlib 3.11.2；numpy 2.5.5；pytest 9.2.0（21 项通过）；requests 2.34.2；pynvml 13.0.1 / nvidia-ml-py 13.620.70 |
| 推理引擎 | llama.cpp build b13562（1.2.0-dev，commit d0a75b31，Clang 22.1.8 构建），Windows CUDA 12.4 x64 预编译 + cudart 12.4（cublasLt64_12.dll 451.6 MB、cublas64_12.dll 95.4 MB、cudart64_12.dll 0.5 MB） |
| GitHub CLI | gh 2.108.0（设备码登录 sooyu12） |
| LaTeX | XeTeX 3.141592653（TeX Live 2026）；ctexart 排版，17 页报告 PDF |
| git | 2.50.1.windows.1；仓库提交身份：蒲思宇 <371781447+sooyu12@users.noreply.github.com> |

GPU 基础性能（`10_gpu_microbench.py` 实测）：bf16 GEMM（4096³）21.83 TFLOPS；512 MiB 显存拷贝
204.2 GB/s（读+写）；512 MiB 矩阵 bf16 GEMV（权重读）240.5 GB/s。

## 模型与数据（下载后均核对 SHA256）

| 资源 | 位置 / 版本 | 大小 | SHA256（前 16 位） | 许可 |
|---|---|---|---|---|
| MiniCPM5-2B bf16 | openbmb/MiniCPM5-2B @ d51d4c66… | 5,033,557,096 B | 14fb8e7f0a18d53d | Apache-2.0 |
| GGUF Q8_0 | openbmb/MiniCPM5-2B-GGUF @ 8ad02b78… | 2,679,710,688 B | c5415f8989bf88a8 | Apache-2.0 |
| GGUF Q4_K_M | 同上 | 1,561,318,368 B | ec2d5801640099e9 | Apache-2.0 |
| GGUF F16 | 同上 | 5,039,006,688 B | 0ffba3682a853295 | Apache-2.0 |
| WikiText-2 raw test | Salesforce/wikitext @ b08601e0…（LF-only 语料 1,287,656 B） | 285,116 tokens | 语料 bbf94c53a05abe9e | CC BY-SA 3.0 / GFDL |

## 下载记录（要点）

- 模型权重经 ModelScope 下载（HF 直连/Xet 与 hf-mirror 实测较慢），按 API 给出的 SHA256 校验。
- llama.cpp 预编译包从 GitHub Release b13562 下载（CUDA 主包 407.6 MB + cudart 391.4 MB）。
- torch cu128 wheel 从 NJU 镜像下载（2,734.6 MB，zip 校验通过，`torch.cuda.is_available()=True`）。
- 详细过程与故障处理见 `logs/PROGRESS.md`。
