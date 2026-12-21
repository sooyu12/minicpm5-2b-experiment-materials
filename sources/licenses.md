# 来源、版本与许可（licenses）

记录本项目使用（或考虑使用）的全部模型、数据、代码与工具的出处、版本和许可。
日期：2026-12-20（北京时间）。

## 1. 模型权重

| 资源 | 出处 | 版本 / revision | 许可 | 备注 |
|---|---|---|---|---|
| MiniCPM5-2B（bf16 safetensors） | https://huggingface.co/openbmb/MiniCPM5-2B | `d51d4c66ed6602a87bb6db31e61f0517e04cac22`（main） | Apache-2.0 | 2,516,756,480 参数；单文件 `model-00000-of-00001.safetensors` 5,033,557,096 字节 |
| MiniCPM5-2B GGUF（Q8_0 / Q4_K_M） | https://huggingface.co/openbmb/MiniCPM5-2B-GGUF | `8ad02b786ab81e33d465e1c80562640c55ab2877`（main） | Apache-2.0 | Q8_0 2,679,710,688 字节；Q4_K_M 1,561,318,368 字节；F16 5,039,006,688 字节 |
| 上游项目代码 | https://github.com/OpenBMB/MiniCPM | main（2026-12-14 仍有提交） | Apache-2.0 | 课程要求的上游原始仓库（fork 来源） |

引用方式（模型卡）：

```
@article{minicpm4,
  title={Minicpm4: Ultra-efficient llms on end devices},
  author={MiniCPM Team},
  journal={arXiv preprint arXiv:2506.07900},
  year={2025}
}
```

## 2. 推理引擎与运行时

| 组件 | 出处 | 版本 | 许可 |
|---|---|---|---|
| llama.cpp | https://github.com/ggml-org/llama.cpp | build `b13562`（2026-12-21），Windows CUDA 12.4 x64 预编译包 (`llama-b13562-bin-win-cuda-12.4-x64.zip`) + CUDA runtime (`cudart-llama-bin-win-cuda-12.4-x64.zip`) | MIT |
| NVIDIA CUDA runtime | 随 llama.cpp cudart 包分发 | 12.4 | NVIDIA CUDA Toolkit License（允许随应用再分发运行时） |
| PyTorch | https://pytorch.org | 2.10.0+cu128（CUDA 12.8 runtime wheel） | BSD-3-Clause |
| Transformers | https://github.com/huggingface/transformers | 待填（pip 安装后记录） | Apache-2.0 |
| Python | https://www.python.org | 3.12.4 | PSF License |

## 3. 评测数据

| 数据 | 出处 | 版本 / revision | 许可 | 用途 |
|---|---|---|---|---|
| WikiText-2（`wikitext-2-raw-v1`，test split） | https://huggingface.co/datasets/Salesforce/wikitext | `b08601e04326c79dfdd32d625aee71d232d685c3` | CC BY-SA 3.0 / GFDL | 固定 prompt 文本来源；困惑度（PPL）评测 |
| MMLU（如使用，取固定小子集） | https://huggingface.co/datasets/cais/mmlu | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | 量化前后下游准确率验证（可选） |

- WikiText-2 参考：Merity, Xiong, Bradbury, Socher, "Pointer Sentinel Mixture Models", ICLR 2017（数据来源为 Wikipedia，按 CC BY-SA 3.0 授权）。
- 本项目不对 WikiText-2 原文做再分发以外的改动；仅在实验配置与原始日志中记录 prompt 片段哈希。若在资料仓库中保存原始文本，将附上上述许可说明。

## 4. Python 依赖（精确版本以 `core/requirements.txt` 为准）

| 包 | 许可 |
|---|---|
| accelerate | Apache-2.0 |
| datasets | Apache-2.0 |
| huggingface_hub | Apache-2.0 |
| matplotlib | PSF-based (Matplotlib License) |
| numpy | BSD-3-Clause |
| pandas | BSD-3-Clause |
| psutil | BSD-3-Clause |
| pynvml / nvidia-ml-py | BSD-3-Clause |
| pytest | MIT |
| requests | Apache-2.0 |
| scipy | BSD-3-Clause |
| tokenizers | Apache-2.0 |
| tqdm | MPL-2.0 / MIT |

## 5. 本课程项目的代码与文档

- 核心仓库与资料仓库中的原创代码、脚本、文档：Apache-2.0（见核心仓库 `LICENSE`、`NOTICE`）。
