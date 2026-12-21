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
- 处理：测试镜像速度（hf-mirror / ModelScope / GitHub 代理），优先切换快速镜像并校验哈希。
