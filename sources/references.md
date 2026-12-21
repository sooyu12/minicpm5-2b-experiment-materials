# 参考资料（references）

课程报告与核心仓库文档中引用的公开资料（仅列有把握核实的条目）。

## 模型与推理引擎

1. OpenBMB. *MiniCPM5-2B Model Card*. Hugging Face, 2026.
   https://huggingface.co/openbmb/MiniCPM5-2B （revision `d51d4c66…`）
2. OpenBMB. *MiniCPM5-2B-GGUF*. Hugging Face, 2026.
   https://huggingface.co/openbmb/MiniCPM5-2B-GGUF （revision `8ad02b78…`）
3. OpenBMB. *MiniCPM GitHub Repository*.
   https://github.com/OpenBMB/MiniCPM
4. Gerganov, G. et al. *llama.cpp: LLM inference in C/C++* (MIT).
   https://github.com/ggml-org/llama.cpp
   （本实验使用 build `b13562`）
5. llama.cpp 文档：*llama-server*, *llama-bench*, *llama-perplexity* 使用说明
   https://github.com/ggml-org/llama.cpp/tree/master/tools
6. Hugging Face. *Transformers Documentation*.
   https://huggingface.co/docs/transformers

## 课程模型与分析

7. Williams, S., Waterman, A., Patterson, D. "Roofline: An Insightful Visual
   Performance Model for Multicore Architectures." *Communications of the ACM*,
   52(4), 65–76, 2009.
8. Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., Sanghai, S.
   "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
   Checkpoints." *EMNLP*, 2023. arXiv:2305.13245.
9. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. "FlashAttention: Fast and
   Memory-Efficient Exact Attention with IO-Awareness." *NeurIPS*, 2022.
   arXiv:2205.14135.
10. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E.,
    Zhang, H., Stoica, I. "Efficient Memory Management for Large Language Model
    Serving with PagedAttention." *SOSP*, 2023. arXiv:2309.06180.
11. Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. "LLM.int8():
    8-bit Matrix Multiplication for Transformers at Scale." *NeurIPS*, 2022.
12. Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. "GPTQ: Accurate
    Post-Training Quantization for Generative Pre-trained Transformers." *ICLR*, 2023.

## 评测数据

13. Merity, S., Xiong, C., Bradbury, J., Socher, R. "Pointer Sentinel Mixture
    Models." *ICLR*, 2017. （WikiText-2 数据集）
    https://huggingface.co/datasets/Salesforce/wikitext
14. Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., Steinhardt, J.
    "Measuring Massive Multitask Language Understanding." *ICLR*, 2021.
    https://huggingface.co/datasets/cais/mmlu （如使用）
