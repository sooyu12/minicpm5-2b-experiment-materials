# Results summary (auto-generated from materials/results/raw)

## 1. Single-stream latency / decode throughput

| config | prompt | tokens | TTFT ms | prefill tok/s | decode tok/s | vs HF bf16 | HF alloc MiB | GPU Δpeak MiB |
|---|---|---|---|---|---|---|---|---|
| HF-bfloat16 | p128 | 128 | 50.0 | 2557 | 25.38 | 1.00× | 4834 | — |
| HF-bfloat16 | p512 | 512 | 127.9 | 4002 | 27.10 | 1.00× | 4892 | — |
| HF-bfloat16 | p2048 | 2048 | 1085.8 | 1886 | 21.83 | 1.00× | 5586 | — |
| L-f16-kvf16f16-faon | p128 | 128.0 | 34.3 | 3969 | 48.34 | 1.90× | — | 4819 |
| L-f16-kvf16f16-faon | p512 | 512.0 | 76.6 | 7142 | 48.26 | 1.78× | — | 4761 |
| L-f16-kvf16f16-faon | p2048 | 2048.0 | 324.1 | 6625 | 47.30 | 2.17× | — | 4741 |
| L-f16-kvf16f16-faon | p4096 | 4096.0 | 719.4 | 5914 | 46.01 | — | — | 4740 |
| L-q8_0-kvf16f16-faon | p128 | 128.0 | 53.9 | 4628 | 83.71 | 3.30× | — | 2967 |
| L-q8_0-kvf16f16-faon | p512 | 512.0 | 89.4 | 7749 | 84.57 | 3.12× | — | 2863 |
| L-q8_0-kvf16f16-faon | p2048 | 2048.0 | 303.4 | 7080 | 80.97 | 3.71× | — | 2863 |
| L-q8_0-kvf16f16-faon | p4096 | 4096.0 | 665.1 | 6382 | 76.84 | — | — | 2863 |
| L-q4_k_m-kvf16f16-faon | p128 | 128.0 | 42.7 | 4852 | 130.39 | 5.14× | — | 1841 |
| L-q4_k_m-kvf16f16-faon | p512 | 512.0 | 88.0 | 7365 | 128.84 | 4.75× | — | 1843 |
| L-q4_k_m-kvf16f16-faon | p2048 | 2048.0 | 318.4 | 6651 | 121.28 | 5.56× | — | 1843 |
| L-q4_k_m-kvf16f16-faon | p4096 | 4096.0 | 723.9 | 5778 | 110.77 | — | — | 1843 |
| L-q8_0-kvf16-ctx32k | p512 | 512.0 | 93.6 | 7775 | 84.70 | 3.13× | — | 3813 |
| L-q8_0-kvf16-ctx32k | p2048 | 2048.0 | 295.5 | 7421 | 81.05 | 3.71× | — | 3795 |
| L-q8_0-kvf16-ctx32k | p8192 | 8192.0 | 1581.2 | 5284 | 75.51 | — | — | 3795 |
| L-q8_0-kvf16-ctx32k | p16384 | 16384.0 | 4143.7 | 3992 | 66.31 | — | — | 3821 |
| L-q8_0-kvf16-faoff | p512 | 512.0 | 91.0 | 6646 | 81.64 | 3.01× | — | 3035 |
| L-q8_0-kvf16-faoff | p2048 | 2048.0 | 470.8 | 4493 | 76.51 | 3.50× | — | 3059 |
| L-q8_0-kvf16-faoff | p4096 | 4096.0 | 1280.2 | 3256 | 72.75 | — | — | 3091 |
| L-q8_0-kvq4_0-ctx32k | p512 | 512.0 | 85.6 | 7167 | 80.89 | 2.98× | — | 2887 |
| L-q8_0-kvq4_0-ctx32k | p2048 | 2048.0 | 314.6 | 6948 | 77.45 | 3.55× | — | 2849 |
| L-q8_0-kvq4_0-ctx32k | p8192 | 8192.0 | 1666.5 | 4939 | 65.37 | — | — | 2889 |
| L-q8_0-kvq4_0-ctx32k | p16384 | 16384.0 | 4227.6 | 3914 | 54.22 | — | — | 2849 |
| L-q8_0-kvq8_0-ctx32k | p512 | 512.0 | 75.2 | 7351 | 82.39 | 3.04× | — | 3191 |
| L-q8_0-kvq8_0-ctx32k | p2048 | 2048.0 | 334.5 | 6501 | 77.90 | 3.57× | — | 3191 |
| L-q8_0-kvq8_0-ctx32k | p8192 | 8192.0 | 1693.6 | 4983 | 66.79 | — | — | 3191 |
| L-q8_0-kvq8_0-ctx32k | p16384 | 16384.0 | 4279.9 | 3872 | 55.99 | — | — | 3204 |

## 2. Batched serving throughput

| config | concurrency | aggregate tok/s | [min,max] | per-req TTFT ms | per-req E2E ms | peak GPU MiB |
|---|---|---|---|---|---|---|
| batch-q8_0-kvf16f16-faon | 1 | 79.7 | [78.2, 79.9] | 81.4 | 1605.6 | 5320 |
| batch-q8_0-kvf16f16-faon | 2 | 144.3 | [143.3, 144.5] | 116.8 | 1765.3 | 5320 |
| batch-q8_0-kvf16f16-faon | 4 | 242.6 | [242.1, 247.6] | 285.8 | 2101.4 | 5332 |
| batch-q8_0-kvf16f16-faon | 8 | 384.8 | [377.8, 385.0] | 495.9 | 2637.2 | 5334 |
| batch-q8_0-kvf16f16-faon | 16 | 502.5 | [498.2, 517.3] | 1105.2 | 4014.5 | 5336 |

## 3. Perplexity (WikiText-2 raw test; second-half scoring)

| config | PPL | backend | kv_k | kv_v | fa |
|---|---|---|---|---|---|
| HF-bf16 | 11.4382 | hf |  |  |  |
| llama-f16-kvf16f16-faon | 11.3578 | llama.cpp | f16 | f16 | on |
| llama-q4_k_m-kvf16f16-faon | 11.8809 | llama.cpp | f16 | f16 | on |
| llama-q8_0-kvf16f16-faon | 11.3669 | llama.cpp | f16 | f16 | on |
| llama-q8_0-kvq4_0q4_0-faon | 11.5469 | llama.cpp | q4_0 | q4_0 | on |
| llama-q8_0-kvq8_0q8_0-faon | 11.3671 | llama.cpp | q8_0 | q8_0 | on |

## 4. llama-bench (kernel-level prompt/gen throughput)

| config | model | test | n_prompt | n_gen | avg tok/s | stddev |
|---|---|---|---|---|---|---|
| llama-bench-faon-kvf16f16 | f16 | pp128 | 128 | 0 | 3956.04 | 421.74 |
| llama-bench-faon-kvf16f16 | f16 | pp2048 | 2048 | 0 | 5673.76 | 95.77 |
| llama-bench-faon-kvf16f16 | f16 | pp4096 | 4096 | 0 | 5520.60 | 263.37 |
| llama-bench-faon-kvf16f16 | f16 | pp512 | 512 | 0 | 6057.76 | 201.23 |
| llama-bench-faon-kvf16f16 | f16 | tg128 | 0 | 128 | 50.10 | 0.10 |
| llama-bench-faon-kvf16f16 | q4_k_m | pp128 | 128 | 0 | 5766.05 | 365.74 |
| llama-bench-faon-kvf16f16 | q4_k_m | pp2048 | 2048 | 0 | 5956.68 | 48.88 |
| llama-bench-faon-kvf16f16 | q4_k_m | pp4096 | 4096 | 0 | 5758.31 | 284.68 |
| llama-bench-faon-kvf16f16 | q4_k_m | pp512 | 512 | 0 | 6820.67 | 251.80 |
| llama-bench-faon-kvf16f16 | q4_k_m | tg128 | 0 | 128 | 139.64 | 0.34 |
| llama-bench-faon-kvf16f16 | q8_0 | pp128 | 128 | 0 | 5422.96 | 360.60 |
| llama-bench-faon-kvf16f16 | q8_0 | pp2048 | 2048 | 0 | 6302.58 | 90.40 |
| llama-bench-faon-kvf16f16 | q8_0 | pp4096 | 4096 | 0 | 6042.36 | 279.02 |
| llama-bench-faon-kvf16f16 | q8_0 | pp512 | 512 | 0 | 7435.64 | 290.22 |
| llama-bench-faon-kvf16f16 | q8_0 | tg128 | 0 | 128 | 89.27 | 0.27 |
| llama-bench-faon-kvq4_0q4_0 | q8_0 | pp2048 | 2048 | 0 | 5945.97 | 76.24 |
| llama-bench-faon-kvq4_0q4_0 | q8_0 | pp512 | 512 | 0 | 6465.12 | 255.24 |
| llama-bench-faon-kvq4_0q4_0 | q8_0 | pp8192 | 8192 | 0 | 5315.78 | 306.03 |
| llama-bench-faon-kvq4_0q4_0 | q8_0 | tg128 | 0 | 128 | 85.60 | 0.42 |
| llama-bench-faon-kvq8_0q8_0 | q8_0 | pp2048 | 2048 | 0 | 5991.72 | 35.71 |
| llama-bench-faon-kvq8_0q8_0 | q8_0 | pp512 | 512 | 0 | 6547.94 | 105.04 |
| llama-bench-faon-kvq8_0q8_0 | q8_0 | pp8192 | 8192 | 0 | 5301.35 | 293.85 |
| llama-bench-faon-kvq8_0q8_0 | q8_0 | tg128 | 0 | 128 | 85.85 | 0.52 |

## 5. GPU microbenchmark (empirical ceilings)

| metric | value |
|---|---|
| device | NVIDIA GeForce RTX 4060 Laptop GPU |
| bf16 GEMM 4096^3 | 21.83 TFLOPS (6.30 ms, 20 iters) |
| 512 MiB copy | 204.2 GB/s read+write (5.26 ms) |
| bf16 GEMV (512 MiB matrix) | 240.5 GB/s weight-read (2.232 ms) |

## 6. HF baseline launch profile (p2048)

| metric | value |
|---|---|
| decode step wall (median) | 47.8 ms (20.9 tok/s) |
| kernel launches per decode step | 2332 |
| CPU launch time per step (profiled) | 17.4 ms |
| GPU kernels time per step (profiled) | 77.5 ms |

> Profiler adds overhead to kernel durations; use wall time and launch counts as primary evidence.
