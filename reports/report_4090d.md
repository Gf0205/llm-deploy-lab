# `llm-deploy-lab` 单卡 RTX 4090 D (48GB) 实验复盘报告

## 1. 实验环境与统一基线

- **硬件平台**：AutoDL 单卡 NVIDIA RTX 4090 D（48GB GDDR6X，理论显存带宽 `1008 GB/s`）
- **推理引擎**：`vLLM 0.20.0`（V1 Engine，默认开启分段/全量 CUDA Graph 内存剖析）
- **统一压测口径**：`bench/bench_sse.py`（异步 SSE、过滤首个空 `role` chunk、独立 Warmup、`ignore_eos=true`），三类标准负载 `W1_chat_short`（256/256）、`W2_rag_long`（4096/256）、`W3_shared_prefix`（2048 共享前缀 + 256 Query / 256），并发梯度 `1 / 4 / 16`，每档 `32` 请求。
- **全量原始数据表**：见 [summary_4090d.md](summary_4090d.md)（共 8 组实验、72 条汇总数据，`fail_rate` 全部 `0.0%`）。

---

## 2. 核心工程结论

### 结论一：7B BF16 Prefix Caching 收益显著，并完成“跨并发固定种子泄漏”审计

在 `W3_shared_prefix`（`conc=16`）下，开启 Prefix Caching 带来决定性收益：

| 配置 | 吞吐 (tok/s) | TTFT P95 (ms) | TPOT P95 (ms) | E2E P50 (ms) | Peak VRAM (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `l4_7b_bf16_base`（全关） | 469.28 | 4124.35 | 31.56 | 8629.94 | 45122 |
| `l4_7b_bf16_prefix`（仅开 Prefix） | **873.69 (+86.2%)** | **334.43 (-91.9%)** | **17.30 (-45.2%)** | **4653.20 (-46.1%)** | 44274 |
| `l4_7b_bf16_chunked`（仅开 Chunked） | 465.86 (-0.7%) | 4101.70 (-0.5%) | 31.56 (0.0%) | 8611.15 (-0.2%) | 43658 |

![7B Prefix Caching vs Chunked Prefill](charts/01_7b_prefix_caching.svg)

- **Chunked Prefill 观测边界**：`vLLM 0.20.0` (V1) 默认强依赖 Chunked Prefill，且在同步齐发流量下 `chunked` 与 `base` 吞吐和 P95 差异微小（仅 `W2/W3` TTFT P50 降低）。
- **数据审计与修复**：审计 `W1`/`W2` 发现，旧版压测脚本在同进程连续跑 `c=1 → 4 → 16` 时复用了相同的固定种子 prompt，导致开启 Prefix Caching 后 `W1`/`W2` 在 `c=4/16` 命中了 `c=1` 残留 KV Cache（`W2 c=4` TTFT 异常低至 `132ms`）。**`W3` 共享前缀结论完全有效**，而该 Bug 已在 `bench/bench_sse.py` 中通过向唯一 Query 种子混入 `conc` 与 `warmup` 标识彻底修复。

---

### 结论二：`awq` vs `awq_marlin` 10x 内核回退排障

| 配置 | 内核路径 | W1 c=1 (tok/s) | W1 c=1 TPOT | W1 c=16 (tok/s) | 有效显存带宽占比 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `l4_14b_awq` | 旧版 AWQ 慢核（跳过 Marlin） | 9.20 | 108.47 ms | 136.62 | ~9.2% |
| `l4_14b_awq_marlin` | **Marlin W4A16 融合核** | **92.32 (10.0x)** | **10.56 ms** | **1236.86 (9.1x)** | **~94.6%** |

- **工程规范固化**：在 vLLM 中显式传 `--quantization awq` 会强制回退至非融合慢核，单组耗时飙升至 63 分钟；所有 AWQ 配置现已强制改为 `quantization: awq_marlin`（或留空让 vLLM 自动选 Marlin）。

---

### 结论三：14B 量化 Roofline 拐点（AWQ-Marlin W4A16 vs FP8-dynamic W8A8）

| 指标 | `14b_awq_marlin`（权重 9.38G / KV 30.86G） | `14b_fp8`（权重 15.39G / KV 24.64G） | 胜出方与机制 |
| :--- | ---: | ---: | :--- |
| **Decode 单并发** (`W1 c=1`) | **92.32 tok/s** (TPOT `10.56ms`) | 49.95 tok/s (TPOT `19.77ms`) | **AWQ-Marlin 1.85x**（Memory-bound，4-bit 权重读取量近乎减半） |
| **Decode 高并发** (`W1 c=16`) | **1236.86 tok/s** | 721.86 tok/s | **AWQ-Marlin 1.71x** |
| **冷启动 Prefill** (`W2 c=1` TTFT P50) | 886.43 ms | **598.32 ms** | **FP8 1.48x**（Compute-bound，Ada 原生 FP8 Tensor Core 算力翻倍，无反量化开销） |
| **长文本高并发** (`W2 c=16`) | **605.39 tok/s** (TTFT P95 `482ms`) | 223.67 tok/s (TTFT P95 `8962ms`) | **AWQ-Marlin 2.71x**（多出 6.2 GiB KV Pool，避免淘汰排队） |

![14B Roofline AWQ-Marlin vs FP8](charts/02_14b_roofline_awq_vs_fp8.svg)

- **选型建议**：4090 D 这类显存带宽受限卡上，**常规对话/高并发 RAG 优先选 AWQ-Marlin**；仅当业务以**超长 Prompt 一次性 Prefill / 极短输出（如摘要、分类、重排）**为主时，原生 FP8 Tensor Core 才具备延迟优势。

---

### 结论四：32B-AWQ 高并发长文本下，`kv_dtype=fp8` 消除抢占雪崩并实现 5.3x 吞吐恢复

在 `max_model_len=5120` 的 48GB 4090 D 上，将 32B-AWQ-Marlin 的 KV Cache 精度从 `auto`（BF16）切换为 `fp8`，单卡 KV 容量从 **`89,600 tokens`** 翻倍至 **`177,232 tokens`（+97.8%）**：

| 负载与并发 | `32b_kv_auto` (89.6k KV 池) | `32b_kv_fp8` (177.2k KV 池) | 相对变化 |
| :--- | ---: | ---: | ---: |
| `W1_chat_short c=16` 吞吐 | 660.87 tok/s | **692.58 tok/s** | **+4.8%** |
| `W3_shared_prefix c=16` 吞吐 / TPOT P50 | 537.64 tok/s / 28.26 ms | **619.64 tok/s / 24.58 ms** | **+15.2% / -13.0%** |
| `W2_rag_long c=4` 吞吐 / TTFT P95 | 69.46 tok/s / 7010.12 ms | **169.24 tok/s / 185.27 ms** | **+143.7% / -97.4%** |
| **`W2_rag_long c=16` 吞吐** | 93.04 tok/s | **492.85 tok/s** | **+429.7% (5.30x)** |
| **`W2_rag_long c=16` TTFT P95 / TPOT P95** | 32609.80 ms / 156.83 ms | **562.62 ms / 30.92 ms** | **-98.3% / -80.3%** |

![32B KV Auto vs KV FP8](charts/03_32b_kv_auto_vs_fp8.svg)

- **机制解释**：32B 在 `kv_auto` 下 16 条 4.3k 序列需 ~69k tokens，叠加 Prefix Cache 驻留与分段调度极易打满 89.6k KV 池并触发高频 Preemption/重算，导致 TTFT P95 飙升至 32.6s；开启 `kv_dtype=fp8` 后不仅彻底消除抢占，Decode 阶段 KV 读取带宽也同步减半（使 `W3 c=16` 额外提速 15.2%）。

---

## 3. `vram_calc.py` 实测校准结果

基于 5 组不同参数量与精度组合的 `vLLM 0.20.0` 真实日志，已将 `bench/vram_calc.py` 的 CUDA Graph 系数与 V1 运行时固定开销（`runtime=1.45G`, `act>=0.55G`）完成校准，**全系列权重与可用 KV 池预测误差均控制在 `±0.30 GiB`（<1.4%）以内**：

| 模型与精度 | 权重（预测 vs 实测） | CUDA Graph（预测 vs 实测） | 可用 KV 池（预测 vs 实测） | KV 池误差 |
| :--- | :---: | :---: | :---: | ---: |
| 7B BF16 | 14.19 vs 14.25 GiB | 0.54 vs 0.55 GiB | 26.46 vs 26.69 GiB | -0.23 GiB |
| 14B FP8 | 15.45 vs 15.39 GiB | 0.82 vs 0.78 GiB | 24.93 vs 24.64 GiB | +0.29 GiB |
| 14B AWQ-Marlin | 9.30 vs 9.38 GiB | 0.82 vs 0.79 GiB | 31.08 vs 30.86 GiB | +0.22 GiB |
| 32B AWQ (`kv_auto`) | 18.01 vs 18.14 GiB | 1.05 vs 1.00 GiB | 22.14 vs 21.88 GiB | +0.26 GiB |
| 32B AWQ (`kv_fp8`) | 18.01 vs 18.14 GiB | 1.25 vs 1.24 GiB | 21.94 vs 21.64 GiB | +0.30 GiB |

![VRAM Estimator Calibration](charts/04_vram_calibration.svg)
