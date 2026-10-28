# TurboServe-8G: Technical Report

> **Author**: Antigravity AI & Engineering Team  
> **Target Hardware**: NVIDIA GeForce RTX 2060 Super (8 GB GDDR6, Turing Architecture)  
> **Baseline Models**: Qwen/Qwen3-1.7B (FP16 baseline), Qwen/Qwen3-4B (Target quantized model)  
> **Status**: In Progress (Milestone MS0 Completed)

---

## Executive Summary

TurboServe-8G is an engineering investigation into running low-latency, SLO-driven large language model serving on an 8 GB consumer GPU under strict memory and throughput constraints.

Through a rigorous 19-experiment evaluation suite across 5 phases, the project explores the trade-offs between:
- Memory utilization (`gpu-memory-utilization`, context window, KV cache block size)
- Engine concurrency and scheduling (`max-num-seqs`, chunked prefill, prefix caching)
- Quantization accuracy vs. goodput (FP16 baseline vs. W4A16 GPTQ, W8A8 INT8, AWQ)
- Production serving resilience and automated performance gates

---

## 1. System Architecture & Memory Model

```
+--------------------------------------------------------------+
|                    NVIDIA RTX 2060 Super                     |
|                 8,192 MB GDDR6 (PCIe 3.0 x16)                |
+--------------------------------------------------------------+
|  Model Weights   |  CUDA Graphs  |     Activation Buffer     |
|   (e.g. ~3.4 GB  |   (~1-1.5 GB  |         (~500 MB)         |
|     for 1.7B)    |   if enabled) |                           |
+------------------+---------------+---------------------------+
|               Remaining VRAM -> Paged KV Cache               |
|            (Determines Maximum Concurrent Sequences)         |
+--------------------------------------------------------------+
```

---

## 2. Phase 1: Baselines & Memory Envelope

- **B1 (Naive Transformers)**: Unbatched Hugging Face baseline server.
- **B2 (vLLM Defaults)**: Default PagedAttention engine throughput and latency.
- **M1 (KV Memory Sweep)**: Matrix of `gpu-memory-utilization` × `max-model-len`.

*(Results to be populated in MS4)*

---

## 3. Phase 2: Serving Feature Ablations

- **E2.1**: Concurrency limit (`max-num-seqs`) sweep.
- **E2.2**: Automatic Prefix Caching (APC) effectiveness.
- **E2.3**: Chunked prefill on mixed conversational/long-context traffic.
- **E2.4**: CUDA graphs latency vs. VRAM overhead.
- **E2.5**: JSON schema structured output latency overhead and validity.
- **E2.6**: CPU offload bandwidth bottleneck analysis.

*(Results to be populated in MS4)*

---

## 4. Phase 3: Quantization & Accuracy Preservation

- **Q0**: Reference FP16/BF16 score on Cloud GPU.
- **Q1**: W4A16 GPTQ serving on 2060 Super with recovery target ≥ 95%.
- **Q2**: W8A8 INT8 (SmoothQuant + GPTQ) comparison.
- **Q3 & Q4**: AWQ algorithm and RTN naive baseline.

*(Results to be populated in MS5)*

---

## 5. Phase 4: Production Capacity & Cost Analysis

- **L1**: Maximum sustainable goodput under strict SLOs on RTX 2060 Super.
- **C1 & C2**: Cloud hardware cost comparisons (T4 16GB, L4/H100 FP8).

*(Results to be populated in MS6)*

---

## 6. Phase 5: Production Service & CI Performance Gate

- Real-time `/extract` endpoint with Prometheus metrics and Grafana dashboards.
- **G1**: Automated regression gate preventing latency or accuracy regressions.

*(Results to be populated in MS6)*
