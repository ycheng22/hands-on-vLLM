# TurboServe-8G: Technical Report

> **Author**: ycheng22
> **Hardware**: RTX 2060 Super 8 GB (primary) · Kaggle T4 / 2× T4 (quantization, reference, scaling)
> **Models**: Qwen3-1.7B (FP16) · Qwen3-4B (quantized)
> **Status**: MS0–MS1 done. All results below are `TBD` until measured; every number will cite a `run_id`.

The report follows the [blog series](./blog/outline.md). Each chapter collects its [experiment notes](./experiments/README.md).

**Question:** How much real traffic can one 8 GB consumer GPU serve under production SLOs, and what does each vLLM feature buy?

```mermaid
flowchart LR
    A["1 · Why vLLM"] --> B["2 · Tuning the engine"] --> C["3 · 4B in 8 GB"] --> D["4 · Benchmark → service"] --> E["5 · Scaling out"]
```

---

## 1. Why vLLM? (B1, B2, M1)

```mermaid
flowchart LR
    subgraph VRAM["RTX 2060 Super · 8 GB"]
        W["Weights<br/>3.22 GB (1.7B FP16)"]
        G["CUDA graphs /<br/>activations"]
        K["Paged KV cache<br/>2.81 GB · 1,641 blocks"]
        R["Reserved<br/>(1 − gpu-mem-util)"]
    end
```

*Startup numbers from MS1 smoke run (`results/m1_startup_1_7b.json`, gpu-memory-utilization 0.80).*

- Naive vs vLLM throughput: `TBD`
- KV capacity vs `gpu-memory-utilization` × `max-model-len`: `TBD`

## 2. Tuning the Engine (E2.1–E2.5, E2.7–E2.9)

| Setting | Gain | Cost | Note |
|---------|------|------|------|
| `max-num-seqs` + overload (E2.1) | TBD | TBD | preemption |
| Prefix caching (E2.2) | TBD | TBD | |
| Chunked prefill / batched tokens (E2.3) | TBD | TBD | V1 default on |
| CUDA graphs vs eager (E2.4) | TBD | TBD | incl. startup time |
| Structured outputs (E2.5) | TBD | TBD | |
| Speculative decoding, n-gram (E2.7) | TBD | TBD | |
| Offline batch vs server (E2.8) | TBD | TBD | |
| Multi-LoRA (E2.9, optional) | TBD | TBD | |

## 3. Fitting 4B into 8 GB (Q0–Q3, S1)

| Variant | Weight memory | KV capacity | Field F1 | Recovery vs Q0 |
|---------|---------------|-------------|----------|----------------|
| Q0 FP16 (Kaggle T4) | TBD | — | TBD | 100% |
| Q1 W4A16 GPTQ | TBD | TBD | TBD | TBD (target ≥ 95%) |
| Q2 W8A8 INT8 | TBD | TBD | TBD | TBD |

## 4. From Benchmark to Service (L1, G1, `/extract`)

- Max sustainable rate at SLO: `TBD`
- Service architecture, Grafana dashboard, CI gate: `TBD`

## 5. Scaling Out (C1, C3)

| Setup | Max rate at SLO | Notes |
|-------|-----------------|-------|
| 2060 Super 8 GB | TBD | |
| Kaggle T4 16 GB | TBD | |
| Kaggle 2× T4, TP=2 | TBD | |

## 6. Lessons & Limitations

`TBD`
