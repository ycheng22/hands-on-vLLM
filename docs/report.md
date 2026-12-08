# TurboServe-8G: Technical Report

> **Author**: ycheng22
> **Hardware**: RTX 2060 Super 8 GB (primary) · Kaggle T4 / 2× T4 (quantization, reference, scaling)
> **Models**: Qwen3-1.7B (FP16) · Qwen3-4B (quantized)
> **Status**: MS0–MS4 measured. Remaining `TBD` cells are not yet measured; every number cites a `run_id`.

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
    subgraph VRAM["RTX 2060 Super · 8.0 GiB"]
        O["Windows desktop<br/>~1.0 GiB"]
        W["Weights 3.22 GiB<br/>+ non-torch 0.27"]
        A["Peak activations<br/>0.43 GiB (warm)"]
        K["Paged KV cache<br/>2.48 GiB = 23,168 tokens"]
        R["Unused<br/>(1 − util)"]
    end
```

*At `gpu-memory-utilization` 0.80 (`M1-u080-l4096-sync-r1`). KV per token = 2 × 28 layers × 8 KV heads × 128 dim × 2 B = 112 KiB.*

| Finding | Number | run_id |
|---|---|---|
| Naive `generate()` server, any concurrency | 14.9 tok/s | `B1-conc*-r1` |
| vLLM defaults, 1 → 16 streams | 89.6 → 478 tok/s (6× → 32× naive) | `B2-conc*-r*` |
| Peak goodput at chat SLO | 1.41 req/s at 8 streams; 16 streams fails TTFT | `B2-conc8-r*` |
| KV pool at util 0.80 | 23,168 tokens = the math to the token | `M1-u080-*` |
| `max-model-len` 2k → 8k | same pool; full-length concurrency 11.3 → 2.8 | `M1-u080-*` |
| util 0.90 | fails: 7.2 GiB requested > 6.98 GiB free | `M1-u090-*` |
| Cold torch.compile startup | profiles +0.5 GiB activations → −4.6k KV tokens | `M1-u070-l2048-sync-r1` |

Notes: [B1](experiments/B1.md) · [B2](experiments/B2.md) · [M1](experiments/M1.md).

## 2. Tuning the Engine (E2.1–E2.5, E2.7–E2.9)

| Setting | Gain | Cost | run_id |
|---------|------|------|--------|
| `max-num-seqs` 4 → 32 (E2.1) | 239 → 546 tok/s | cap < offered load: TTFT 4–28 s; KV overload: 135 preemptions, p95 TTFT 10.3 s | `E2.1-*` |
| Prefix caching, 75% reuse (E2.2) | 1.20 → 2.27 req/s, p50 TTFT −61% | none at 0% reuse | `E2.2-*` |
| Chunked prefill / batched tokens (E2.3) | TBD | TBD | `E2.3-*` |
| CUDA graphs vs eager (E2.4) | ITL 29.6 → 10.7 ms, 3× single-stream tok/s | +14 s startup, −3,088 KV tokens | `E2.4-*` |
| JSON-schema decoding (E2.5) | schema validity 74.3 → 100%, F1 0.678 → 0.753 | latency ~unchanged | `E2.5-*` |
| N-gram speculative decoding (E2.7) | W2 conc4 p95 E2E 5.95 → 4.87 s | 8% acceptance; single-stream slower; −19% KV | `E2.7-*` |
| Offline `LLM.generate` vs server (E2.8) | 2.00 vs 1.93 docs/s, same F1 | +46 s model load per batch job | `E2.8-*` |
| Multi-LoRA (E2.9, optional) | not run | — | — |

Notes: [E2.1](experiments/E2.1.md) · [E2.2](experiments/E2.2.md) · [E2.4](experiments/E2.4.md) · [E2.5](experiments/E2.5.md) · [E2.7](experiments/E2.7.md) · [E2.8](experiments/E2.8.md).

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
