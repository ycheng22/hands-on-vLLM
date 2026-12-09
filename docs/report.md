# TurboServe-8G: Technical Report

> **Author**: ycheng22
> **Hardware**: RTX 2060 Super 8 GB (MS0–MS6) · Kaggle T4 16 GB and 2× T4 (C1/C3)
> **Models**: Qwen3-1.7B (FP16) · Qwen3-4B (quantized)
> **Status**: All core and extension experiments measured, except Q2 and E2.9. Every number cites a `run_id`.

The report follows the [blog series](./blog/outline.md). Each chapter collects its [experiment notes](./experiments/README.md).

**Question:** How much real traffic can one 8 GB consumer GPU serve under production SLOs, and what does each vLLM feature buy?

**Summary.** vLLM serves 32× the throughput of a naive Transformers server on the same card (`B1/B2-conc16`). Every engine feature is priced in KV-cache tokens, and the workload-specific ones (prefix caching, JSON schemas) win most. Qwen3-4B quantized to W4A16 keeps 98.7% of FP16 extraction F1 and beats the 1.7B FP16 model in less weight memory (`eval/results/{Q1,Q0,B2}`). In production config, the card meets SLO v1 at 0.42 req/s over 2-minute Poisson windows and 0.35 req/s for steady traffic; 10 minutes of bursty traffic at 0.36 req/s breaks it (`L1-*`). A committed perf gate blocks a one-flag regression (G1). A T4 with twice the memory does not serve more extraction traffic: bandwidth, not KV, sets the limit. Two T4s at FP16 (TP=2) match one T4 at 4 bits (`C1-*`, `C3-*`).

![Headline](charts/headline.png)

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
| Chunked prefill, budget 2048 vs off (E2.3) | p95 TTFT 2.80 → 1.94 s at light load | none; budget 8192 = off and −2.7k KV tokens; no help once KV is full | `E2.3-*` |
| CUDA graphs vs eager (E2.4) | ITL 29.6 → 10.7 ms, 3× single-stream tok/s | +14 s startup, −3,088 KV tokens | `E2.4-*` |
| JSON-schema decoding (E2.5) | schema validity 74.3 → 100%, F1 0.678 → 0.753 | latency ~unchanged | `E2.5-*` |
| N-gram speculative decoding (E2.7) | W2 conc4 p95 E2E 5.95 → 4.87 s | 8% acceptance; single-stream slower; −19% KV | `E2.7-*` |
| Offline `LLM.generate` vs server (E2.8) | 2.00 vs 1.93 docs/s, same F1 | +46 s model load per batch job | `E2.8-*` |
| Multi-LoRA (E2.9, optional) | not run | — | — |

Notes: [E2.1](experiments/E2.1.md) · [E2.2](experiments/E2.2.md) · [E2.3](experiments/E2.3.md) · [E2.4](experiments/E2.4.md) · [E2.5](experiments/E2.5.md) · [E2.7](experiments/E2.7.md) · [E2.8](experiments/E2.8.md).

## 3. Fitting 4B into 8 GB (Q0–Q3, S1)

| Variant | Weights on GPU | KV capacity | A1 micro-F1 | Recovery vs Q0 | GSM8K / IFEval (first 100) |
|---------|----------------|-------------|-------------|----------------|----------------------------|
| 1.7B FP16 (B2, for scale) | 3.22 GiB | 26,912 tok | 0.678 | — | — |
| Q0 4B FP16, CPU offload 5 GB (local) | 2.49 GiB | 28,336 tok | 0.855 | 100% | 0.57 / 0.73 |
| **Q1 4B W4A16 GPTQ** | **2.50 GiB** | 20,304 tok | **0.844** | **98.7%** | 0.65 / 0.67 (91.8%) |
| Q2 W8A8 INT8 | not run | — | — | — | — |

![Q1](charts/Q1_quantization.png)

Sources: `eval/results/{B2,Q0,Q1}/`, `eval/results/recovery_table.md`. Notes: [Q0](experiments/Q0.md) · [Q1](experiments/Q1.md).
Q1 serves the chat SLO up to 4 concurrent streams (`Q1-conc4-r1`: 213 tok/s, p95 TTFT 437 ms) vs 8 for the 1.7B.

## 4. From Benchmark to Service (L1, G1, `/extract`)

Production config: Qwen3-4B W4A16 ([l1.yaml](../configs/serve/l1.yaml)), JSON-schema decoding, CUDA graphs, prefix caching, chunked prefill.

| Finding | Number | run_id |
|---|---|---|
| Max rate where every rep meets SLO v1 (2-min Poisson) | **0.42 req/s** measured, chat and extraction (8/8 runs) | `L1-{W1,W2}-{knee-,}poisson0.25-r*` |
| One step up | 0.50 req/s: 5/8 runs pass | `L1-*-poisson0.35-r*` |
| Sustained Poisson, 10 min | 0.36 req/s fails: 83.2% in SLO, p95 E2E 10.3 s | `L1-W2-long-poisson0.25-r1` |
| Smooth arrivals | 0.35 req/s constant: 100% in SLO | G1 baseline, [bench/baselines/g1.json](../bench/baselines/g1.json) |
| Overload | 1.04 req/s served, 5.6% in SLO | `L1-W2-poisson1.5-r1` |
| What breaks first | per-token latency under concurrency; KV ~20%, queue 0 | `L1-W2-long-poisson0.25-r1` |
| Regression gate on the same config | PASS 7/7 | `_gate/.../G1-gate-constant0.35-r1.2` |
| Gate on `--enforce-eager` | FAIL: p95 E2E 4.07 → 12.3 s, SLO 72.5%, exit 1 | `_gate_negative/.../G1-gate-constant0.35-r1` |
| `/extract` API, 20 dev docs | 20/20 valid on the first try, p50 3.35 s, p95 7.0 s, F1 0.822 | `eval/results/extract_service/summary.json` |

![L1](charts/L1_capacity.png)

```mermaid
flowchart LR
    U[Client] -->|"POST /extract"| APP["FastAPI app :8080<br/>schema · retry · scoring"]
    APP -->|"OpenAI API + JSON schema"| V["vLLM :8000<br/>Qwen3-4B W4A16"]
    V -->|"/metrics"| P[Prometheus] --> G[Grafana]
    APP -->|"/metrics"| P
    CI["make perf-check"] -->|"2-min replay + 50 dev docs"| V
    CI --> B{"vs bench/baselines/g1.json"}
```

Capacity is a burst budget, not an average: the misses in the 10-minute run cluster in a 79-request, 2-minute burst. The Prometheus and Grafana configs ship in `observability/`. `make up` verified 2026-12-09: app container (reaching vLLM at host.docker.internal:8000), Prometheus scraping both targets, Grafana with the dashboard and datasource provisioned. All 15 dashboard queries return data; 80 `/extract` requests through the container, 80/80 OK ([prometheus_panels.png](demo/prometheus_panels.png)).

![Dashboard queries rendered from Prometheus](demo/prometheus_panels.png)

Notes: [L1](experiments/L1.md) · [G1](experiments/G1.md) · demo: [scripts/demo.sh](../scripts/demo.sh), [demo_script.md](demo_script.md).

## 5. Scaling Out (C1, C3)

Run on free Kaggle GPUs with the same harness, seeds and Poisson arrivals ([notebooks/kaggle/](../notebooks/kaggle/), [bench/sessions/kaggle.sh](../bench/sessions/kaggle.sh)). Rates are measured arrivals; "a/b" = reps passing SLO v1.

| Setup | KV pool | W1 chat | W2 extraction | run_ids |
|---|---|---|---|---|
| 2060 Super 8 GB · 4B W4A16 | 24,656 tok | 0.42 (4/4) · 0.50 (2/4) | **0.42 (4/4)** | `L1-*` |
| T4 16 GB · 4B W4A16 | 60,784 tok | **0.50, 0.57 (3/3 each)** · 0.42 (2/3) ¹ | 0.35 (1/1) · 0.42 (0/3, 92.2%) | `C1-W1-*`, `C1-W2-*` |
| T4 16 GB · 4B FP16 | 30,336 tok | fails at 0.42–0.57 (34.7–43.1%) | not run | `C1-fp16-*` |
| 2× T4 TP=2 · 4B FP16 | 112,832 tok | 0.42–0.57 (1/1 each, 100%) | not run | `C3-tp2-*` |

¹ The failing rep ran right after a 1.54 req/s overload run.

![C1/C3 scale-out](charts/C1_C3_scaleout.png)

- **More memory, same limit.** The T4's KV pool is 2.5× larger, but peak KV use stays at 5–21%. Its bandwidth is lower (320 vs 448 GB/s spec), so decode is ~1.5× slower (W2 ITL p50 32 vs 21 ms at 0.42 req/s). Extraction misses the 8 s E2E target, while chat passes higher because its p95 TTFT is lower (143–181 vs 491–564 ms at 0.50).
- **TP=2 is a bandwidth multiplier.** Single-stream ITL 40.8 → 20.9 ms; 205 → 375 output tok/s at 16 streams. Two T4s at FP16 reach the same chat rate as one T4 at 4 bits.
- **FP16 accuracy cross-check:** F1 0.854 on one T4, no offload (`eval/results/Q0-t4`), vs 0.855 for local Q0. Q1's 98.7% recovery holds.

Notes: [C1](experiments/C1.md) · [C3](experiments/C3.md).

## 6. Lessons & Limitations

**Lessons**
1. **Memory is the whole game on 8 GB.** Every feature is priced in KV tokens: CUDA graphs −3,088, spec decode −19%, budget-8192 chunking −2.7k. Read the startup log's KV line before benchmarking.
2. **Defaults are good; the wins are workload-specific.** Prefix caching (+89% req/s at 75% reuse) and JSON schemas (100% valid) beat any scheduler knob.
3. **4-bit 4B beats 16-bit 1.7B** at 98.7% of FP16 extraction F1, in the same weight memory.
4. **Quote capacity with its arrival pattern and window.** 0.42 req/s over 2 minutes, < 0.36 over 10.
5. **Gate latency and accuracy together.** The eager regression kept TTFT and F1 and still broke the SLO.
6. **Find the binding resource before buying hardware.** The 8 GB card was bandwidth-bound, not KV-bound, so a 16 GB T4 served less extraction traffic. TP=2 or 4-bit weights fix bandwidth; more memory does not.

**Limitations**
- One GPU, one model family (Qwen3), one synthetic extraction task. Absolute numbers will not transfer; the method will.
- WSL2 with a Windows desktop on the same card: ~1 GiB less VRAM than a headless Linux box.
- GuideLLM 0.8.1's Poisson offered 1.4–1.7× the nominal rate; rates are measured arrivals. Mostly one rep per sweep point; 3 extra reps only around the knee.
- Q0 ran locally with CPU offload. Its latency is not a fair FP16 baseline; its accuracy is, and the T4 cross-check agrees (0.854 vs 0.855).
- IFEval recovery is 91.8% on the first 100 prompts, below the 95% gate. Paired, it is 9 prompts lost vs 3 gained (McNemar p = 0.15; GSM8K flipped the other way, 7 vs 15). The lost prompts are 3 cut off at the 768-token cap, 4 one-token slips and 2 format conventions ([Q1](experiments/Q1.md#the-ifeval-gap-prompt-by-prompt)). Not a measured loss, not ruled out: the 95% CI on recovery is 83–101%.
- C1/C3 sweeps are mostly single reps; C3 has one rep per level and no W2 run.
- Not run: Q2 W8A8, E2.9 multi-LoRA. The Grafana UI itself was checked by API (dashboard + datasource health), not by screenshot.
