# Scaling out: the bigger card served less

*One 8 GB GPU, Real Traffic — part 5 of 5*

Part 4 ended with a number: one RTX 2060 Super 8 GB serves the 4-bit Qwen3-4B at **0.42 req/s** within SLO, for chat and extraction. The obvious next step is more hardware. Kaggle gives two kinds for free: a Tesla T4 with 16 GB, and a pair of them. I ran the same harness, seeds and Poisson arrivals on both ([C1](../experiments/C1.md), [C3](../experiments/C3.md)).

## Twice the memory

The T4 has twice the memory. vLLM turns it straight into KV cache: **60,784 tokens** for the same 4-bit model, vs 24,656 on the 2060 Super. Then the traffic arrives:

| Same arrivals | 2060 Super 8 GB | T4 16 GB |
|---|---|---|
| Chat (W1) at 0.50 req/s | 2/4 reps pass | **3/3 pass** |
| Chat (W1) at 0.57 req/s | fails (91.2%) | **3/3 pass** |
| Extraction (W2) at 0.42 req/s | **4/4 pass** | **0/3** (92.2% in SLO) |
| Extraction, 10 min at 0.36 req/s | 83.2% | 71.0% |

![SLO attainment vs arrival rate](../charts/C1_C3_scaleout.png)

Chat got better, but extraction, the workload the service exists for, got worse. Peak KV use on the T4 never passed 21%, so the extra memory sat idle.

## The resource that binds

Generating each token reads all the weights from memory once. That makes decode speed a function of **memory bandwidth**, and the T4 has less: 320 GB/s on paper vs 448 for the 2060 Super.

```mermaid
flowchart LR
    M["16 GB memory"] --> KV["KV pool 2.5x"]
    KV --> X["unused: peak 5-21%"]
    B["320 GB/s bandwidth<br/>(2060S: 448)"] --> D["each decode step<br/>reads all weights"]
    D --> I["ITL 1.5x slower"]
    I --> E["extraction E2E > 8 s"]
```

At 0.42 req/s, the median time between tokens is 32 ms on the T4 vs 21 ms on the 2060 Super. An extraction answer is ~140 tokens, so p95 end-to-end latency lands at 8.1–8.2 s, just past the 8 s target (`C1-W2-poisson0.25-r1..3`). Chat has a looser budget (16 s E2E). There, the T4's lower time to first token (p95 143–181 vs 491–564 ms at 0.50) wins instead.

Part 4 already pointed at this: during the misses KV sat at ~20% and nothing was queued. The 8 GB card was never short of memory. It was short of bandwidth.

## "It fits" is not "it serves"

16 GB also fits Qwen3-4B in full FP16, with no quantization. It is accurate (field F1 **0.854**, matching the local reference) and unusable for chat: every token streams 7.6 GiB of weights, so ITL p95 is 85–93 ms against a 60 ms target. At every Poisson rate, only 35–43% of requests meet the SLO (`C1-fp16-*`).

## Two GPUs

Tensor parallelism splits every layer across GPUs. Each one reads half the weights per step, then they sum their partial results over PCIe (an all-reduce).

```mermaid
flowchart LR
    X["Activations"] --> A["GPU 0: half the heads / columns"]
    X --> B["GPU 1: other half"]
    A --> R["all-reduce over PCIe"]
    B --> R
    R --> N["next layer"]
```

| Qwen3-4B FP16 | 1× T4 | 2× T4, TP=2 |
|---|---|---|
| Single-stream ITL p50 | 40.8 ms | **20.9 ms** |
| Output tok/s, 16 streams | 205 | **375** |
| KV pool | 30,336 tok | **112,832 tok** |
| Chat at 0.57 req/s | 37.9% ❌ | **100%** ✅ |

Two memory buses halve the decode step, and the all-reduce over PCIe barely shows at this size. The surprise is the comparison: **two T4s at FP16 reach the same chat rate as one T4 at 4 bits** (0.57 req/s). Quantization is the cheaper way to buy bandwidth.

## Closing

Lessons that transfer to any GPU:
1. **Find the binding resource before buying hardware.** Startup logs show KV capacity; the per-token latency under load shows bandwidth. Here, bandwidth bound first.
2. **Price every feature in KV tokens,** but check whether KV is what you are short of.
3. **Quote capacity as goodput at an SLO,** with its arrival pattern and window. 0.42 req/s for 2 minutes is not 0.42 req/s for 10.
4. **Gate latency and accuracy together,** against a committed baseline.
5. **4-bit weights are a bandwidth feature,** not just a memory one.

Everything here is reproducible: the local sessions in [bench/sessions/](../../bench/sessions/), and the Kaggle run in [notebooks/kaggle/](../../notebooks/kaggle/).

*Caveats:* C1 sweeps are mostly single reps outside 0.42–0.57 req/s; C3 has one rep per level and no extraction run. Kaggle reps repeated almost exactly (W2: 92.16% three times), unlike the desktop GPU.

---
*Series:* [1 · Why vLLM?](post-1-why-vllm.md) · [2 · Tuning the engine](post-2-tuning.md) · [3 · 4B in 8 GB](post-3-4b-in-8gb.md) · [4 · From benchmark to service](post-4-service.md) · **5 · Scaling out** · [code and data](../../README.md)
