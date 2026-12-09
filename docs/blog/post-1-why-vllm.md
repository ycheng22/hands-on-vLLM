# Why vLLM? Naive serving wastes your GPU

*One 8 GB GPU, Real Traffic — part 1 of 5*

Same $200-class card, same model: **15 tokens/s or 478 tokens/s.** The difference is the serving engine.

I put Qwen3-1.7B on an RTX 2060 Super (8 GB, 2019) behind two HTTP servers. One wraps Hugging Face `model.generate()`. The other is vLLM with default settings. Then I sent the same chat traffic at 1 to 16 concurrent users.

![Naive vs vLLM](../charts/B1_B2_naive_vs_vllm.png)

| Concurrent streams | Naive `generate()` | vLLM | run_ids |
|---|---|---|---|
| 1 | 14.9 tok/s | 89.6 tok/s (6×) | `B1-conc1-r1`, `B2-conc1-r*` |
| 16 | 14.9 tok/s | 478 tok/s (**32×**) | `B1-conc16-r1`, `B2-conc16-r*` |

## Why the naive server flatlines

A naive server runs one request at a time. Each new token re-reads all the model weights from memory, for a single sequence. Adding users only adds queueing.

vLLM runs **continuous batching**: every engine step decodes one token for *every* running request in a single forward pass. Weights are read once and used 16 times.

```mermaid
flowchart LR
    subgraph naive["Naive: one request at a time"]
        A1[req 1: 256 tokens] --> A2[req 2: 256 tokens] --> A3[req 3 ...]
    end
    subgraph vllm["vLLM: one step serves everyone"]
        Q[Waiting] -->|"admit while KV blocks free"| R["Running batch<br/>(1 token for each seq)"]
        R -->|"finished seqs free blocks"| Q
    end
```

The 6× at a single stream is a different effect: CUDA graphs and fused kernels cut per-token overhead (Post 2 measures it).

## Throughput is not the goal; goodput is

My chat SLO is p95 TTFT ≤ 500 ms, ITL ≤ 60 ms, E2E ≤ 16 s. Goodput counts only the requests that meet it.

| Streams | Output tok/s | p95 TTFT | Goodput |
|---|---|---|---|
| 8 | 375 | 402–408 ms | **1.41 req/s** ✅ |
| 16 | 478 | 720–751 ms | 0.48–0.88 req/s ❌ |

*(`B2-conc8-r*`, `B2-conc16-r*`)*

At 16 streams the card makes more tokens but fewer requests meet their deadline. The limit was TTFT, not memory: only 31% of the KV cache was in use.

## Where the 8 GB go

The KV cache is the memory vLLM manages. Its size per token is fixed by the model:

> KV bytes/token = 2 (K and V) × 28 layers × 8 KV heads × 128 dim × 2 bytes = **112 KiB**

```mermaid
flowchart LR
    subgraph VRAM["RTX 2060 Super · 8.0 GiB"]
        O["Windows desktop ~1.0"]
        W["Weights 3.22"]
        A["Activations 0.43"]
        K["KV cache 2.48 = 23,168 tokens"]
    end
```

At `gpu-memory-utilization 0.80`, the KV pool came out at 23,168 tokens, matching the math to the token (`M1-u080-*`). Three things surprised me (`M1-*`):

- **0.90 fails to start.** vLLM asked for 7.2 GiB, but only 6.98 GiB is free under WSL2 while the Windows desktop is running.
- **`max-model-len` does not change the pool.** 2k or 8k context, same 23k tokens. It changes how many *full-length* requests fit: 11.3 → 2.8.
- **A cold torch.compile start costs 4.6k KV tokens.** The first profile run measures more activation memory.

PagedAttention stores the KV cache in 16-token blocks, so a request takes only the blocks it uses. That is why 16 users fit in less than a third of the pool.

## Takeaways

1. A naive server is bound by a single stream. A serving engine batches every user into each step.
2. Measure goodput at an SLO, not tokens/s.
3. On 8 GB, the KV pool is the budget. Every other setting is priced in KV tokens.

**Next:** if KV memory is the budget, which engine settings move it, and what does each one cost? → *Part 2: Tuning the engine.*

---
*Series:* **1 · Why vLLM?** · [2 · Tuning the engine](post-2-tuning.md) · [3 · 4B in 8 GB](post-3-4b-in-8gb.md) · [4 · From benchmark to service](post-4-service.md) · [5 · Scaling out](post-5-scaling-out.md) · [code and data](../../README.md)
