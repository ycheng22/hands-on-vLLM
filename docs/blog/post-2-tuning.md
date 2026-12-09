# Tuning the engine: every setting is a trade-off

*One 8 GB GPU, Real Traffic — part 2 of 5*

Part 1 ended with a budget: about 23k KV tokens on an 8 GB card. This post tests the vLLM settings that matter on a small GPU. Every win turned out to cost something, usually KV tokens.

## The trade-off card

| Setting | What you gain | What it costs | run_ids |
|---|---|---|---|
| `max-num-seqs` 4 → 32 | 239 → 546 tok/s | with a deliberately small KV pool: 135 preemptions, p95 TTFT 10.3 s | `E2.1-*` |
| Prefix caching, 75% shared prefix | 1.20 → 2.27 req/s, p50 TTFT −61% | nothing at 0% reuse | `E2.2-*` |
| Chunked prefill, budget 2048 | p95 TTFT 2.80 → 1.94 s (mixed long/short) | budget 8192 = no chunking, −2.7k KV tokens | `E2.3-*` |
| CUDA graphs (vs `--enforce-eager`) | ITL 29.6 → 10.7 ms, 3× single-stream tok/s | +14 s startup, −3,088 KV tokens | `E2.4-*` |
| JSON-schema decoding | schema validity 74.3 → 100%, F1 0.678 → 0.753 | ~no latency | `E2.5-*` |
| N-gram speculative decoding | p95 E2E 5.95 → 4.87 s at 4 streams | 7–9% acceptance, slower alone, −19% KV | `E2.7-*` |
| Offline `LLM.generate` vs server | 2.00 vs 1.93 docs/s, same F1 | +46 s model load per job | `E2.8-*` |

## 1 · Concurrency: the cap vs the pool

`max-num-seqs` caps how many sequences run per step. Too low, and requests queue while the GPU idles (TTFT 4–28 s). Too high for the KV pool, and running sequences get **preempted**: their KV blocks are freed and the prefill is recomputed later. With the real 23k-token pool, 32 chats fit; I had to shrink the pool on purpose to see it.

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant K as KV pool
    S->>K: admit seq 33 (blocks free)
    Note over K: pool full while all seqs grow
    S->>K: preempt newest seq, free its blocks
    S->>S: requeue it, recompute prefill later
```

Rule: set the cap so `cap × typical length` fits in the pool.

## 2 · Prefix caching: free when it hits

vLLM hashes each full 16-token block of the prompt. A new request that shares a prefix (system prompt, few-shot examples) reuses those blocks and skips their prefill. With 75% of the prompt shared, request rate nearly doubled. At 0% reuse it cost nothing measurable, so it stays on.

## 3 · Chunked prefill: protect the decoders

A 6k-token prompt arriving mid-stream would stall every running decode for its whole prefill. Chunked prefill caps the tokens per step (`max-num-batched-tokens`) and spreads long prefills over several steps.

```mermaid
flowchart LR
    subgraph step["One step, budget 2048 tokens"]
        D["decode: 1 token × N running"] --> P["+ prefill chunk of the long prompt<br/>(up to budget − N)"]
    end
```

At light load, p95 TTFT fell from 2.80 to 1.94 s. Once the KV pool was full (~0.7 req/s), every variant queued and chunking stopped mattering.

## 4 · CUDA graphs: the cheapest 3×

Decode steps are tiny, so launching kernels from Python dominates. CUDA graphs record the step once and replay it. ITL fell 2.8×. The capture costs 14 s of startup and 0.33 GiB, which is 3,088 tokens of KV cache. Worth it, unless you are desperate for KV.

## 5 · Structured outputs: correctness for free

For JSON extraction, a schema-constrained decoder masks every token that would break the schema. Validity went from 74.3% to 100%, and F1 rose because no answer was lost to a parse error.

## 6 · Speculative decoding: a bet that lost here

N-gram speculation drafts tokens by copying from the prompt, and the model verifies them in one pass. Our extraction outputs rarely copy long spans, so only 7–9% of drafts were accepted. It helped p95 E2E at 4 streams and hurt a single stream, and it took 19% of KV.

## 7 · Offline batch: no magic

`LLM.generate()` on a list matched the online server at high concurrency (2.00 vs 1.93 docs/s). The server already batches; offline mode just saves the HTTP layer.

## Takeaways

1. The defaults are good. The big wins are workload-specific: prefix reuse and JSON schemas.
2. Price every flag in KV tokens. Read the startup log's KV line before each benchmark.
3. Benchmark the setting on *your* outputs. Speculation's payoff depends on what the model writes.

**Next:** the 1.7B model is tuned, but its extraction F1 is 0.68–0.75. A 4B model is smarter, but its 8 GB of FP16 weights don't fit. → *Part 3: Fitting a 4B model into 8 GB.*

---
*Series:* [1 · Why vLLM?](post-1-why-vllm.md) · **2 · Tuning the engine** · [3 · 4B in 8 GB](post-3-4b-in-8gb.md) · [4 · From benchmark to service](post-4-service.md) · [5 · Scaling out](post-5-scaling-out.md) · [code and data](../../README.md)
