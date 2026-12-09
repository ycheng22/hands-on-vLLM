# From benchmark to service

*One 8 GB GPU, Real Traffic — part 4 of 5*

**How many users can it serve? It depends on how bursty they are.** The same card passes at 0.42 req/s for 2 minutes and fails at 0.36 req/s for 10.

The production config is Qwen3-4B W4A16 from Part 3, with JSON-schema decoding, CUDA graphs, prefix caching and chunked prefill. This post finds its limit, wraps it in an API, and adds a gate that stops anyone from quietly breaking it.

## 1 · The capacity envelope

I swept Poisson arrivals for chat (W1) and extraction (W2). A run passes when ≥ 95% of requests meet SLO v1: chat p95 TTFT ≤ 500 ms, ITL ≤ 60 ms, E2E ≤ 16 s; extraction TTFT ≤ 2 s, E2E ≤ 8 s.

![L1 capacity](../charts/L1_capacity.png)

| Measured rate | Runs passing | run_ids |
|---|---|---|
| 0.42 req/s | **8/8** (4 chat, 4 extraction) | `L1-{W1,W2}-{knee-,}poisson0.25-r*` |
| 0.50 req/s | 5/8 | `L1-{W1,W2}-{knee-,}poisson0.35-r*` |
| 0.57 req/s | 0/2 | `L1-{W1,W2}-poisson0.5-r1` |
| 0.95–1.18 req/s | 5.6–27% of requests in SLO | `L1-*-poisson1*-r1` |

Two lessons came before the result:

- **One rep lies.** The first sweep passed at 0.50 req/s. With 3 more reps per workload, 3 of the 8 runs there failed.
- **Check what the load generator actually sends.** GuideLLM 0.8.1's Poisson profile offered 1.4–1.7× the nominal rate. Every rate here is a measured arrival rate.

## 2 · The 10-minute surprise

Then I ran extraction for 10 minutes at 0.36 req/s, *below* the passing rate. It failed: 83.2% in SLO, p95 E2E 10.3 s (`L1-W2-long-poisson0.25-r1`).

| Minute | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Sent | 39 | 12 | 11 | 7 | **46** | **33** | 25 | 12 | 19 | 11 |
| Missed SLO | 0 | 0 | 0 | 0 | **15** | **13** | 2 | 0 | 6 | 1 |

The misses sit in one burst: 79 requests in minutes 5–6, on top of work already running. During it the KV cache was ~20% used and nothing waited in the queue. The engine admitted everyone and sliced the same decode throughput across 19 sequences. Every token slowed down, and long JSON outputs crossed 8 s. Part 5 pins down which resource ran out.

```mermaid
flowchart LR
    A["Burst: 79 requests in 2 min"] --> B["19 sequences decode together"]
    B --> C["Each step serves more sequences<br/>→ every token slower"]
    C --> D["Long outputs cross 8 s E2E"]
    B -.->|"not the cause"| E["KV ~20%, queue 0"]
```

The same card at a **steady 0.35 req/s** met the SLO on 100% of requests. Capacity is a burst budget, not an average:

| Traffic | Sustainable rate |
|---|---|
| Steady arrivals | 0.35 req/s (100% in SLO) |
| Poisson, 2-minute windows | 0.42 req/s |
| Poisson, 10 minutes | < 0.36 req/s |

Extraction F1 stayed at 0.86–0.88 at every load. Overload hurts latency, not answers.

## 3 · The service

```mermaid
flowchart LR
    U[Client] -->|"POST /extract"| APP["FastAPI :8080<br/>schema · retry"]
    APP -->|"OpenAI API + JSON schema"| V["vLLM :8000<br/>Qwen3-4B W4A16"]
    V -->|"/metrics"| P[Prometheus] --> G[Grafana]
```

`/extract` takes a document and returns schema-valid JSON. On 20 dev documents: 20/20 HTTP 200, 100% valid on the first attempt, p50 3.35 s, p95 7.0 s, F1 0.822 (`eval/results/extract_service`).

![/extract in the browser](../demo/ui_extract.png)

`make up` runs the app, Prometheus and Grafana in Docker next to vLLM. The dashboard tracks the gauges that predict a breach: running vs waiting requests, KV usage, and ITL. Here it is under 80 requests through the containerized app:

![Dashboard queries from Prometheus](../demo/prometheus_panels.png)

## 4 · A gate that blocks bad configs

`make perf-check` replays 2 minutes of extraction at a constant 0.35 req/s, scores 50 dev documents, and compares 7 numbers with a committed baseline: p95 TTFT and E2E (≤ +20%), goodput (≥ −10%), F1 (≥ −0.02), JSON validity, error rate and SLO attainment.

I tested it by adding one flag, `--enforce-eager`:

| Check | Baseline | Eager | |
|---|---|---|---|
| p95 TTFT | 344 ms | 275 ms | ✅ |
| p95 E2E | 4.07 s | 12.34 s | ❌ |
| Goodput | 0.35 req/s | 0.242 | ❌ |
| F1 | 0.847 | 0.844 | ✅ |
| SLO attainment | 100% | 72.5% | ❌ |

**Exit 1, blocked.** A TTFT-only gate would have shipped it. Latency and accuracy must be gated together.

## Takeaways

1. Quote capacity with its arrival pattern and window.
2. Repeat runs near the knee; a single sweep overstates the limit.
3. Gate on E2E, goodput and accuracy, not just TTFT.

**Next:** this is the ceiling for one 8 GB card. What would 16 GB, or two GPUs, buy? → *Part 5: Scaling out.*

---
*Series:* [1 · Why vLLM?](post-1-why-vllm.md) · [2 · Tuning the engine](post-2-tuning.md) · [3 · 4B in 8 GB](post-3-4b-in-8gb.md) · **4 · From benchmark to service** · [5 · Scaling out](post-5-scaling-out.md) · [code and data](../../README.md)
