# Demo script (≈3 minutes)

**Recorded** 2026-12-08 on the 2060 Super:
- [demo/demo.gif](demo/demo.gif): terminal, from [demo/demo.cast](demo/demo.cast). Plays in any asciinema player.
- [demo/ui_extract.png](demo/ui_extract.png) and [demo/ui_chat.png](demo/ui_chat.png): the UI at `localhost:8080`.
- Re-record with `python -m scripts.record_demo record` in WSL, then render with `python -m scripts.record_demo gif docs/demo/demo.cast docs/demo/demo.gif`.

**KV pool varies by start.** This recording got **12,992** KV tokens. Earlier starts of the same config got 20,304 and 24,656:

| Start | Graph-memory estimate | Available KV | KV tokens |
|---|---|---|---|
| MS5 Q1 session (`q1.log`) | 0.40 GiB | 2.79 GiB | 20,304 |
| L1 runs (`l1.log`) | 0.40 GiB | 3.39 GiB | 24,656 |
| Demo | 2.00 GiB | 1.79 GiB | 12,992 |

In every start the actual CUDA-graph capture took about 0.22 GiB. vLLM's CUDA-graph memory profiler estimated 2.00 GiB at the demo's start, against 0.40 GiB in the others. The 20,304 vs 24,656 gap is not from the estimate (0.40 GiB in both); its cause is not isolated. Read the KV number off the screen when narrating.

Run `bash scripts/demo.sh` in WSL. Optional: `make up` on Windows first for Grafana at `localhost:3000`.
Numbers below are measured; see the cited notes.

| Time | Screen | Say |
|---|---|---|
| 0:00 | README headline chart | "One 8 GB gaming GPU. How much real traffic can it serve under an SLO, and what does each vLLM feature buy?" |
| 0:20 | `demo.sh` step 1: model loading + KV cache lines | "A 4B model in 4-bit: 2.5 GiB of weights, 13–25k tokens of KV cache depending on the start. FP16 wouldn't even fit ([Q1](experiments/Q1.md))." |
| 0:45 | Step 2: `/health` | "A FastAPI service in front of vLLM: JSON-schema decoding, Pydantic validation, one retry, Prometheus metrics." |
| 1:00 | Step 3: document in, JSON out | "A travel document the model never saw. Schema-guided decoding makes every answer valid JSON ([E2.5](experiments/E2.5.md)); the 4B gets 0.84 field F1 vs 0.68 for the 1.7B." |
| 1:40 | Step 4: metrics | "Every request is counted; vLLM exposes running requests, KV usage and prefix-cache hits." |
| 2:00 | Grafana dashboard (optional) | "Running vs waiting requests and KV usage: the two gauges that predict an SLO breach." |
| 2:20 | `docs/charts/L1_capacity.png` | "The capacity envelope: goodput rises, then falls off a cliff. The knee is the number to plan with ([L1](experiments/L1.md))." |
| 2:45 | `make perf-check` output | "A regression gate replays two minutes of traffic and fails the build if p95 latency or F1 drift ([G1](experiments/G1.md))." |
