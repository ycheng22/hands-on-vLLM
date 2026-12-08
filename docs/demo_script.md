# Demo script (≈3 minutes)

Run `bash scripts/demo.sh` in WSL. Optional: `make up` on Windows first for Grafana at `localhost:3000`.
Numbers below are measured; see the cited notes.

| Time | Screen | Say |
|---|---|---|
| 0:00 | README headline chart | "One 8 GB gaming GPU. How much real traffic can it serve under an SLO, and what does each vLLM feature buy?" |
| 0:20 | `demo.sh` step 1: model loading + KV cache lines | "A 4B model in 4-bit: 2.5 GiB of weights, ~20k tokens of KV cache. FP16 wouldn't even fit ([Q1](experiments/Q1.md))." |
| 0:45 | Step 2: `/health` | "A FastAPI service in front of vLLM: JSON-schema decoding, Pydantic validation, one retry, Prometheus metrics." |
| 1:00 | Step 3: document in, JSON out | "A travel document the model never saw. Schema-guided decoding makes every answer valid JSON ([E2.5](experiments/E2.5.md)); the 4B gets 0.84 field F1 vs 0.68 for the 1.7B." |
| 1:40 | Step 4: metrics | "Every request is counted; vLLM exposes running requests, KV usage and prefix-cache hits." |
| 2:00 | Grafana dashboard (optional) | "Running vs waiting requests and KV usage: the two gauges that predict an SLO breach." |
| 2:20 | `docs/charts/L1_capacity.png` | "The capacity envelope: goodput rises, then falls off a cliff. The knee is the number to plan with ([L1](experiments/L1.md))." |
| 2:45 | `make perf-check` output | "A regression gate replays two minutes of traffic and fails the build if p95 latency or F1 drift ([G1](experiments/G1.md))." |
