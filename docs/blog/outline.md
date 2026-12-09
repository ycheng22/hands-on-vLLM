# Blog Series Outline

**Series:** *One 8 GB GPU, Real Traffic: Learning vLLM End to End*
**Thread:** How much real traffic can one RTX 2060 Super serve, and what does each vLLM feature buy you?

Each post answers one question, shows one headline chart, and ends with the question the next post answers.
Numbers come only from [experiment notes](../experiments/README.md). Until then they stay `TBD`.

**Status (2026-12-09):** all five posts written, fact-checked against stored runs, ready to publish: [1](post-1-why-vllm.md) · [2](post-2-tuning.md) · [3](post-3-4b-in-8gb.md) · [4](post-4-service.md) · [5](post-5-scaling-out.md). Diagrams are Mermaid (render on GitHub and most blog platforms).

```mermaid
flowchart LR
    P1["1 · Why vLLM?<br/>B1 B2 M1"] -->|"memory is the limit"| P2["2 · Tuning the engine<br/>E2.x"]
    P2 -->|"1.7B is tuned; can we fit a bigger model?"| P3["3 · 4B in 8 GB<br/>Q0–Q3 S1"]
    P3 -->|"best model chosen; how much load holds the SLO?"| P4["4 · Benchmark → service<br/>L1 G1 /extract"]
    P4 -->|"what would more hardware buy?"| P5["5 · Scaling out<br/>C1 C3"]
```

---

## Post 1 — Why vLLM? Naive serving wastes your GPU
- **Question:** Why is `model.generate()` behind an HTTP server not enough?
- **Experiments:** B1 (naive Transformers), B2 (vLLM defaults), M1 (KV memory sweep)
- **Concepts:** KV cache math, PagedAttention blocks, continuous batching, `gpu-memory-utilization`
- **Headline chart:** throughput vs concurrency, naive vs vLLM — **32×** at 16 streams (14.9 vs 478 tok/s; `B1-conc16-r1`, `B2-conc16-r*`)
- **Numbers so far:** 6× at 1 stream (kernels/CUDA graphs) · peak goodput 1.41 req/s at 8 streams, TTFT breaks SLO at 16 (`B2-conc8-r*`) · 1 GB taken by Windows, 3.2 GB weights, 2.5 GB KV = 23k tokens at util 0.80; util 0.90 fails to start (`M1-*`)
- **Hook:** "Same $200 card, same model: 15 tok/s or 478 tok/s. The difference is the engine."
- **Diagrams:** VRAM budget (weights / CUDA graphs / KV blocks); continuous vs static batching timeline
- **Bridge:** The KV cache sets the limit. Which engine settings move it?

## Post 2 — Tuning the engine: every setting is a trade-off
- **Question:** Which vLLM settings matter on a small GPU, and what does each one cost?
- **Experiments:** E2.1 concurrency + preemption · E2.2 prefix caching · E2.3 chunked prefill · E2.4 CUDA graphs vs eager · E2.5 structured outputs · E2.7 speculative decoding · E2.8 offline batch · E2.9 multi-LoRA (optional)
- **Concepts:** scheduler step, preemption/recompute, prefix hashing, prefill vs decode, draft/verify
- **Headline chart:** "trade-off card" — one row per setting, showing the gain and its cost
- **Trade-off card so far:**
  - E2.1 `max-num-seqs` 4 → 32: 239 → 546 tok/s; a KV pool too small for the cap costs 135 preemptions and p95 TTFT of 10.3 s (`E2.1-*`)
  - E2.2 prefix caching at 75% reuse: 1.20 → 2.27 req/s, p50 TTFT −61%; free at 0% reuse (`E2.2-on-s0.75-conc8-r1`)
  - E2.3 chunked prefill (budget 2048): p95 TTFT 2.80 → 1.94 s for mixed long/short prompts; useless once KV is full (`E2.3-*`)
  - E2.4 CUDA graphs: ITL 29.6 → 10.7 ms, 3× single-stream throughput; costs 14 s of startup and 3k KV tokens (`E2.4-*`)
  - E2.5 JSON schema: schema validity 74 → 100%, F1 0.68 → 0.75, same latency (`E2.5-*`)
  - E2.7 n-gram spec decode: 8% acceptance; single-stream throughput slightly worse, W2 p95 E2E 5.95 → 4.87 s, −19% KV (`E2.7-*`)
  - E2.8 offline `LLM.generate` vs online conc32: 2.00 vs 1.93 docs/s, same F1 (`E2.8-*`)
- **Hook:** "Every flag is a trade. CUDA graphs and prefix caching are near-free wins; speculation is a bet that our extraction outputs lost."
- **Diagrams:** scheduler step with chunked prefill; preemption sequence; n-gram draft/verify loop
- **Bridge:** 1.7B is tuned. A 4B model is smarter but doesn't fit in FP16.

## Post 3 — Fitting a 4B model into 8 GB
- **Question:** Can quantization fit Qwen3-4B into 8 GB and keep ≥95% of its accuracy?
- **Experiments:** Q0 (FP16 reference, local with CPU offload) · Q1 W4A16 GPTQ · Q2 W8A8 INT8 (not run) · Q3 AWQ (optional, not run) · S1 7B stretch (optional, not run)
- **Concepts:** weight-only vs weight+activation quant, calibration data, Marlin kernels on Turing
- **Headline chart:** accuracy recovery vs weight memory vs KV capacity (`docs/charts/Q1_quantization.png`)
- **Numbers so far:** A1 micro-F1 1.7B FP16 **0.678** → 4B W4A16 **0.844** → 4B FP16 0.855 (98.7% recovery; `eval/results/{B2,Q1,Q0}`) · weights 2.50 GiB vs 3.22 GiB · KV 20.3k vs 26.9k tokens · chat SLO holds to 4 streams instead of 8 (`Q1-conc*-r1`) · GPTQ on the 2060 itself in 14.5 min · FP16 reference via CPU offload is 7× slower
- **Hook:** "A 4B model at 4 bits beats a 1.7B model at 16 bits, in less memory. You pay in KV cache, not accuracy."
- **Diagrams:** quant pipeline (calibration → layer-by-layer GPTQ → Marlin); VRAM budget before/after
- **Bridge:** We have the best model. How much load can it take before breaking the SLO?

## Post 4 — From benchmark to service
- **Question:** What is the maximum sustainable request rate at the SLO, and how do we keep it from regressing?
- **Experiments:** L1 (capacity envelope, goodput knee) · G1 (CI regression gate) · `/extract` service
- **Concepts:** goodput vs throughput, the saturation knee, Prometheus metrics, perf gates
- **Headline chart:** goodput vs offered load, with the knee marked (`docs/charts/L1_capacity.png`)
- **Numbers so far:** 4B W4A16 passes SLO v1 at **0.42 req/s** measured on every rep, chat and extraction (8/8 two-minute Poisson runs, `L1-*-poisson0.25-*`) · 0.50 req/s passes only 5/8 · a 10-minute Poisson run at **0.36 req/s fails** (83.2% in SLO; misses cluster in a 79-request 2-minute burst, `L1-W2-long-poisson0.25-r1`) · smooth 0.35 req/s holds 100% · KV ~20% and queue 0 during the misses, so per-token latency under concurrency is the limit · F1 0.86–0.88 at every load · G1 gate passes 7/7 on a re-run · `/extract` 20/20 valid on the first try, p95 7.0 s, F1 0.822 (`eval/results/extract_service`)
- **Hook:** "How many users can it serve? Depends how bursty they are. The same card passes at 0.42 req/s for 2 minutes and fails at 0.36 for 10."
- **Diagrams:** service architecture (app → vLLM → Prometheus → Grafana); CI gate flow
- **Bridge:** That's the ceiling for one 8 GB card. What would more hardware buy?

## Post 5 — Scaling out: what more hardware buys
- **Question:** How do 16 GB and two GPUs change the picture?
- **Experiments:** C1 (2060 Super 8 GB vs Kaggle T4 16 GB) · C3 (tensor parallel TP=2 on 2× T4)
- **Concepts:** memory- vs compute-bound decode, tensor-parallel sharding, all-reduce cost over PCIe
- **Headline chart:** SLO attainment vs arrival rate per setup (`docs/charts/C1_C3_scaleout.png`)
- **Numbers:** T4 16 GB gets 2.5× the KV pool (60,784 vs 24,656 tok) but extraction fails at 0.42 req/s on every rep (92.2%) where the 2060 Super passes 4/4; ITL p50 32 vs 21 ms (`C1-W2-poisson0.25-r*`) · chat improves to 0.57 req/s (3/3) · FP16 4B on one T4 fails chat everywhere (ITL p95 85–93 ms) · TP=2 halves ITL (40.8 → 20.9 ms) and passes chat at 0.57, matching 4-bit on one T4 (`C3-tp2-*`) · FP16 F1 0.854 on T4 confirms the Q0 reference
- **Hook:** "The bigger card served less. Twice the memory bought a KV pool nobody used; half the bandwidth cost the extraction SLO."
- **Diagrams:** TP=2 layer sharding + all-reduce
- **Closing:** Lessons that transfer to any GPU; link to the reproducible Kaggle notebook.

---

## Diagram conventions
- **Mermaid** in all notes and drafts: renders on GitHub and diffs cleanly.
- **archify** for final blog visuals: request lifecycle, VRAM budget, service architecture, as explorable HTML/SVG.
- One idea per diagram. Label edges with what flows (tokens, blocks, requests).
