# TurboServe-8G: Implementation Plan

> **Project**: SLO-Driven LLM Serving on a Consumer GPU with vLLM  
> **Hardware**: RTX 2060 Super (8 GB) · Intel i7-10700 · 48 GB RAM  
> **Duration**: ~6 weeks @ 8–10 hours/week (Core scope)  
> **Models**: Qwen3-1.7B (baseline) · Qwen3-4B (target, quantized)

---

## Overview

This plan implements the TurboServe-8G project through **8 milestones (MS0–MS7)**, each designed as an atomic plan → approve → implement → verify cycle. The milestones follow a strict dependency chain — no milestone starts until its predecessors pass acceptance checks.

```mermaid
graph LR
    MS0["MS0: Repo Scaffold"]
    MS1["MS1: Environment & Smoke"]
    MS2["MS2: Data & Scorer"]
    MS3["MS3: Benchmark Harness"]
    MS4["MS4: Baselines & Experiments"]
    MS5["MS5: Quantization & Accuracy"]
    MS6["MS6: Capacity & Service"]
    MS7["MS7: Packaging"]

    MS0 --> MS1
    MS0 --> MS2
    MS1 --> MS3
    MS2 --> MS3
    MS3 --> MS4
    MS3 --> MS5
    MS2 --> MS5
    MS4 --> MS6
    MS5 --> MS6
    MS6 --> MS7
```

## Scope Tiers

| Tier | Includes | Rule |
|------|----------|------|
| **Core** (must ship; ~50–62 h) | B1, B2, M1, E2.1 (+preemption), E2.2, E2.5, E2.7, Q0, Q1, L1, G1; `/extract` endpoint; Prometheus + Grafana; per-experiment notes; 5-post blog series | Project is "done" when Core is done |
| **Extension** | E2.3, E2.4, E2.8, Q2, C1, C3, HF model card, Kaggle repro notebook | Start only if MS0–MS5 complete by end of week 4 |
| **Optional** | E2.9, Q3, S1, Section 10 items | Never blocks a release |

## Fixed Decisions

| Decision | Default |
|----------|---------|
| Host environment | Windows + WSL2 (Ubuntu 24.04 LTS) |
| Python tooling | Python 3.12, uv, ruff + pytest |
| Environments | `serve` (vLLM, FastAPI), `bench` (GuideLLM, lm-eval, analysis), `quant` (LLM Compressor, Kaggle only) |
| Hardware split | Local RTX 2060 Super for every `2060_super` experiment; Kaggle T4 for quantization, Q0, C1; Kaggle 2× T4 for C3 |
| Models | Qwen/Qwen3-1.7B (baseline), Qwen/Qwen3-4B (target); pin HF revision hash |
| Serving defaults | `--dtype half`, `--max-model-len 4096`, `--gpu-memory-utilization 0.85`, thinking disabled, temperature 0 |
| Ports | vLLM 8000 · Transformers baseline 8001 · App 8080 · Prometheus 9090 · Grafana 3000 |
| Config format | YAML per experiment in `configs/serve/`; registry in `configs/experiments.yaml` |
| Results layout | `bench/results/<hardware>/<date>/<run_id>/` with manifest.json, summary.json, requests.jsonl |

## SLO Targets

| Metric | Interactive Chat | Extraction / Batch |
|--------|------------------|--------------------|
| TTFT (p95) | ≤ 500 ms | ≤ 2,000 ms |
| ITL (p95) | ≤ 60 ms | Recorded only |
| E2E latency (p95) | ≤ 16 s (256 tokens) | ≤ 8 s per document |
| Accuracy recovery | ≥ 95% | ≥ 98% valid JSON; ≥ 95% field-F1 recovery |

## Milestone Summary

| ID | Milestone | Week | Depends On | Detailed Plan |
|----|-----------|------|------------|---------------|
| MS0 | Repo scaffold | 1 | — | [MS0 Plan](./plans/ms0-repo-scaffold.md) |
| MS1 | Environment and smoke serving | 1 | MS0 | [MS1 Plan](./plans/ms1-environment-smoke.md) |
| MS2 | Data, schema, and scorer | 2 | MS0 | [MS2 Plan](./plans/ms2-data-schema-scorer.md) |
| MS3 | Benchmark harness | 2 | MS1, MS2 | [MS3 Plan](./plans/ms3-benchmark-harness.md) |
| MS4 | Baselines and serving experiments | 3 | MS3 | [MS4 Plan](./plans/ms4-baselines-experiments.md) |
| MS5 | Quantization and accuracy | 3–4 | MS2, MS3 | [MS5 Plan](./plans/ms5-quantization-accuracy.md) |
| MS6 | Capacity, service, and observability | 5 | MS4, MS5 | [MS6 Plan](./plans/ms6-capacity-service.md) |
| MS7 | Packaging | 6 | MS6 | [MS7 Plan](./plans/ms7-packaging.md) |

## Weekly Timeline

| Week | Focus | Visible Output |
|------|-------|----------------|
| 1 | Phase 0 + start Phase 1 | vLLM serving in WSL2; repo skeleton; startup-log memory analysis |
| 2 | Phase 1 + start Phase 2 | Naive vs vLLM chart; KV cache math write-up; synthetic travel dataset v1 |
| 3 | Phase 2 + start Phase 3 | Feature-ablation results (E2.1–E2.6); calibration set; first quantized checkpoint |
| 4 | Phase 3 + start Phase 4 | Recovery table; Qwen3-4B quantized serving locally; local GuideLLM sweeps |
| 5 | Phase 4 + Phase 5 | Cross-hardware + cost table; extraction service and Grafana dashboard |
| 6 | Phase 5 + Phase 6 | Regression gate; README, report, blog, video; resume updated |

## Milestone Tracker

| Milestone | Plan Approved | Implemented | Acceptance Passed | Notes / run_ids |
|-----------|:---:|:---:|:---:|-----------------|
| MS0 Repo scaffold | ☑ | ☑ | ☑ | |
| MS1 Environment and smoke serving | ☑ | ☑ | ☑ | Gate 2 used Qwen1.5-4B-Chat-AWQ as a stand-in; Qwen3-4B W4A16 is validated in MS5 |
| MS2 Data, schema, and scorer | ☑ | ☑ | ☑ | seed 42 hashes in `data/generated/split_hashes.json`; see `data/README.md` |
| MS3 Benchmark harness | ☑ | ☑ | ☑ | `B2-sync-r1-smoke`, `E2.5-json-conc4-r1-smoke`, `E2.8-offline-r1-smoke`; no test files (project rule) |
| MS4 Baselines and serving experiments | ☑ | ☑ | ☑ | 10 experiments with notes; E2.9 (optional) skipped |
| MS5 Quantization and accuracy | ☑ | ☑ | ☑ | Quantized and Q0 run locally (no Kaggle); A1 recovery 98.7% |
| MS6 Capacity, service, and observability | ☑ | ☑ | ☑ | L1 0.42 req/s (2-min) / 0.35 smooth; G1 gate catches eager; `make up` unverified (Docker off) |
| MS7 Packaging | ☑ | ☑ | ☑ | README, headline chart, report, blog drafts 1–5, demo recording (docs/demo/), C1/C3 on Kaggle (2026-12-09); push left to the user |

## Agent Operating Rules

1. **One milestone at a time**: plan → approve → implement → acceptance checks → report
2. **Verify before coding**: check every CLI flag against installed versions; record in `docs/compatibility.md`
3. **No invented numbers**: never fabricate benchmark or accuracy results; use placeholders until data exists
4. **Ask first**: before GPU jobs >15 min, cloud spend, deleting results, or upgrading pinned versions
5. **Script conventions**: every script is idempotent, accepts `--seed` and `--out`, has `--smoke` mode (<2 min)
6. **Hygiene**: no secrets in git (`.env` + `.env.example`); no real personal booking data
7. **Document every experiment**: after each run, fill `docs/experiments/<ID>.md` from the [template](./experiments/_TEMPLATE.md) (concise, Mermaid diagram, `run_id` citations) and update the [blog outline](./blog/outline.md)

## Scope Update (2026-12-07)

Review goal: make the project tell one clear story for a 5-post blog series ([outline](./blog/outline.md)) that covers the most valuable hands-on vLLM skills.

| Change | Why |
|--------|-----|
| **+ E2.7** speculative decoding (n-gram), Core | Headline vLLM feature; extraction copies text from the input, which suits n-gram drafting |
| **+ E2.8** offline `LLM` batch vs online server, Extension | Covers the other half of how vLLM is used |
| **+ E2.9** multi-LoRA serving, Optional | Common production feature |
| **+ C3** tensor parallel TP=2 on Kaggle 2× T4, Extension | Only way to get multi-GPU experience for free |
| **E2.1** now includes deliberate KV overload | Makes preemption visible, not just a metric |
| **E2.3** reframed | Chunked prefill is on by default in V1; compare on vs off + `--max-num-batched-tokens` sweep |
| **E2.4** also records startup/compile time | V1 captures CUDA graphs via torch.compile, so the cost includes startup time |
| **Q0 → FP16 on Kaggle T4**; quantization on Kaggle | Free; T4 lacks native BF16 |
| **C1 → Kaggle T4** | Free substitute for Colab T4 |
| **− E2.6, Q4, C2** | Low story value (E2.6, Q4) or paid GPUs (C2) |
| **Per-experiment notes** in `docs/experiments/` | Build blog material while running, not at the end |
| **Metric names** fixed to vLLM 0.32 V1 ([metrics.md](./metrics.md)) | Old names were from the V0 engine |

Local GPU stays the primary platform: the 8 GB constraint is the story. Consistency comes from fixed hardware per experiment, pinned versions, and run manifests, not from using one machine for everything.
