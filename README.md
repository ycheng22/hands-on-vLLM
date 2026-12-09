# TurboServe-8G

> **SLO-driven LLM serving on one consumer GPU (RTX 2060 Super, 8 GB) with vLLM.** Every number below comes from a stored run.

[![make check](https://img.shields.io/badge/make-check-brightgreen.svg)](#quick-start)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![vLLM 0.32](https://img.shields.io/badge/vLLM-0.32.0-purple.svg)](https://github.com/vllm-project/vllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Headline: vLLM 32x naive throughput; 4-bit 4B keeps 98.7% of FP16 accuracy; 0.42 req/s at SLO](docs/charts/headline.png)

## Key results

| | Result | Evidence |
|---|---|---|
| **vLLM vs naive** | 478 vs 14.9 output tok/s at 16 streams (**32×**) | `B1-conc16-r1`, `B2-conc16-r*` |
| **4B in 8 GB** | Qwen3-4B W4A16 GPTQ: extraction F1 **0.844**, **98.7%** of FP16 (0.855); beats 1.7B FP16 (0.678) in the same weight memory | `eval/results/{Q1,Q0,B2}` |
| **Capacity** | **0.42 req/s** meets SLO v1 on every 2-minute Poisson rep (8/8). Steady 0.35 req/s: 100% | `L1-*-poisson0.25-*`, G1 baseline |
| **Bursts matter** | 10-minute Poisson at 0.36 req/s fails (83.2% in SLO); misses cluster in one burst | `L1-W2-long-poisson0.25-r1` |
| **More hardware** | Kaggle T4 16 GB: 2.5× the KV pool, yet extraction fails at 0.42 req/s (decode 1.5× slower). 2× T4 TP=2 halves ITL; 2× T4 FP16 ≈ 1× T4 4-bit | `C1-*`, `C3-tp2-*` |
| **Regression gate** | `make perf-check` passes 7/7 on the production config and blocks `--enforce-eager` (p95 E2E 4.1 → 12.3 s) | [G1](docs/experiments/G1.md) |
| **`/extract` service** | 20/20 schema-valid on the first try, p95 7.0 s, F1 0.822 | `eval/results/extract_service` |

📄 [Technical report](docs/report.md) · 🧪 [Experiment notes](docs/experiments/README.md) · ✍️ [Blog series](docs/blog/outline.md) · 🎬 [Demo script](docs/demo_script.md)

### Demo

`bash scripts/demo.sh` on the 2060 Super: start vLLM, start `/extract`, send one unseen document, read the metrics.

![Terminal demo: vLLM start, /extract on an unseen document, metrics](docs/demo/demo.gif)

| `/extract` in the browser | Chat |
|---|---|
| ![Extract tab: car-rental text to JSON in 2.1 s, 1 attempt](docs/demo/ui_extract.png) | ![Chat tab](docs/demo/ui_chat.png) |

## The question

**How much real traffic can one 8 GB consumer GPU serve under production SLOs, and what does each vLLM feature buy?**

| SLO v1 | p95 TTFT | p95 ITL | p95 E2E | Other |
|---|---|---|---|---|
| W1 chat | ≤ 500 ms | ≤ 60 ms | ≤ 16 s | |
| W2 extraction | ≤ 2 s | — | ≤ 8 s | JSON valid ≥ 98% |

A run passes when ≥ 95% of requests meet every target ([bench/config.py](bench/config.py)).

```mermaid
flowchart LR
    P1["1 · Why vLLM?<br/>32× naive"] --> P2["2 · Tuning<br/>every knob costs KV"] --> P3["3 · 4B in 8 GB<br/>98.7% at 4 bits"] --> P4["4 · Service<br/>0.42 req/s at SLO"] --> P5["5 · Scaling out<br/>bandwidth, not memory"]
```

## Hardware

| Component | Spec |
|---|---|
| GPU | NVIDIA RTX 2060 Super 8 GB (Turing, sm_75), ~6.98 GiB free under WSL2 |
| CPU / RAM | Intel i7-10700 · 48 GB |
| OS | Windows 11 + WSL2 Ubuntu 24.04 |
| Stack | vLLM 0.32.0 (V1) · torch 2.13 · GuideLLM 0.8.1 · LLM Compressor 0.15.0 · lm-eval |
| Scale-out (Post 5) | Kaggle free tier: Tesla T4 16 GB and 2× T4 (PCIe), same stack ([notebooks/kaggle/](notebooks/kaggle/)) |

## Experiments

| Post | ID | Question | Headline | Note |
|:-:|---|---|---|---|
| 1 | B1 / B2 | Naive `generate()` vs vLLM? | 14.9 vs 478 tok/s at 16 streams | [B1](docs/experiments/B1.md) · [B2](docs/experiments/B2.md) |
| 1 | M1 | Where do the 8 GB go? | KV pool 23,168 tokens at util 0.80, matches the math | [M1](docs/experiments/M1.md) |
| 2 | E2.1 | `max-num-seqs` | 239 → 546 tok/s, then preemption storms | [E2.1](docs/experiments/E2.1.md) |
| 2 | E2.2 | Prefix caching | 1.20 → 2.27 req/s at 75% shared prefix | [E2.2](docs/experiments/E2.2.md) |
| 2 | E2.3 | Chunked prefill | p95 TTFT 2.80 → 1.94 s (budget 2048) | [E2.3](docs/experiments/E2.3.md) |
| 2 | E2.4 | CUDA graphs | ITL 29.6 → 10.7 ms, costs 3,088 KV tokens | [E2.4](docs/experiments/E2.4.md) |
| 2 | E2.5 | JSON-schema decoding | schema validity 74.3 → 100% | [E2.5](docs/experiments/E2.5.md) |
| 2 | E2.7 | N-gram speculative decoding | p95 E2E 5.95 → 4.87 s at 4 streams; slower alone | [E2.7](docs/experiments/E2.7.md) |
| 2 | E2.8 | Offline batch vs server | 2.00 vs 1.93 docs/s | [E2.8](docs/experiments/E2.8.md) |
| 3 | Q0 / Q1 | 4B at 4 bits | F1 0.844 vs 0.855 FP16 (98.7%) | [Q0](docs/experiments/Q0.md) · [Q1](docs/experiments/Q1.md) |
| 4 | L1 | Max rate at SLO | 0.42 req/s (2-min), < 0.36 sustained Poisson | [L1](docs/experiments/L1.md) |
| 4 | G1 | CI regression gate | catches a one-flag regression | [G1](docs/experiments/G1.md) |
| 5 | C1 / C3 | T4 16 GB, 2× T4 TP=2 | T4: 2.5× KV, but extraction fails at 0.42 req/s (ITL 1.5× slower). TP=2 halves ITL; 2× T4 FP16 ≈ 1× T4 4-bit | [C1](docs/experiments/C1.md) · [C3](docs/experiments/C3.md) |

Not run: E2.9 multi-LoRA, Q2 W8A8, Q3 AWQ, S1 7B (optional/extension). See [report §6](docs/report.md#6-lessons--limitations) for limitations.

## Quick start

**Prerequisites:** WSL2 Ubuntu 24.04 with an NVIDIA driver, [`uv`](https://github.com/astral-sh/uv), Python 3.12.

```bash
git clone https://github.com/ycheng22/hands-on-vLLM.git && cd hands-on-vLLM
cp .env.example .env          # set HF_HOME (models are cached there, never re-downloaded)
uv sync                       # CPU-only: enough for check + report
make check                    # ruff + pytest (15 tests, no GPU)
make report                   # regenerate every chart in docs/charts/ from stored results
```

Serve and query (GPU, inside WSL2):

```bash
make setup                                     # uv sync --all-groups: vLLM, GuideLLM, lm-eval, LLM Compressor
make quantize                                  # once: GPTQ W4A16 of Qwen3-4B (~15 min on the 2060)
make serve CONFIG=configs/serve/l1.yaml        # production config, :8000
make app                                       # FastAPI /extract, :8080
make smoke SMOKE_MODEL=Qwen/Qwen3-4B           # 100 requests through vLLM
make perf-check                                # G1 gate vs bench/baselines/g1.json
bash scripts/demo.sh                           # all of the above, end to end
```

Benchmarks: `make bench EXP=<ID> LAUNCH=1` starts the config from [configs/experiments.yaml](configs/experiments.yaml), drives GuideLLM, and writes `bench/results/<hardware>/<date>/<run_id>/`. Full stack with Prometheus + Grafana: `make up` (Docker; vLLM runs natively in WSL). Verified: [docs/demo/prometheus_panels.png](docs/demo/prometheus_panels.png).

## Repository structure

```
configs/        experiment registry + one vLLM YAML per experiment (serve/)
bench/          GuideLLM driver, workloads W1–W5, SLO/goodput, stored results, gate baseline
data/           seeded travel-document generator, schema, splits, scorer
eval/           extraction eval (A1), lm-eval (A2), recovery table, stored results
quantize/       calibration set + GPTQ W4A16 recipe (LLM Compressor)
analysis/       aggregation + every chart (charts.py)
app/            FastAPI /extract service + demo UI
observability/  Prometheus scrape config + Grafana dashboard
scripts/        perf_check (G1), extract_smoke, l1_knee, demo
docs/           report, experiment notes, blog outline, plans, compatibility log
```

## Milestones

- [x] **MS0** Repo scaffold · **MS1** Environment & smoke serving · **MS2** Data, schema & scorer
- [x] **MS3** Benchmark harness (GuideLLM, GPU telemetry, goodput)
- [x] **MS4** Baselines & serving experiments (B1, B2, M1, E2.1–E2.5, E2.7, E2.8)
- [x] **MS5** Quantization & accuracy (Q0, Q1)
- [x] **MS6** Capacity, service & observability (L1, G1, `/extract`)
- [x] **MS7** Packaging (README, report, headline chart, demo script)
- [x] Demo recording ([docs/demo/](docs/demo/))
- [x] C1/C3 on Kaggle T4 / 2× T4 ([notebooks/kaggle/](notebooks/kaggle/))

## Acknowledgments

[vLLM](https://github.com/vllm-project/vllm) · [GuideLLM](https://github.com/vllm-project/guidellm) · [LLM Compressor](https://github.com/vllm-project/llm-compressor) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) · [Qwen3](https://huggingface.co/Qwen) models.

## License

MIT. See [LICENSE](LICENSE).
