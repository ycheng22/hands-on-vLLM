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

## Cheatsheet: every term in one place

Every term and technique from the lab, in the order you meet them. The number is the part of the [blog series](docs/blog/outline.md) where each one first matters.

### The basics

- **LLM (large language model):** a model that writes text by predicting what comes next. *(1)*
- **Inference and serving:** running a trained model, and doing it for many users at once. *(1)*
- **vLLM (V1 engine):** the open-source serving engine this lab is about. V1 is the current design of its core. *(1)*
- **Token:** the small piece of text a model reads and writes. *(1)*
- **Parameters (weights):** the numbers a model has learned. 1.7B means 1.7 billion of them. *(1)*
- **Precision (FP16):** how many bits each number takes. FP16 is 16 bits, or 2 bytes. `--dtype half` asks for it. *(1)*
- **BF16:** another 16-bit format. Our GPU generation doesn't support it in hardware, so we use FP16. *(1)*
- **Prompt and chat template:** your text, and the wrapper that marks who said what. *(1)*
- **System prompt:** the standing instructions that come before the user's text. *(2)*
- **Thinking mode:** Qwen3 can reason in writing before it answers. We switched it off everywhere. *(1)*
- **Temperature 0 (greedy decoding):** always pick the most likely token, so runs can be compared. *(1)*
- **OpenAI-compatible API:** vLLM accepts the same requests as OpenAI's API, so existing clients work. *(1)*
- **Streaming (server-sent events):** sending tokens to the user as they are written. *(1)*

### How an answer is made

- **Prefill:** the first phase, reading the whole prompt. *(1)*
- **Decode:** the second phase, writing one token at a time. *(1)*
- **Attention:** how the model looks back at earlier tokens. TRITON_ATTN is the attention code that vLLM picked for our card. *(1)*
- **Logits:** the score the model gives every possible next token. *(2)*
- **KV cache:** the model's saved notes (keys and values) on every token so far. *(1)*
- **KV cache per token:** 2 x layers x KV heads x head size x bytes. 112 KiB for our 1.7B model, 144 KiB for the 4B. *(1)*
- **KV block:** the unit vLLM stores notes in, 16 tokens in our version. *(1)*
- **PagedAttention:** storing the KV cache in blocks, so a request takes only what it uses. *(1)*
- **KV pool (KV capacity):** all the cache that is left after weights and working space, counted in tokens. *(1)*
- **Memory-bound:** limited by how fast weights can be read, not by how fast the GPU can calculate. *(1)*

### Measuring speed

- **TTFT (time to first token):** the wait before anything appears. *(1)*
- **ITL (inter-token latency):** the gap between tokens after that. *(1)*
- **E2E (end-to-end latency):** the time for the whole answer. *(1)*
- **Queue time:** how long a request waits before the engine starts on it. *(2)*
- **Percentiles (p50, p95, p99):** p95 is the time that 95% of requests stayed under. p50 is the middle one. *(1)*
- **Tail latency:** the slowest few requests, which an average hides. *(1)*
- **Throughput:** tokens or requests finished per second, late ones included. *(1)*
- **SLO (service level objective):** the time limits we promise to meet. *(1)*
- **Goodput:** requests per second that met every limit. *(1)*
- **SLO attainment:** the share of requests that met every limit. We need 95%. *(4)*
- **Concurrency (streams):** how many requests are in progress at once. *(1)*
- **Synchronous run:** one request at a time, the calmest test there is. *(1)*
- **GPU utilization:** the share of time the GPU is doing anything. It read about 92% with one user, so it says little about spare room. *(1)*

### The engine at work

- **Naive server:** `generate()` behind a web address, one request at a time. *(1)*
- **Batching:** serving several requests in one pass over the weights. *(1)*
- **Continuous batching:** requests join and leave the batch at every step. *(1)*
- **Scheduler:** the part of vLLM that decides what goes into the next step. *(2)*
- **Engine step:** one pass of the model that gives each running request its next token. *(1)*
- **Kernel:** a small program that runs on the GPU. *(2)*
- **Fused kernels:** several small GPU programs merged into one. *(1)*
- **`gpu-memory-utilization`:** the share of the card that vLLM may use. We ended up at 0.85. *(1)*
- **`max-model-len`:** the longest conversation allowed, prompt and answer together. *(1)*
- **Out of memory (OOM):** asking the GPU for more memory than it has. The program stops. *(1)*
- **Startup log:** where vLLM prints the size of the KV pool. The same setup gave us between 13,000 and 25,000 tokens, so read it every time. *(1)*
- **Peak activation memory:** the working space for one step, measured at startup. *(1)*
- **Cold and warm start:** a first launch that has to compile code, and a later one that reuses it. *(1)*
- **Warm-up:** a few throwaway requests before measuring. *(1)*

### Settings and features

- **`max-num-seqs`:** the cap on requests that run together. *(2)*
- **Preemption (recompute):** throwing out a running request to free cache, then computing it again later. *(2)*
- **Automatic prefix caching (APC):** reusing cached blocks for prompts that start the same way. *(2)*
- **Block hash:** a fingerprint of a block and everything before it, used to find a match. *(2)*
- **Cache hit rate:** the share of prompt tokens found in the cache. *(2)*
- **Chunked prefill:** reading a long prompt in pieces, so other requests keep moving. *(2)*
- **`max-num-batched-tokens`:** the token budget for one step. *(2)*
- **CUDA graphs:** a recorded GPU step that can be replayed with one command. *(2)*
- **Eager mode (`--enforce-eager`):** no recording and no compiling. Slower, but it leaves more cache. *(2)*
- **torch.compile:** PyTorch's tool for turning model code into faster code. *(2)*
- **Structured outputs (guided decoding):** blocking every token that would break a given format. *(2)*
- **JSON schema:** the description of the fields and types an answer must have. *(2)*
- **xgrammar:** the library that turns a schema into a list of allowed tokens at each step. *(2)*
- **Valid JSON and schema-valid:** it can be parsed, and it also has the right fields and formats. *(2)*
- **Speculative decoding:** guess a few tokens, then check them all in one step. *(2)*
- **N-gram speculation (prompt lookup):** guess by copying what followed the same words in the prompt. *(2)*
- **Draft model:** a small second model that does the guessing. N-gram speculation needs none. *(2)*
- **Acceptance rate:** the share of guesses that were right. *(2)*
- **Offline inference (`LLM` class):** giving vLLM a list of prompts in Python, with no server. *(2)*

### Shrinking the model

- **Quantization:** storing numbers with fewer bits. *(3)*
- **Weight-only quantization:** shrinking the weights and leaving the calculations at 16 bits. *(3)*
- **W4A16 (INT4):** weights in 4 bits, calculations in 16. *(3)*
- **GPTQ:** rounds weights layer by layer, and passes each error on to the weights that are still to be rounded. *(3)*
- **Calibration set:** sample prompts that show GPTQ which errors matter. Ours has 256. *(3)*
- **UltraChat:** the public chat data that half of our sample prompts come from. *(3)*
- **Group size:** how many weights share one scale, here 128. *(3)*
- **Dampening:** a small number that keeps GPTQ's math stable. *(3)*
- **`lm_head`:** the last layer, which picks the token. We left it at 16 bits. *(3)*
- **LLM Compressor:** the tool that ran GPTQ for us. *(3)*
- **Marlin:** the GPU code in vLLM that unpacks 4-bit weights as it calculates. *(3)*
- **CPU offload (`--cpu-offload-gb`):** keeping some weights in PC memory and copying them over at every step. Slow, but it fits. *(3)*
- **PCIe:** the connection between the GPU and the rest of the PC, and between our two T4s. *(3)*

### Measuring quality

- **Information extraction:** pulling set fields out of free text. *(2)*
- **Synthetic data:** made-up documents from a generator, so the right answers are known. *(2)*
- **Seed:** the starting number that makes random data come out the same every time. *(2)*
- **Distractors and negatives:** misleading amounts in a document, and documents that hold no booking at all. *(2)*
- **Data splits:** separate documents for calibration (256), development (50) and testing (150), with different layouts in each. *(3)*
- **Ground truth (gold labels):** the correct answers that we score against. *(2)*
- **Precision, recall and F1:** how many found details are right, how many right details were found, and one score for both. *(2)*
- **Micro-F1:** F1 over all fields of all documents together. *(2)*
- **Exact match:** the share of documents with no mistake at all. *(3)*
- **Reference and recovery:** the original model's score, and the share of it that the small version keeps. *(3)*
- **A1 and A2:** the lab's two quality tests, travel documents and general skills. *(3)*
- **lm-eval:** a standard tool for testing models, used for A2. *(3)*
- **GSM8K and IFEval:** school math problems, and a test of following instructions to the letter. *(3)*
- **Paired comparison (McNemar test):** comparing two models question by question, to see whether a gap is more than luck. *(3)*
- **Confidence interval:** the range the true value plausibly lies in. With 100 questions it is wide. *(3)*

### Traffic and capacity

- **GuideLLM:** the tool that sends traffic and times the answers. *(1)*
- **Workload (W1 to W5):** the kind of request being sent: chat, extraction, a shared opening, long prompts, and a mix of long and short. *(1)*
- **Fixed output length:** making every answer equally long, so that speeds compare fairly. *(1)*
- **Arrival rate:** how many requests come in each second. *(4)*
- **Constant and Poisson arrivals:** evenly spaced, and at random moments as real users come. *(4)*
- **Offered and measured rate:** what you asked the tool to send, and what it really sent. *(4)*
- **Burst:** many requests in a short time. *(4)*
- **Knee:** the rate after which on-time answers fall away. *(4)*
- **Capacity envelope:** what a setup can take at different rates, traffic patterns and durations. *(4)*
- **Repetition:** running the same test again. Use new prompts, or you measure the cache. *(4)*

### Running it as a service

- **FastAPI and Pydantic:** the web framework, and the library that checks the JSON. *(4)*
- **Endpoint:** one address of a service. Ours is `/extract`. *(4)*
- **Retry:** asking the model once more when an answer fails the check. *(4)*
- **Prometheus and Grafana:** one collects measurements, the other draws them. *(4)*
- **Counter, gauge and histogram:** a number that only grows, one that goes up and down, and a spread of values. *(4)*
- **Running and waiting requests:** two gauges to watch. A growing waiting line means trouble. *(4)*
- **Docker Compose:** starts the service and its dashboards together. *(4)*
- **Regression gate:** a check that blocks a change when speed or quality drops. *(4)*
- **Baseline:** the saved numbers that a new run is compared with. *(4)*
- **Negative test:** breaking something on purpose, to see whether the gate notices. *(4)*
- **Run ID and manifest:** a name for each run, and a record of its versions and settings. *(1)*

### More hardware

- **VRAM:** the GPU's own memory. *(1)*
- **Turing (compute capability 7.5):** NVIDIA's GPU generation from 2018. Both our card and the T4 belong to it. *(1)*
- **WSL2:** Linux running inside Windows, which is how our card ran vLLM. *(1)*
- **Memory bandwidth:** how many gigabytes the GPU can read each second. On paper, 448 for our card and 320 for a T4. *(5)*
- **Tensor parallelism (`--tensor-parallel-size`):** splitting every layer across GPUs. TP=2 means two GPUs. *(5)*
- **All-reduce:** the step in which GPUs add up their partial results. *(5)*
- **NCCL and NVLink:** NVIDIA's library for that step, and a fast cable for it. Our T4 pair had no NVLink. *(5)*
- **Kaggle:** a site that lends out GPUs for free, where we ran the T4 tests. *(5)*

### Planned, but not run yet

- **AWQ:** another way to round to 4 bits. We used a ready-made AWQ model only to check that the setup worked. *(3)*
- **W8A8 and SmoothQuant:** 8 bits for both weights and calculations, and a method that prepares a model for it. *(3)*
- **Multi-LoRA:** serving several small add-ons on top of one shared model. *(2)*

## Acknowledgments

[vLLM](https://github.com/vllm-project/vllm) · [GuideLLM](https://github.com/vllm-project/guidellm) · [LLM Compressor](https://github.com/vllm-project/llm-compressor) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) · [Qwen3](https://huggingface.co/Qwen) models.

## License

MIT. See [LICENSE](LICENSE).
