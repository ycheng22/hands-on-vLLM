# MS4: Baselines and Serving Experiments — Implementation Plan

> **Milestone**: MS4 · Baselines and Serving Experiments  
> **Week**: 3  
> **Dependencies**: MS3  
> **Estimated effort**: ~10 hours

---

> **Scope update (2026-12-07)** — see [implementation-plan.md](../implementation-plan.md#scope-update-2026-12-07).
> - **Added (core)**: E2.7 speculative decoding (n-gram) on W1 + W2.
> - **E2.1 extended**: include a deliberate KV-overload run to show preemption (`vllm:num_preemptions_total`).
> - **Extension**: E2.3 = chunked prefill on (V1 default) vs off + `--max-num-batched-tokens` sweep; E2.4 also records startup/compile time; E2.8 offline `LLM` batch vs online server.
> - **Optional**: E2.9 multi-LoRA serving. **Removed**: E2.6 CPU offload.
> - **Acceptance add**: every run experiment has a filled `docs/experiments/<ID>.md`.
> After **each** experiment run, write `docs/experiments/<ID>.md` from the [template](../experiments/_TEMPLATE.md) and update the [blog outline](../blog/outline.md).

---

## 1. Goal and Acceptance Checks

**Goal**: Run the naive Transformers baseline (B1), vLLM baseline (B2), memory experiments (M1), and Phase 2 feature-ablation experiments (E2.1, E2.2, E2.5 — Core tier), then generate the first comparison charts from stored results.

**Acceptance checks** (from Section 11.1):
- [ ] `make report` regenerates the following charts from stored results only:
  - Naive vs vLLM throughput/latency comparison
  - KV capacity vs memory settings
  - Prefix cache on/off comparison
  - Structured output on/off comparison

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| MS3 complete — `make bench EXP=B2 SMOKE=1` works | Run the command |
| vLLM serves Qwen3-1.7B FP16 successfully | `make smoke` passes |
| GuideLLM can drive concurrent load | Verified in MS3 |
| Python matplotlib/plotly available for charts | `uv add matplotlib --group bench` |
| Monitor is on iGPU during benchmarks | Check display settings |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `bench/naive_server.py` | Streaming HF Transformers baseline server (port 8001) | New |
| `configs/serve/b1_naive.yaml` | Config for naive baseline experiment | New |
| `configs/serve/b2.yaml` | Config for vLLM baseline (verify from MS1) | Modified |
| `configs/serve/m1_*.yaml` | 9 configs for M1 sweep (3 mem-util × 3 max-model-len) | New |
| `configs/serve/e2_1_*.yaml` | 4 configs for E2.1 max-num-seqs sweep | New |
| `configs/serve/e2_2_*.yaml` | Configs for E2.2 prefix caching on/off | New |
| `configs/serve/e2_5_*.yaml` | Configs for E2.5 structured outputs on/off | New |
| `bench/workloads/` | GuideLLM scenario/prompt files for W1, W2, W3 | New |
| `analysis/charts.py` | Chart generation from stored results | New |
| `analysis/report_generator.py` | Generate report sections from charts and tables | New |
| `bench/results/` | All run result folders | New (generated) |
| `docs/report.md` | KV cache math section; initial findings | Modified |
| `docs/changelog.md` | MS4 entry | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make naive-server` | Start the Transformers baseline server on port 8001 |
| `make bench EXP=B1` | Run benchmark B1 (naive baseline) |
| `make bench EXP=B2` | Run benchmark B2 (vLLM baseline) |
| `make bench EXP=M1 LEVELS="0.70_2k 0.80_4k ..."` | Run M1 memory sweep |
| `make report` | Generate all charts from stored results |

### CLI — `bench/naive_server.py`

```
python bench/naive_server.py \
  --model Qwen/Qwen3-1.7B \
  --dtype float16 \
  --port 8001 \
  --max-tokens 256
```

Features:
- OpenAI-compatible `/v1/chat/completions` endpoint
- Streaming support (SSE)
- Single-request-at-a-time processing (sequential, no batching)
- Same model revision, chat template, decoding settings as vLLM

### CLI — `analysis/charts.py`

```
python analysis/charts.py \
  --results-dir bench/results/ \
  --output-dir docs/charts/ \
  --charts naive_vs_vllm kv_capacity prefix_cache structured_output
```

### Chart Specifications

| Chart | X-axis | Y-axis | Series |
|-------|--------|--------|--------|
| Naive vs vLLM throughput | Concurrency (1–16) | Output tokens/s | B1 (naive), B2 (vLLM) |
| Naive vs vLLM latency | Concurrency (1–16) | p95 TTFT (ms) | B1, B2 |
| KV capacity | gpu-mem-util × max-model-len | KV blocks / reported max concurrency | 9 M1 configs |
| Prefix cache | Prefix reuse share (0/25/50/75%) | p95 TTFT (ms) / req throughput | On vs Off |
| Structured output | JSON schema on/off | JSON validity (%) + E2E latency (s) | On vs Off |

---

## 5. Step-by-Step Tasks

### Step 1: Build the naive Transformers server (~60 min)
- [ ] Implement `bench/naive_server.py`:
  - Load Qwen3-1.7B with `AutoModelForCausalLM` + `AutoTokenizer`
  - FP16, same revision as vLLM config
  - FastAPI app with `/v1/chat/completions` endpoint
  - Streaming via SSE (yield tokens as generated)
  - Sequential processing (one request at a time — no batching)
  - Apply same chat template and decoding settings (temperature=0, thinking disabled)
  - Port 8001 (to coexist with vLLM on 8000)
- [ ] Test: start the server, send one request via curl
- [ ] Test: send one request via OpenAI Python client
- **Test**: Server responds with streaming tokens; matches format expected by GuideLLM

### Step 2: Create workload prompt files (~30 min)
- [ ] `bench/workloads/w1_chat.jsonl` — ~50 chat prompts, ~256 input tokens each
- [ ] `bench/workloads/w2_extraction.jsonl` — synthetic travel documents from MS2 (dev split), ~1024 input tokens
- [ ] `bench/workloads/w3_prefix.jsonl` — 800-token shared system prompt + varied short questions
- [ ] Verify token counts with the tokenizer
- **Test**: Each file loads; token counts are in expected range

### Step 3: Run B1 — Naive baseline (~60 min)
- [ ] Start naive server: `make naive-server`
- [ ] Run: `make bench EXP=B1` with concurrent levels 1, 2, 4, 8, 16
- [ ] Use workload W1
- [ ] 3 repetitions per level (interleave with B2 if possible)
- [ ] Verify results in `bench/results/rtx2060s/<date>/B1-*/`
- **Test**: All run folders have valid manifest.json, summary.json, requests.jsonl

### Step 4: Run B2 — vLLM baseline (~45 min)
- [ ] Start vLLM: `make serve CONFIG=configs/serve/b2.yaml`
- [ ] Run: `make bench EXP=B2` with concurrent levels 1, 2, 4, 8, 16
- [ ] Use workload W1
- [ ] 3 repetitions per level
- **Test**: Results show significantly higher throughput than B1 at concurrency ≥4

### Step 5: Run M1 — Memory experiments (~60 min)
- [ ] Create 9 config files varying:
  - `gpu-memory-utilization`: 0.70, 0.80, 0.90
  - `max-model-len`: 2048, 4096, 8192
- [ ] For each config:
  - Start vLLM (capture startup log)
  - Parse startup log for KV cache, blocks, max concurrency
  - Run W1 synchronous workload (quick — just need startup metrics)
  - For W4 (long context): only run where `max-model-len ≥ 4096`
- [ ] Record formula predictions vs actual from startup logs
- **Test**: 9 data points comparing formula vs logged KV allocation

### Step 6: Run E2.1 — max-num-seqs sweep (~45 min)
- [ ] Create 4 configs: `max-num-seqs` = 4, 8, 16, 32
- [ ] Run W1 concurrent sweep for each
- [ ] 3 repetitions
- [ ] Look for: where throughput saturates, where TTFT spikes, preemption counts
- **Test**: Results show a clear saturation/diminishing-returns pattern

### Step 7: Run E2.2 — Prefix caching (~45 min)
- [ ] Create configs: prefix caching on/off
- [ ] Use workload W3 (shared 800-token prefix)
- [ ] Vary prefix reuse share: 0%, 25%, 50%, 75% (by mixing prompts with/without the shared prefix)
- [ ] Constant rate load
- [ ] Measure: TTFT, request throughput, cache hit rate (from `/metrics`)
- **Test**: TTFT gains grow with higher hit rate; ~no gain at 0% reuse

### Step 8: Run E2.5 — Structured outputs (~45 min)
- [ ] Create configs: JSON-schema guided decoding on/off
- [ ] Use workload W2 (extraction) + A1 dev set (50 docs)
- [ ] Concurrent level 4
- [ ] Measure: JSON validity, field F1 (using MS2 scorer), E2E latency
- [ ] Compare: validity should be ≥98% with schema vs lower without
- **Test**: Structured output yields significantly higher JSON validity

### Step 9: Build chart generation (`analysis/charts.py`) (~60 min)
- [ ] Load all summary.json files from `bench/results/`
- [ ] Generate charts:
  - **Naive vs vLLM**: throughput and latency vs concurrency
  - **KV capacity**: heatmap or bar chart of KV blocks across M1 settings
  - **Prefix cache**: TTFT and throughput vs prefix reuse share
  - **Structured output**: validity and latency comparison
- [ ] Save as PNG to `docs/charts/`
- [ ] Use clean styling (labels, titles, legends, error bars from min-max range)
- **Test**: `python analysis/charts.py --results-dir bench/results/` generates 4+ chart files

### Step 10: Write KV cache math report section (~30 min)
- [ ] Add to `docs/report.md`:
  - KV cache formula explanation with Qwen3-1.7B numbers
  - Formula prediction vs actual from M1 startup logs
  - Explain the gap (weights, activations, CUDA context, block rounding)
  - Include the KV capacity chart
- **Test**: Report section is coherent; all numbers cite run_ids

### Step 11: Wire up `make report` and final verification (~30 min)
- [ ] `make report` = `python analysis/charts.py --results-dir bench/results/ --output-dir docs/charts/`
- [ ] Verify: `make report` regenerates all charts from stored results without requiring a running server
- [ ] Run `make check` — passes
- [ ] Update `docs/changelog.md`
- [ ] Commit
- **Test**: All acceptance checks pass

---

## 6. Key Commands and Expected Output

```bash
# Start naive server
python bench/naive_server.py --model Qwen/Qwen3-1.7B --dtype float16 --port 8001
# Expected: Server running on port 8001

# Run B1
make bench EXP=B1
# Expected: Results in bench/results/rtx2060s/<date>/B1-*/

# Run B2
make bench EXP=B2
# Expected: Results showing 3-10× higher throughput than B1 at concurrency 8

# Memory sweep
for config in configs/serve/m1_*.yaml; do
  make serve CONFIG=$config &
  sleep 30  # Wait for startup
  make bench EXP=M1 SMOKE=1
  kill %1
done

# Generate charts
make report
# Expected: docs/charts/ populated with PNG files
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| Naive server too slow for 16 concurrent streams | It's expected — that's the point of the comparison; ensure it doesn't crash |
| OOM at `gpu-memory-utilization=0.90` + `max-model-len=8192` | Record as a finding; mark as startup failure in results |
| GuideLLM concurrent mode doesn't map to expected behavior | Verify with a small test; implement custom driver if needed |
| Prefix caching flag name differs in installed vLLM | Check `vllm serve --help`; update `docs/compatibility.md` |
| Charts look bad | Use matplotlib with a clean style; iterate on aesthetics |
| Benchmarks are noisy | Close all GPU apps; 3 repetitions; interleave configs; report ranges |

---

## 8. Explicitly Out of Scope

- Extension experiments (E2.3, E2.4, E2.8) unless Core finishes early; optional E2.9
- Quantized model benchmarks (that's MS5)
- Cross-hardware comparisons (C1, C3) → MS6 extension
- The extraction service `/extract` endpoint (that's MS6)
- Production observability stack (that's MS6)
- Final polished report (that's MS7)

---

## 9. As Built (2026-12-08)

| Plan | As built | Why |
|---|---|---|
| Core only (E2.3/E2.4/E2.8 extension) | B1, B2 (3 reps), M1, E2.1, E2.2, E2.3, E2.4, E2.5, E2.7, E2.8 all run | Native WSL venv made each launch ~1 min, so extensions fit. |
| E2.9 multi-LoRA (optional) | Not run | Optional; no LoRA adapter for the extraction task. |
| Naive baseline | `bench/naive_server.py` (FastAPI + HF `generate`, global lock, SSE) | Same OpenAI API as vLLM, so GuideLLM drives both. |
| One config per experiment | 25 configs under `configs/serve/` (M1 grid, E2.1 caps + overload, E2.3 chunk sizes, ...) | Every variant is a fresh launch so startup memory is recorded. |
| Benchmarks per experiment | Session scripts `bench/sessions/ms4_{a,b}.sh`, `e2_3.sh` | One server, many runs; reproducible order. |
| W3 ~800-token prefix, W5 ~3k-token long prompts | W3 1.37k, W5 fixed after a first pass hit `max-model-len` | Travel text is ~2.2–2.4 chars/token, not 4. First E2.3 pass kept in `bench/results/_invalid/`. |
| E2.3 at 1–2 req/s | Plus a 0.25/0.5 req/s pass | W5 at 1 req/s already saturates the card (KV 99.9%). |
| Charts | `analysis/charts.py` (`make report`) | One PNG per experiment in `docs/charts/`. |

Acceptance: every run has a `summary.json` with a `run_id`; each experiment has a note in `docs/experiments/` with a chart and Mermaid diagram.
