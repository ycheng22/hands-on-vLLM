# Metrics Definitions & Mapping Matrix

> **Status**: Metric names verified against vLLM 0.32.0 (V1 engine) source, 2026-12-07.
> Prometheus counters are exported with a `_total` suffix; histograms with `_bucket` / `_sum` / `_count`.

---

## 1. Latency & Throughput

| Metric | Unit | vLLM Prometheus metric | GuideLLM field | SLO |
|--------|------|------------------------|----------------|-----|
| **TTFT** | ms | `vllm:time_to_first_token_seconds` (histogram) | `ttft_ms` | Chat p95 ≤ 500 ms · Extraction p95 ≤ 2000 ms |
| **ITL** | ms | `vllm:inter_token_latency_seconds` (histogram) | `itl_ms` | Chat p95 ≤ 60 ms |
| **E2E latency** | s | `vllm:e2e_request_latency_seconds` (histogram) | `latency_s` | Chat p95 ≤ 16 s · Extraction p95 ≤ 8 s |
| **Queue time** | s | `vllm:request_queue_time_seconds` (histogram) | — | Diagnostic |
| **Request throughput** | req/s | `rate(vllm:request_success_total[1m])` | `requests_per_second` | — |
| **Output token throughput** | tok/s | `rate(vllm:generation_tokens_total[1m])` | `output_tokens_per_second` | — |
| **Prompt token throughput** | tok/s | `rate(vllm:prompt_tokens_total[1m])` | — | — |
| **Goodput** | req/s | Computed from per-request logs | `goodput_at_slo` | Requests meeting **all** SLOs |

## 2. Engine, Memory & GPU

| Metric | Unit | Source | Target (8 GB) |
|--------|------|--------|---------------|
| **Peak VRAM** | MiB | `nvidia-smi` | ≤ 8,192 MiB hard ceiling |
| **KV cache usage** | 0–1 | `vllm:kv_cache_usage_perc` (gauge) | < 0.95 at sustainable load |
| **KV capacity** | blocks / tokens | Startup log (`scripts/parse_startup_log.py`) | Recorded per config |
| **Running / waiting requests** | count | `vllm:num_requests_running`, `vllm:num_requests_waiting` | Waiting ≈ 0 below the knee |
| **Preemptions** | count | `vllm:num_preemptions_total` | 0 at sustainable load |
| **Prefix cache hit rate** | % | `rate(vllm:prefix_cache_hits_total)` / `rate(vllm:prefix_cache_queries_total)` | Measured (E2.2) |
| **Spec-decode acceptance** | % | `vllm:spec_decode_num_accepted_tokens_total` / `vllm:spec_decode_num_draft_tokens_total` | Measured (E2.7) |
| **Mean accepted length** | tokens | accepted tokens / `vllm:spec_decode_num_drafts_total` + 1 | Measured (E2.7) |

## 3. Extraction Accuracy (Workload A1)

| Metric | Range | Calculation | Gate |
|--------|-------|-------------|------|
| **JSON validity** | % | Valid JSON / total | ≥ 98% |
| **Field F1** | 0–1 | Per-field precision/recall vs gold | ≥ 0.90 baseline |
| **Micro F1** | 0–1 | F1 over all slots | Regression ≤ 2 pts (G1) |
| **Exact match** | % | Docs with all fields correct | Diagnostic |
| **Recovery** | % | Quantized score / FP16 reference (Q0) | ≥ 95% |

## 4. Harness Field Mapping (MS3)

GuideLLM 0.8.1 JSON report → `requests.jsonl` / `summary.json` (see `bench/guidellm_runner.py`).

| Harness field | GuideLLM 0.8.1 per-request field | Notes |
|---|---|---|
| `ttft_ms` | `time_to_first_token_ms` | |
| `itl_ms` | `inter_token_latency_ms` | = (e2e − ttft) / (out − 1), checked by hand |
| `e2e_s` | `request_latency` | |
| `input_tokens` / `output_tokens` | `prompt_tokens` / `output_tokens` | |
| `send_time`, `first_token_time`, `last_token_time` | `request_start_time`, `info.timings.first_token_iteration`, `info.timings.last_token_iteration` | ISO UTC |
| `status` | bucket `successful` / `errored` / `incomplete` | incomplete = cut by the time limit; excluded from the summary |
| `outputs.jsonl` (W2 only) | `output` + user message from `request_args` | scored with `data/scorer.py` |

| `summary.json` field | Source |
|---|---|
| `ttft_*`, `itl_*`, `e2e_*` p50/p95/p99 | per-request records, linear-interpolated percentiles |
| `goodput_rps` | requests passing **all** SLO deadlines ÷ GuideLLM benchmark `duration` |
| `slo_pass` | p95 TTFT/ITL/E2E within SLO v1 and error rate < 1% |
| `peak_vram_mib`, `mean_gpu_util_pct` | `gpu.csv` (nvidia-smi, 1 s) |
| `peak_kv_usage_pct`, `peak_running`, `peak_waiting`, `waiting_slope_per_s` | `metrics_timeseries.csv` (gauges polled each 1 s) |
| `preemptions`, `prefix_cache_hit_rate`, `spec_acceptance_rate`, `spec_mean_accepted_len`, `mean_queue_time_ms` | `/metrics` counter diff, `metrics_snapshot.json` (before/after) |
| `json_validity_pct`, `schema_validity_pct`, `micro_f1`, `exact_match_pct`, `fenced_pct` | W2 outputs vs gold labels |
