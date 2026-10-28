# Metrics Definitions & Mapping Matrix

> **Status**: Stub — defines terminology and mapping between conceptual metrics, vLLM Prometheus metrics, GuideLLM outputs, and SLO evaluation criteria.

---

## 1. Core Latency & Throughput Metrics

| Conceptual Metric | Symbol / Unit | vLLM Prometheus Metric | GuideLLM Field | Definition & Target SLO |
|-------------------|---------------|------------------------|----------------|--------------------------|
| **Time to First Token** | TTFT (ms) | `vllm:time_to_first_token_seconds` | `ttft_ms` | Latency from prompt ingestion to first token emitted. Chat SLO p95 ≤ 500 ms; Extraction SLO p95 ≤ 2000 ms. |
| **Inter-Token Latency** | ITL (ms) | `vllm:time_per_output_token_seconds` | `itl_ms` | Time between consecutive output tokens during generation. Chat SLO p95 ≤ 60 ms. |
| **End-to-End Latency** | E2E (s) | `vllm:request_latency_seconds` | `latency_s` | Total round-trip time for request completion. Chat SLO p95 ≤ 16 s; Extraction SLO p95 ≤ 8 s. |
| **Request Throughput** | Req/s | `rate(vllm:request_success_total[1m])` | `requests_per_second` | Total successful requests serviced per second. |
| **Output Token Throughput** | Tok/s | `rate(vllm:prompt_tokens_total[1m])` | `output_tokens_per_second` | Generation rate across all concurrent streams. |
| **Goodput** | Req/s | Computed from request logs | `goodput_at_slo` | Requests per second that satisfy **all** applicable SLO thresholds (TTFT, ITL, E2E, Error Rate). |

---

## 2. Resource & GPU Metrics

| Metric | Symbol / Unit | Exporter Source | Target Constraint (8GB) |
|--------|---------------|-----------------|--------------------------|
| **Peak VRAM Usage** | MB / % | `nvidia-smi` / DCGM / cAdvisor | Maximum 8,192 MB (hard ceiling) |
| **KV Cache Allocation** | Blocks / MB | `vllm:gpu_cache_usage_factor` | Target ≥ 500 blocks for concurrency ≥ 8 |
| **Preemption Count** | Count | `vllm:num_preemptions_total` | Must remain 0 under sustainable load |
| **Prefix Cache Hit Rate**| % | `vllm:prefix_cache_hit_rate` | Measured across shared system prompt reuse |

---

## 3. Extraction Accuracy Metrics (Workload A1)

| Metric | Symbol / Range | Calculation Method | Acceptance Gate |
|--------|----------------|--------------------|-----------------|
| **JSON Validity Rate** | % [0-100] | Valid JSON outputs / Total requests | ≥ 98% (Phase 2 & 5) |
| **Field F1 Score** | F1 [0.0-1.0] | Precision & Recall per field against gold labels | ≥ 0.90 baseline |
| **Micro F1 Score** | F1 [0.0-1.0] | Global F1 across all extracted slots | Gate: regression ≤ 2 pts |
| **Exact Match Rate** | % [0-100] | Fraction of documents where all fields match gold | Diagnostic metric |
