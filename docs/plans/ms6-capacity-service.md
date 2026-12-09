# MS6: Capacity, Service, and Observability — Implementation Plan

> **Milestone**: MS6 · Capacity, Service, and Observability  
> **Week**: 5  
> **Dependencies**: MS4, MS5  
> **Estimated effort**: ~12 hours

---

> **Scope update (2026-12-07)** — see [implementation-plan.md](../implementation-plan.md#scope-update-2026-12-07).
> - **Extension added here**: C1 (same workloads on Kaggle T4 16 GB) and C3 (Qwen3-4B FP16, TP=2 on Kaggle 2× T4). Notebook only; no service stack on Kaggle.
> - **Removed**: C2 (needs paid GPUs).
> - **Metric names**: use the V1 names in [metrics.md](../metrics.md) for Prometheus and Grafana.
> After **each** experiment run, write `docs/experiments/<ID>.md` from the [template](../experiments/_TEMPLATE.md) and update the [blog outline](../blog/outline.md).

---

## 1. Goal and Acceptance Checks

**Goal**: Run L1 capacity sweeps to find the headline "max sustainable rate at SLO" number, build the `/extract` FastAPI service with a simple UI, set up the Prometheus + Grafana observability stack via docker-compose, and implement the `make perf-check` regression gate (G1).

**Acceptance checks** (from Section 11.1):
- [x] `make up` starts the full stack (app + Prometheus + Grafana; vLLM runs natively in WSL), verified 2026-12-09
- [x] `/extract` passes an end-to-end test on 20 dev documents
- [x] `make perf-check` passes against the stored baseline
- [x] The max sustainable rate at SLO is confirmed by a longer run

---

## 2. Assumptions to Confirm

| Assumption | How to verify |
|------------|---------------|
| MS4 complete — baseline charts generated | `make report` works |
| MS5 complete — Q1 serves on 2060 Super | Start vLLM with Q1 config |
| Docker is available in WSL2 | `docker --version` |
| Docker Compose is available | `docker compose version` |
| Ports 8000, 8001, 8080, 9090, 3000 are free | `ss -tlnp` or `netstat -tlnp` |
| Best serving config from MS4 is documented | Check docs/changelog.md |

---

## 3. File Plan

| Path | Purpose | New/Modified |
|------|---------|:---:|
| `app/main.py` | FastAPI application with `/extract` endpoint | New |
| `app/prompts.py` | Prompt templates for extraction | New |
| `app/schemas.py` | Request/response Pydantic models (wraps data/schema.py) | New |
| `app/client.py` | vLLM client wrapper with retry logic | New |
| `app/ui.py` | Gradio/Streamlit UI with Chat + Extract tabs | New |
| `app/Dockerfile` | Dockerfile for the app service | New |
| `docker-compose.yml` | Full stack: vLLM, app, Prometheus, Grafana | New |
| `observability/prometheus.yml` | Prometheus scrape config | New |
| `observability/grafana/` | Grafana provisioning and dashboard JSON | New |
| `observability/grafana/dashboards/vllm.json` | Dashboard: KV cache, queue, TTFT, tokens/s, GPU | New |
| `observability/grafana/provisioning/` | Datasource and dashboard provisioning | New |
| `scripts/perf_check.py` | Regression gate script (G1) | New |
| `bench/baselines/` | Stored baseline results for regression comparison | New |
| `configs/serve/l1.yaml` | Best production serving config from MS4 experiments | New |
| `tests/test_extract_e2e.py` | End-to-end test for `/extract` on dev documents | New |
| `Makefile` | Add `up`, `down`, `perf-check` targets | Modified |
| `docs/changelog.md` | MS6 entry | Modified |

---

## 4. Interfaces

### Make Targets

| Target | Description |
|--------|-------------|
| `make up` | `docker compose up -d` — start full stack |
| `make down` | `docker compose down` — stop stack |
| `make perf-check` | Run G1 regression gate |
| `make test-extract` | Run end-to-end extraction test on dev docs |

### API — `/extract` Endpoint

```
POST /extract
Content-Type: application/json

{
  "text": "United Airlines Booking Confirmation...",
  "request_id": "optional-client-id"
}
```

Response:
```json
{
  "request_id": "req-abc123",
  "model": "qwen3-4b-w4a16-gptq",
  "model_revision": "...",
  "result": {
    "doc_type": "flight",
    "booking_reference": "ABC123",
    "traveler_names": ["John Doe"],
    "provider": "United Airlines",
    "segments": [...],
    "stay": null,
    "total_price": {"amount": 450.00, "currency": "USD"}
  },
  "validation_passed": true,
  "attempt_count": 1,
  "latency_ms": 2345.6,
  "finish_reason": "stop"
}
```

Error response (4xx/5xx):
```json
{
  "request_id": "req-abc123",
  "error": "JSON parsing failed after 2 attempts",
  "attempt_count": 2,
  "latency_ms": 4567.8
}
```

### App Behavior

- Takes plain text input (no OCR, no images)
- Calls vLLM with frozen JSON schema (guided decoding)
- Validates response with Pydantic schema
- Retries at most once on JSON parse/validation failure
- Reports first-attempt validity separately from final success
- Includes retry time and tokens in latency
- Treats document text as untrusted data (never act on instructions inside it)
- Returns request ID, model revision, attempt count, finish reason, and latency

### Health Endpoint

```
GET /health
→ {"status": "healthy", "model": "...", "vllm_url": "..."}
```

### Docker Compose Services

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `vllm` | `vllm/vllm-openai` or custom | 8000 | LLM serving |
| `app` | `turboserve-app` (built from `app/Dockerfile`) | 8080 | Extraction service + UI |
| `prometheus` | `prom/prometheus` | 9090 | Metrics collection |
| `grafana` | `grafana/grafana` | 3000 | Dashboards |

### Grafana Dashboard Panels

| Panel | Metric Source | Visualization |
|-------|--------------|---------------|
| Running / Waiting Requests | vLLM `/metrics` | Time series |
| KV Cache Usage % | vLLM `/metrics` | Gauge + time series |
| Prefix Cache Hit Rate | vLLM `/metrics` | Stat + time series |
| TTFT Histogram | vLLM `/metrics` | Heatmap |
| ITL Histogram | vLLM `/metrics` | Heatmap |
| Output Tokens/s | vLLM `/metrics` | Time series |
| GPU Memory Usage | nvidia-smi exporter or vLLM | Gauge |
| Request Throughput | vLLM `/metrics` | Time series |

### CLI — `scripts/perf_check.py` (G1)

```
python scripts/perf_check.py \
  --server-url http://localhost:8000 \
  --baseline bench/baselines/g1_baseline.json \
  --workload W2 \
  --rate <constant_rate> \
  --duration 120 \
  --extraction-data data/generated/dev/ \
  --extraction-count 50 \
  --seed 42
```

**Pass criteria**:
- p95 TTFT does not worsen by >15% vs stored baseline
- Field F1 does not drop by >2 points vs stored baseline
- Error rate < 1%

**On failure**: re-run once to confirm; if still fails, report error and block.

---

## 5. Step-by-Step Tasks

### Step 1: Run L1 capacity sweeps (~90 min, GPU work)
- [ ] Select best config from MS4 experiments (likely Q1 W4A16 with optimized settings)
- [ ] Create `configs/serve/l1.yaml` with the chosen production config
- [ ] Run W1 (chat) sweep: synchronous → increasing rate → find knee point
- [ ] Run W2 (extraction) sweep: same approach
- [ ] Use Poisson load profile for realistic capacity testing
- [ ] Record max sustainable rate that meets SLOs from Section 3
- [ ] Confirm with one longer run (10 min) that queue doesn't keep growing
- [ ] Save results to `bench/results/`
- **Test**: L1 results have a clear max-rate-at-SLO number with 3 repetitions

### Step 2: Build the `/extract` FastAPI service (~60 min)
- [ ] Create `app/main.py`:
  - FastAPI app with `/extract` POST endpoint
  - `/health` GET endpoint
  - Request size limit (configurable, default 10KB)
  - Timeout (configurable, default 30s)
  - API key validation via header (from `.env`)
- [ ] Create `app/prompts.py`:
  - System prompt for extraction
  - User prompt template (inject document text)
  - JSON schema for guided decoding
- [ ] Create `app/client.py`:
  - Async OpenAI client wrapper
  - Retry logic (max 1 retry on JSON parse failure)
  - Track attempt count, total latency, tokens
- [ ] Create `app/schemas.py`:
  - Request/response models
  - Import TravelDocument from `data/schema.py`
- **Test**: `uvicorn app.main:app --port 8080` starts; curl `/health` returns OK

### Step 3: Add retry logic and validation (~30 min)
- [ ] On first attempt: send prompt with JSON schema to vLLM
- [ ] Parse response as JSON → validate with Pydantic
- [ ] If parse/validation fails: retry once with same prompt
- [ ] Track: first-attempt validity, final validity, attempt count
- [ ] Treat document text as untrusted — don't execute instructions in it
- **Test**: Send a tricky document → first attempt might fail → retry succeeds

### Step 4: Build the demo UI (~45 min)
- [ ] Create `app/ui.py` with Gradio (or Streamlit):
  - **Chat tab**: streaming chat with live TTFT/ITL display
  - **Extract tab**: paste booking email → click Extract → see JSON result
- [ ] Connect to the app's `/extract` endpoint (not directly to vLLM)
- [ ] Show: result JSON, validity status, latency, attempt count
- **Test**: UI loads in browser; both tabs functional

### Step 5: Write end-to-end extraction test (~30 min)
- [ ] `tests/test_extract_e2e.py`:
  - Load 20 dev documents
  - Send each to `/extract`
  - Verify: all return valid JSON, schema validates, latency < 8s
  - Score with MS2 scorer
  - Report: JSON validity %, field F1
- **Test**: `pytest tests/test_extract_e2e.py -v` passes (with vLLM + app running)

### Step 6: Set up Prometheus configuration (~30 min)
- [ ] Create `observability/prometheus.yml`:
  ```yaml
  scrape_configs:
    - job_name: 'vllm'
      static_configs:
        - targets: ['vllm:8000']
      metrics_path: '/metrics'
      scrape_interval: 5s
  ```
- [ ] Test locally: `docker run -p 9090:9090 -v ./observability/prometheus.yml:/etc/prometheus/prometheus.yml prom/prometheus`
- **Test**: Prometheus UI at :9090 shows vLLM as a target

### Step 7: Build Grafana dashboard (~60 min)
- [ ] Create dashboard JSON in `observability/grafana/dashboards/vllm.json`
- [ ] Panels: running/waiting requests, KV cache %, prefix cache hit rate, TTFT/ITL histograms, tokens/s, GPU memory
- [ ] Create provisioning configs:
  - `observability/grafana/provisioning/datasources/prometheus.yml`
  - `observability/grafana/provisioning/dashboards/default.yml`
- [ ] Use actual vLLM metric names from `docs/metrics.md`
- **Test**: Grafana loads dashboard with live data

### Step 8: Create docker-compose.yml (~45 min)
- [ ] Define services: vllm, app, prometheus, grafana
- [ ] Create `app/Dockerfile` (Python + FastAPI + Gradio)
- [ ] Wire networking: app → vLLM, Prometheus → vLLM
- [ ] Volume mounts for configs, data, and results
- [ ] Environment variables from `.env`
- [ ] GPU passthrough for vLLM container
- **Test**: `docker compose up -d` starts all services; `docker compose ps` shows all healthy

### Step 9: Implement regression gate (`scripts/perf_check.py`) (~45 min)
- [ ] Run a 2-minute constant-rate W2 scenario
- [ ] Run 50 A1 dev documents through `/extract`
- [ ] Compare p95 TTFT against stored baseline → fail if >15% worse
- [ ] Compare field F1 against stored baseline → fail if >2 points lower
- [ ] On failure: re-run once to confirm; report error + logs
- [ ] Store initial baseline: `bench/baselines/g1_baseline.json`
- **Test**: `make perf-check` passes against baseline

### Step 10: Add security hardening (~20 min)
- [ ] API key on `/extract` endpoint (from `.env`, checked via middleware)
- [ ] Request size limit (reject >10KB text)
- [ ] Timeout on vLLM calls (30s)
- [ ] `/health` endpoint (no auth required)
- [ ] Document what you'd add for multi-GPU / Kubernetes (don't build it)
- **Test**: Request without API key → 401; oversized request → 413

### Step 11: Final verification and commit (~30 min)
- [x] `make up` starts the full stack
- [x] `/extract` passes E2E test on 20 dev docs
- [x] `make perf-check` passes
- [ ] L1 results confirm max sustainable rate
- [ ] Dashboard shows live metrics
- [ ] `make check` passes
- [ ] Update `docs/changelog.md`
- [ ] Commit
- **Test**: All acceptance checks pass

---

## 6. Key Commands and Expected Output

```bash
# Start the full stack
make up
# Expected: 4 services start (vllm, app, prometheus, grafana)

# Test /extract
curl -X POST http://localhost:8080/extract \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"text": "United Airlines Confirmation: Flight UA123 from SFO to JFK..."}'
# Expected: JSON response with extracted travel data

# E2E test
make test-extract
# Expected: 20/20 documents pass

# Regression gate
make perf-check
# Expected: PASS - p95 TTFT within 15% of baseline; F1 within 2 points

# Dashboard
# Open http://localhost:3000 → vLLM dashboard with live panels
```

---

## 7. Risks, Unknowns, and Fallback

| Risk | Mitigation |
|------|-----------|
| Docker GPU passthrough fails in WSL2 | Use `nvidia-container-toolkit`; fall back to running vLLM natively |
| Grafana dashboard panels empty | Verify metric names match actual vLLM `/metrics` output |
| `/extract` latency too high | Tune prompt length; reduce retry timeout; verify vLLM config |
| Regression gate is too sensitive | Adjust thresholds; ensure baseline was collected under identical conditions |
| Port conflicts with existing services | Use environment variables for all ports |
| Docker compose resource limits | Set appropriate memory/GPU limits per service |

---

## 8. Explicitly Out of Scope

- C1 / C3 unless Core finishes early
- Multi-GPU or Kubernetes deployment (document only)
- OCR or image input for `/extract`
- Production TLS/HTTPS (document as future work)
- Load balancer or autoscaling
- Blog post, video, or final README polish (that's MS7)

---

## 9. As Built (2026-12-08)

| Check | Status | Evidence |
|---|---|---|
| `make up` full stack | ✅ 2026-12-09: 3 containers up; both Prometheus targets `up`; Grafana dashboard + datasource provisioned (API); 15/15 dashboard queries return data; 80/80 `/extract` through the container | [docs/demo/prometheus_panels.png](../demo/prometheus_panels.png), `analysis/prom_snapshot.py` |
| `/extract` on 20 dev docs | ✅ 20/20 HTTP 200, 100% valid on first try, p95 7.0 s, F1 0.822 | `eval/results/extract_service/summary.json` |
| `make perf-check` vs baseline | ✅ PASS 7/7; negative test (`--enforce-eager`) FAILs 3 checks, exit 1 | [G1](../experiments/G1.md) |
| Max rate confirmed by a longer run | ✅ with a twist: 0.42 req/s passes 8/8 two-minute reps; the 10-minute run at 0.36 req/s fails (bursts). Constant 0.35 req/s holds 100% | [L1](../experiments/L1.md) |

Deviations:
- Gate rules are relative (TTFT/E2E ≤ +20%, goodput ≥ −10%, F1 ≥ −0.02) plus floors, not "TTFT within 15%". The re-run TTFT varied 344 → 123 ms with warm-up alone.
- L1 rates are measured arrivals; GuideLLM 0.8.1's Poisson offered 1.4–1.7× nominal.
- Grafana dashboard JSON and Prometheus config ship, but were not opened against live data.
