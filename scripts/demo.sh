#!/usr/bin/env bash
# 3-minute demo (WSL): production vLLM config -> /extract app -> one document -> metrics.
#   bash scripts/demo.sh            # Ctrl-C stops everything
# Optional dashboards: run `make up` on Windows (Docker Desktop) for Prometheus :9090 and
# Grafana :3000; they scrape vLLM and the app on host.docker.internal.
source "$(dirname "$0")/../bench/session.sh"
L=bench/results/_logs/demo
APP_PID=""
cleanup() { [ -n "$APP_PID" ] && kill -INT -- "-$APP_PID" 2>/dev/null; stop_server; }
trap cleanup EXIT INT

echo "== 1. vLLM: Qwen3-4B W4A16 GPTQ on an 8 GB RTX 2060 Super (configs/serve/l1.yaml)"
start_server configs/serve/l1.yaml $L/vllm.log || exit 1
grep -E "Model loading took|GPU KV cache size" $L/vllm.log | sed 's/^.*\] //'

echo "== 2. /extract service on :8080 (JSON-schema decoding, Pydantic validation, 1 retry)"
VLLM_URL=http://localhost:8000 VLLM_MODEL=Qwen/Qwen3-4B setsid $PY -m uvicorn app.main:app \
  --host 127.0.0.1 --port 8080 > $L/app.log 2>&1 &
APP_PID=$!
for _ in $(seq 1 30); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
curl -s localhost:8080/health; echo

echo "== 3. One unseen test document in, validated JSON out"
DOC=$($PY -c "import json; print(json.loads(open('data/generated/test/data.jsonl').readline())['text'])")
echo "$DOC" | head -n 12; echo "   ..."
$PY -c "import json,sys; print(json.dumps({'text': sys.stdin.read()}))" <<<"$DOC" |
  curl -s localhost:8080/extract -H 'Content-Type: application/json' -d @- |
  $PY -m json.tool | head -n 40

echo "== 4. Metrics: app counters and vLLM engine gauges"
curl -s localhost:8080/metrics | grep -E "^extract_(requests|attempts)_total"
curl -s localhost:8000/metrics | grep -E "^vllm:(num_requests_running|kv_cache_usage_perc|prefix_cache_hits_total)" | head -n 4

echo "== UI: http://localhost:8080/  (Ctrl-C to stop)"
[ -n "${DEMO_NO_WAIT:-}" ] || wait "$APP_PID"  # DEMO_NO_WAIT=1: exit after step 4 (recording)
