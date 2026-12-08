#!/usr/bin/env bash
# G1 negative test (WSL): serve the regression config (l1 + --enforce-eager) and run the gate
# against the stored baseline. Expected: exit 1 (FAIL).
#   bash bench/sessions/g1_negative.sh 2>&1 | tee /tmp/g1_negative.log
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)
CFG=configs/serve/g1_regression_eager.yaml
start_server $CFG $L/g1_negative.log || exit 1
$PY -m scripts.perf_check --config $CFG --model Qwen/Qwen3-4B --rate 0.35 \
  --work-dir bench/results/_gate_negative
echo "[g1-negative] gate exit=$? (expected 1)"
stop_server
echo "=== G1-NEGATIVE DONE"
