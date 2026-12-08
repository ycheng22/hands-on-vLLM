#!/usr/bin/env bash
# After ms5.sh (WSL): Q1 lm-eval re-run (datasets were not cached the first time),
# the 1.7B FP16 A1 test-split baseline for the "4-bit 4B vs 16-bit 1.7B" comparison,
# the recovery table, then the E2.3 chunked-prefill session.
#   bash bench/sessions/ms5_followup.sh 2>&1 | tee /tmp/ms5_followup.log
source "$(dirname "$0")/../session.sh"
EPY=$HOME/.venvs/eval/bin/python
L=bench/results/_logs/$(date +%F)

if start_server configs/serve/q1_w4a16_gptq.yaml $L/q1_lm.log; then
  $EPY -m eval.run_lm_eval --exp Q1 --model Qwen/Qwen3-4B --tasks gsm8k,ifeval --limit 250 --concurrency 16
  stop_server
fi

if start_server configs/serve/b2.yaml $L/b2_a1.log; then
  $PY -m eval.run_extraction_eval --exp B2 --model Qwen/Qwen3-1.7B --split test --json-schema
  $PY -m eval.run_extraction_eval --exp B2 --model Qwen/Qwen3-1.7B --split test --tag free
  stop_server
fi

$PY -m eval.recovery_table --ref Q0 --cand Q1
echo "=== MS5-FOLLOWUP DONE"
bash "$(dirname "$0")/e2_3.sh"
