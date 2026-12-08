#!/usr/bin/env bash
# Q0/Q1 lm-eval on matching 100-example subsets (WSL). Q0 runs FP16 with 5 GB of weights
# offloaded to CPU, ~25 tok/s: 250 examples per task would take ~2 h, so both use --limit 100.
# Concurrency 24 keeps the KV pool (28k tokens) from preempting with 768-token answers.
#   bash bench/sessions/q0_lm.sh 2>&1 | tee /tmp/q0_lm.log
source "$(dirname "$0")/../session.sh"
EPY=$HOME/.venvs/eval/bin/python
L=bench/results/_logs/$(date +%F)

if start_server configs/serve/q0_reference.yaml $L/q0_lm.log; then
  $EPY -m eval.run_lm_eval --exp Q0 --model Qwen/Qwen3-4B --tasks gsm8k,ifeval --limit 100 --concurrency 24
  stop_server
fi
if start_server configs/serve/q1_w4a16_gptq.yaml $L/q1_lm100.log; then
  $EPY -m eval.run_lm_eval --exp Q1 --model Qwen/Qwen3-4B --tasks gsm8k,ifeval --limit 100 --concurrency 16
  stop_server
fi
$PY -m eval.recovery_table --ref Q0 --cand Q1
echo "=== Q0-LM DONE"
