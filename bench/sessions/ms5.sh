#!/usr/bin/env bash
# MS5 (WSL, all local, zero cost): calibration -> GPTQ W4A16 of Qwen3-4B on the 2060 Super ->
# Q1 serving bench + A1/A2 eval -> Q0 FP16 reference via CPU offload -> recovery table.
#   bash bench/sessions/ms5.sh 2>&1 | tee /tmp/ms5.log
source "$(dirname "$0")/../session.sh"
QPY=$HOME/.venvs/quant/bin/python
EPY=$HOME/.venvs/eval/bin/python
L=bench/results/_logs/$(date +%F)
Q1DIR=/mnt/d/huggingface_cache/local-models/Qwen3-4B-W4A16-G128
STEP=${STEP:-all}

serving_json() {  # serving_json EXP LOG -> eval/results/EXP/serving.json
  mkdir -p eval/results/$1
  $PY -c "import json,sys; from scripts.parse_startup_log import parse_vllm_startup_log as p; \
print(json.dumps(p(open(sys.argv[1]).read()), indent=2))" "$2" > eval/results/$1/serving.json
}

if [[ $STEP == all || $STEP == quant ]]; then
  $QPY -m quantize.build_calibration --model Qwen/Qwen3-4B --num-samples 256 --out quantize/calibration_set.jsonl
  $QPY -m quantize.w4a16_gptq --model Qwen/Qwen3-4B --calibration quantize/calibration_set.jsonl --out $Q1DIR \
    2>&1 | tee $L/gptq.log | grep -E "^\[gptq\]|Error|Traceback"
fi

if [[ $STEP == all || $STEP == q1 ]]; then
  if start_server configs/serve/q1_w4a16_gptq.yaml $L/q1.log; then
    serving_json Q1 $L/q1.log
    $PY -m eval.run_extraction_eval --exp Q1 --model Qwen/Qwen3-4B --split test --json-schema
    $PY -m eval.run_extraction_eval --exp Q1 --model Qwen/Qwen3-4B --split test --tag free
    $EPY -m eval.run_lm_eval --exp Q1 --model Qwen/Qwen3-4B --tasks gsm8k,ifeval --limit 250 --concurrency 16
    bench --exp Q1 --config configs/serve/q1_w4a16_gptq.yaml --workload W1 --levels sync,conc1,conc2,conc4,conc8,conc16 --server-log $L/q1.log
    bench --exp Q1 --config configs/serve/q1_w4a16_gptq.yaml --workload W2 --levels conc4 --json-schema --tag json-W2 --max-requests 200 --server-log $L/q1.log
    stop_server
  fi
fi

if [[ $STEP == all || $STEP == q0 ]]; then
  if start_server configs/serve/q0_reference.yaml $L/q0.log; then
    serving_json Q0 $L/q0.log
    $PY -m eval.run_extraction_eval --exp Q0 --model Qwen/Qwen3-4B --split test --json-schema --concurrency 32
    $PY -m eval.run_extraction_eval --exp Q0 --model Qwen/Qwen3-4B --split test --tag free --concurrency 32
    $EPY -m eval.run_lm_eval --exp Q0 --model Qwen/Qwen3-4B --tasks gsm8k,ifeval --limit 250 --concurrency 32
    stop_server
  fi
fi
$PY -m eval.recovery_table --ref Q0 --cand Q1
echo "=== MS5 DONE"
