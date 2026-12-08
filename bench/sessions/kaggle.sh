#!/usr/bin/env bash
# Kaggle (GPU T4 x2): C1 cross-hardware + C3 tensor parallel + Q0 accuracy cross-check.
# Run by notebooks/kaggle/run_c1_c3.py after it installs the pinned stack and pre-downloads
# models (HF_HOME, BENCH_PY set by the driver). Same harness and levels as the local runs.
#   S1  C1 b2      1.7B FP16, one T4      W1 sync, conc1-16         vs B2 (2060 Super)
#   S2  C1 W1/W2   Q1 4B W4A16, one T4    L1 Poisson sweep + reps   vs L1
#   S3  C1 fp16    4B FP16, one T4        W1 conc + Poisson; Q0-t4 extraction F1
#   S4  C3 tp2     4B FP16, 2x T4 TP=2    W1 conc + Poisson         vs S3
#   STEPS="S1 S2 S3 S4" bash bench/sessions/kaggle.sh
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)
STEPS=${STEPS:-S1 S2 S3 S4}
W2="--workload W2 --json-schema --max-requests 100000"
CONC="sync,conc4,conc8,conc16"
RATES="poisson:0.25,poisson:0.35,poisson:0.5,poisson:0.75"
has() { [[ " $STEPS " == *" $1 "* ]]; }

export CUDA_VISIBLE_DEVICES=0
if has S1; then
  start_server configs/serve/c1_t4_comparison.yaml $L/c1_b2.log && {
    bench --exp C1 --model Qwen/Qwen3-1.7B --precision fp16 --config configs/serve/c1_t4_comparison.yaml \
      --workload W1 --tag b2 --levels sync,conc1,conc2,conc4,conc8,conc16 --server-log $L/c1_b2.log
    stop_server; }
fi

if has S2; then
  CFG=configs/serve/c1_t4_q1.yaml
  start_server $CFG $L/c1_q1.log && {
    LOG="--server-log $L/c1_q1.log"
    bench --exp C1 --config $CFG --workload W1 --tag W1 --levels poisson:0.15,poisson:0.75,poisson:1 $LOG
    bench --exp C1 --config $CFG --workload W1 --tag W1 --levels poisson:0.25,poisson:0.35,poisson:0.5 --reps 3 $LOG
    bench --exp C1 --config $CFG $W2 --tag W2 --levels poisson:0.15,poisson:0.75,poisson:1 $LOG
    bench --exp C1 --config $CFG $W2 --tag W2 --levels poisson:0.25,poisson:0.35,poisson:0.5 --reps 3 $LOG
    bench --exp C1 --config $CFG $W2 --tag W2-long --levels poisson:0.25 --max-seconds 600 $LOG
    stop_server; }
fi

if has S3; then
  CFG=configs/serve/q0_t4.yaml
  start_server $CFG $L/c1_fp16.log && {
    bench --exp C1 --precision fp16 --config $CFG --workload W1 --tag fp16 --levels "$CONC,$RATES" \
      --server-log $L/c1_fp16.log
    $PY -m eval.run_extraction_eval --exp Q0-t4 --model Qwen/Qwen3-4B --split test --json-schema
    $PY -m eval.run_extraction_eval --exp Q0-t4 --model Qwen/Qwen3-4B --split test --tag free
    stop_server; }
fi

export CUDA_VISIBLE_DEVICES=0,1
if has S4; then
  CFG=configs/serve/c3_tp2_kaggle.yaml
  start_server $CFG $L/c3_tp2.log && {
    bench --exp C3 --config $CFG --workload W1 --tag tp2 --levels "$CONC,$RATES" --server-log $L/c3_tp2.log
    stop_server; }
fi
echo "=== KAGGLE DONE"
