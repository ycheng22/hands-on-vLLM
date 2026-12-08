#!/usr/bin/env bash
# MS6 (WSL): L1 capacity envelope on the production config, then the G1 gate baseline + a
# gate run, then the /extract service against 20 dev docs. One server for the whole session.
#   STEP=sweep|confirm|gate|all RATES_W1=... RATES_W2=... KNEE_W1=.. KNEE_W2=.. \
#     bash bench/sessions/ms6.sh 2>&1 | tee /tmp/ms6.log
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)
CFG=${CFG:-configs/serve/l1.yaml}
MODEL=${MODEL:-Qwen/Qwen3-4B}
STEP=${STEP:-all}
RATES_W1=${RATES_W1:-poisson:0.25,poisson:0.5,poisson:0.75,poisson:1,poisson:1.25}
RATES_W2=${RATES_W2:-poisson:0.5,poisson:0.75,poisson:1,poisson:1.25,poisson:1.5}

start_server "$CFG" $L/l1.log || exit 1

if [[ $STEP == all || $STEP == sweep ]]; then
  bench --exp L1 --config "$CFG" --workload W1 --tag W1 --levels "$RATES_W1" --max-seconds 120 \
    --server-log $L/l1.log
  bench --exp L1 --config "$CFG" --workload W2 --tag W2 --json-schema --levels "$RATES_W2" \
    --max-seconds 120 --max-requests 100000 --server-log $L/l1.log
fi

if [[ $STEP == all || $STEP == confirm ]]; then
  # 3 reps at each knee, then one 10-minute run on W2 to check the queue does not grow.
  bench --exp L1 --config "$CFG" --workload W1 --tag W1-knee --levels "$KNEE_W1" --reps 3 \
    --max-seconds 120 --server-log $L/l1.log
  bench --exp L1 --config "$CFG" --workload W2 --tag W2-knee --json-schema --levels "$KNEE_W2" \
    --reps 3 --max-seconds 120 --max-requests 100000 --server-log $L/l1.log
  bench --exp L1 --config "$CFG" --workload W2 --tag W2-long --json-schema --levels "$KNEE_W2" \
    --max-seconds 600 --max-requests 100000 --server-log $L/l1.log
fi

if [[ $STEP == all || $STEP == gate ]]; then
  GATE_RATE=${KNEE_W2#*:}
  $PY -m scripts.perf_check --config "$CFG" --model "$MODEL" --rate "$GATE_RATE" --update-baseline
  $PY -m scripts.perf_check --config "$CFG" --model "$MODEL" --rate "$GATE_RATE"
  echo "[ms6] gate exit=$?"
fi
stop_server
echo "=== MS6 DONE"
