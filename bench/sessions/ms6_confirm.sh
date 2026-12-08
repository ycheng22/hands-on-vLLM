#!/usr/bin/env bash
# MS6 part 2 (WSL), after the L1 sweep: fill in the low end of the sweep, pick each knee
# (highest nominal rate with every lower point passing; scripts/l1_knee.py), confirm it with
# 3 reps and one 10-minute W2 run, then the G1 gate (baseline + gate run) and the /extract
# service on 20 dev docs. The first sweep (0.25-1.5) showed W1 passing only at 0.25 and W2
# failing from 0.5, so lower points are added here.
#   bash bench/sessions/ms6_confirm.sh 2>&1 | tee /tmp/ms6_confirm.log
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)
CFG=configs/serve/l1.yaml
MODEL=Qwen/Qwen3-4B
W2="--workload W2 --json-schema --max-requests 100000"
LOG="--server-log $L/l1_confirm.log"

start_server $CFG $L/l1_confirm.log || exit 1

bench --exp L1 --config $CFG --workload W1 --tag W1 --levels poisson:0.35 --max-seconds 120 $LOG
bench --exp L1 --config $CFG $W2 --tag W2 --levels poisson:0.1,poisson:0.15,poisson:0.25,poisson:0.35 \
  --max-seconds 120 $LOG

K1=$($PY -m scripts.l1_knee --workload W1)
K2=$($PY -m scripts.l1_knee --workload W2)
echo "[ms6] knee W1=$K1 W2=$K2"
[ "$K1" != none ] && bench --exp L1 --config $CFG --workload W1 --tag W1-knee \
  --levels poisson:$K1 --reps 3 --max-seconds 120 $LOG
if [ "$K2" != none ]; then
  bench --exp L1 --config $CFG $W2 --tag W2-knee --levels poisson:$K2 --reps 3 --max-seconds 120 $LOG
  bench --exp L1 --config $CFG $W2 --tag W2-long --levels poisson:$K2 --max-seconds 600 $LOG
fi

GATE_RATE=${K2/none/0.1}
$PY -m scripts.perf_check --config $CFG --model $MODEL --rate "$GATE_RATE" --update-baseline
$PY -m scripts.perf_check --config $CFG --model $MODEL --rate "$GATE_RATE"
echo "[ms6] gate exit=$?"

VLLM_URL=http://localhost:8000 VLLM_MODEL=$MODEL setsid $PY -m uvicorn app.main:app \
  --host 127.0.0.1 --port 8080 > $L/app.log 2>&1 &
APP_PID=$!
for _ in $(seq 1 30); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
$PY -m scripts.extract_smoke --app-url http://localhost:8080 --num 20
echo "[ms6] extract exit=$?"
kill -INT -- "-$APP_PID" 2>/dev/null

stop_server
echo "=== MS6-CONFIRM DONE"
