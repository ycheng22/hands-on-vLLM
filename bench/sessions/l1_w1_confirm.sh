#!/usr/bin/env bash
# L1 follow-up (WSL): at nominal 0.35 both knees were borderline (W1 passed 2 of 4 runs, p95
# TTFT 491-564 ms vs 500 ms; W2 failed its first knee rep), so the next level down (0.25,
# ~0.43 req/s measured) is confirmed with 3 reps for each workload.
#   bash bench/sessions/l1_w1_confirm.sh 2>&1 | tee /tmp/l1_w1.log
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)
CFG=configs/serve/l1.yaml
start_server $CFG $L/l1_w1.log || exit 1
bench --exp L1 --config $CFG --workload W1 --tag W1-knee --levels poisson:0.25 \
  --reps 3 --max-seconds 120 --server-log $L/l1_w1.log
bench --exp L1 --config $CFG --workload W2 --json-schema --max-requests 100000 --tag W2-knee \
  --levels poisson:0.25 --reps 3 --max-seconds 120 --server-log $L/l1_w1.log
# The 10-minute W2 run at 0.35 reached only 72% SLO attainment; repeat it at 0.25.
bench --exp L1 --config $CFG --workload W2 --json-schema --max-requests 100000 --tag W2-long \
  --levels poisson:0.25 --max-seconds 600 --server-log $L/l1_w1.log
stop_server
echo "=== L1-W1 DONE"
