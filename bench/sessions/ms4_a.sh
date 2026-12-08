#!/usr/bin/env bash
# MS4 part A (WSL): B2 baseline + everything that reuses the B2 server, then E2.8 offline, then B1.
#   bash bench/sessions/ms4_a.sh 2>&1 | tee /tmp/ms4_a.log
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)
B2CFG=configs/serve/b2.yaml

if start_server $B2CFG $L/b2.log; then
  bench --exp B2 --reps 3 --server-log $L/b2.log                              # W1 sync + conc 1-16
  bench --exp E2.5 --config $B2CFG --workload W2 --levels conc4 --tag free --max-requests 200 --server-log $L/b2.log
  bench --exp E2.5 --config $B2CFG --workload W2 --levels conc4 --tag json --json-schema --max-requests 200 --server-log $L/b2.log
  bench --exp E2.7 --config $B2CFG --workload W1 --levels sync,conc4 --tag off-W1 --server-log $L/b2.log
  bench --exp E2.7 --config $B2CFG --workload W2 --levels sync,conc4 --tag off-W2 --max-requests 200 --server-log $L/b2.log
  bench --exp E2.8 --config $B2CFG --workload W2 --levels conc32 --tag online --max-requests 200 --max-seconds 900 --server-log $L/b2.log
  stop_server
fi

bench --exp E2.8 --config $B2CFG --mode offline --tag offline --max-requests 200

if start_naive $L/b1.log; then
  bench --exp B1                                                              # same levels as B2
  stop_server
fi
echo "=== MS4-A DONE"
