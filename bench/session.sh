#!/usr/bin/env bash
# Experiment session helpers for WSL: start one server, run many bench invocations, stop.
#   source bench/session.sh
#   start_server configs/serve/b2.yaml logs/b2.log   # waits for /health
#   bench --exp B2 --reps 3 --server-log logs/b2.log
#   stop_server
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export HF_HOME="${HF_HOME:-/mnt/d/huggingface_cache}" HF_HUB_OFFLINE=1
# Prefer a venv on the WSL ext4 filesystem: importing vLLM from /mnt/d (9P) adds ~4-5 min
# to every server start. Models stay in HF_HOME on D: as AGENTS.md requires.
PY=${BENCH_PY:-$HOME/.venvs/hands-on-vllm/bin/python}
[ -x "$PY" ] || PY=.venv-linux/bin/python
SERVER_PID=""

start_server() {  # start_server CONFIG LOG [PORT]
  local cfg=$1 log=$2 port=${3:-8000} t0
  mkdir -p "$(dirname "$log")"
  t0=$(date +%s)
  setsid $PY -m app.serve --config "$cfg" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 600); do
    if curl -sf "localhost:$port/health" >/dev/null; then
      echo "HARNESS startup_s=$(( $(date +%s) - t0 ))" >>"$log"
      echo "[session] $cfg ready in $(( $(date +%s) - t0 )) s"
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[session] $cfg FAILED to start; tail of $log:"; tail -n 5 "$log"
      SERVER_PID=""; return 1
    fi
    sleep 2
  done
  echo "[session] $cfg timed out"; stop_server; return 1
}

start_naive() {  # start_naive LOG
  local log=$1 t0
  mkdir -p "$(dirname "$log")"
  t0=$(date +%s)
  setsid $PY -m bench.naive_server --model Qwen/Qwen3-1.7B --port 8001 >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 300); do
    curl -sf localhost:8001/health >/dev/null && { echo "[session] naive ready in $(( $(date +%s) - t0 )) s"; return 0; }
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "[session] naive FAILED"; tail -n 5 "$log"; return 1; }
    sleep 2
  done
  return 1
}

stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -INT -- "-$SERVER_PID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$SERVER_PID" 2>/dev/null
  SERVER_PID=""
  sleep 5  # let the GPU memory drain before the next server
}

bench() { $PY -m bench.run "$@"; }
