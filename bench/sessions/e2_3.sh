#!/usr/bin/env bash
# E2.3 (WSL): chunked prefill off vs on with max-num-batched-tokens 512/2048/8192 on W5
# mixed traffic (long + short prompts) at two Poisson rates. Fresh launch per config.
# 1-2 req/s saturates the card (KV 99.9%); LEVELS=poisson:0.25,poisson:0.5 is the unsaturated pass.
#   bash bench/sessions/e2_3.sh 2>&1 | tee /tmp/e2_3.log
source "$(dirname "$0")/../session.sh"

for v in off mbt512 mbt2048 mbt8192; do
  cfg=configs/serve/e2_3_chunked_$v.yaml
  bench --exp E2.3 --config "$cfg" --tag "$v" --launch --workload W5 \
    --levels "${LEVELS:-poisson:1,poisson:2}" --max-seconds "${SECONDS_PER_LEVEL:-60}"
done
echo "=== E2.3 DONE"
