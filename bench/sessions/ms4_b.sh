#!/usr/bin/env bash
# MS4 part B (WSL): M1 memory sweep, E2.1 max-num-seqs (+ overload), E2.2 APC, E2.7 n-gram,
# E2.4 CUDA graphs vs eager. Each config is a fresh launch so startup data is recorded.
#   bash bench/sessions/ms4_b.sh 2>&1 | tee /tmp/ms4_b.log
source "$(dirname "$0")/../session.sh"
L=bench/results/_logs/$(date +%F)

for u in 070 080 090; do
  for len in 2048 4096 8192; do
    bench --exp M1 --config configs/serve/m1_u${u}_l${len}.yaml --tag u${u}-l${len} \
      --launch --levels sync --max-requests 20
  done
done

for n in 4 8 16 32; do
  bench --exp E2.1 --config configs/serve/e2_1_mns$n.yaml --tag mns$n --launch \
    --levels conc4,conc8,conc16,conc32 --max-seconds 60
done
bench --exp E2.1 --config configs/serve/e2_1_overload.yaml --tag overload --launch \
  --levels conc32 --max-seconds 90

for apc in on off; do
  if start_server configs/serve/e2_2_apc_$apc.yaml $L/e2_2_$apc.log; then
    for s in 0 0.25 0.5 0.75; do
      bench --exp E2.2 --workload W3 --prefix-share $s --tag $apc-s$s --levels conc8 \
        --max-seconds 60 --server-log $L/e2_2_$apc.log
    done
    stop_server
  fi
done

if start_server configs/serve/e2_7_ngram.yaml $L/e2_7.log; then
  bench --exp E2.7 --workload W1 --levels sync,conc4 --tag ngram-W1 --server-log $L/e2_7.log
  bench --exp E2.7 --workload W2 --levels sync,conc4 --tag ngram-W2 --max-requests 200 --server-log $L/e2_7.log
  stop_server
fi

bench --exp E2.4 --config configs/serve/b2.yaml --tag graphs --launch --levels sync,conc4 --max-seconds 60
bench --exp E2.4 --config configs/serve/e2_4_eager.yaml --tag eager --launch --levels sync,conc4 --max-seconds 60
echo "=== MS4-B DONE"
