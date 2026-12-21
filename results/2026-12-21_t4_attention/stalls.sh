#!/usr/bin/env bash
# Warp issue and stall metrics of one prefill call (d128-s4k-causal) for tck and both baselines,
# at the 585 MHz base clock with caches flushed. Run from the repository root on the T4:
#   bash results/2026-12-21_t4_attention/stalls.sh results/2026-12-21_t4_attention
set -euo pipefail
out=${1:?usage: stalls.sh OUT}
S=smsp__average_warps_issue_stalled
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second
metrics+=,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
metrics+=,smsp__average_warp_latency_per_inst_issued.ratio,smsp__issue_active.avg.pct_of_peak_sustained_active
metrics+=,smsp__warps_active.avg.per_cycle_active,smsp__warps_eligible.avg.per_cycle_active
for r in wait math_pipe_throttle short_scoreboard barrier mio_throttle long_scoreboard not_selected selected \
  dispatch_stall no_instruction lg_throttle branch_resolving drain membar misc tex_throttle imc_miss sleeping; do
  metrics+=,${S}_${r}_per_issue_active.ratio
done
for impl in tck sdpa-efficient flash-attn-1; do
  ncu --target-processes all --clock-control base --cache-control all --nvtx --nvtx-include "measure/" \
    --metrics "$metrics" --csv --page raw \
    python3 bench/bench_attention.py --once "$impl" d128-s4k-causal --once-reps 1 \
    >"$out/attn-stalls-d128-s4k-causal-$impl.csv" 2>"$out/attn-stalls-d128-s4k-causal-$impl.log"
done
