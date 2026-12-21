#!/usr/bin/env bash
# Build, verify and benchmark on a Linux machine with an NVIDIA GPU and the CUDA toolkit
# (made for a Colab T4; see scripts/colab.sh).
#
#   scripts/t4_suite.sh OUT_DIR PHASE...
#   phases: build test sanitize big mutation bench accuracy profile fixedclock clocks python
#           attn-test attn-sanitize fa1 attn-bench attn-fixedclock attn-profile
#           (or: all, which runs them in this order)
#
# Every phase writes its full log to OUT_DIR and stops the script on failure.
set -euo pipefail
cd "$(dirname "$0")/.."

out=${1:?usage: t4_suite.sh OUT_DIR PHASE...}
shift
phases=${*:-all}
[[ "$phases" == all ]] && phases="build test sanitize big mutation bench accuracy profile fixedclock clocks python
  attn-test attn-sanitize fa1 attn-bench attn-fixedclock attn-profile"
mkdir -p "$out"
cuda_bin=${CUDA_HOME:-/usr/local/cuda}/bin
export PATH="$cuda_bin:$PATH"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

run_phase() {
  case "$1" in
  build)
    {
      nvidia-smi
      nvidia-smi -q -d CLOCK,POWER | sed -n '1,80p'
      nvcc --version
      cmake --version | head -1
      uname -a
    } >"$out/system.txt" 2>&1
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTCK_PTXAS_VERBOSE=ON -DTCK_WERROR=ON \
      >"$out/configure.log" 2>&1
    cmake --build build -j"$(nproc)" >"$out/build.log" 2>&1
    grep -E "Function properties|Used [0-9]+ registers|spill" "$out/build.log" >"$out/ptxas.txt" || true
    python3 scripts/check_spills.py "$out/build.log" | tail -1
    ;;
  test)
    ./build/tck_test >"$out/test.log" 2>&1
    tail -1 "$out/test.log"
    ;;
  sanitize)
    for tool in memcheck racecheck synccheck initcheck; do
      compute-sanitizer --tool "$tool" --error-exitcode 1 ./build/tck_test --quick \
        >"$out/sanitizer-$tool.log" 2>&1
      log "$tool: $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$out/sanitizer-$tool.log" | tail -1)"
    done
    ;;
  big)
    ./build/tck_test --filter __none__ --big >"$out/test-big.log" 2>&1
    tail -1 "$out/test-big.log"
    ;;
  mutation)
    scripts/mutation_check.sh "$out" | tee "$out/mutation.log"
    ;;
  bench)
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active \
      --format=csv -lms 250 >"$out/clocks.csv" 2>&1 &
    local smi=$!
    for suite in square llm ablation; do
      ./build/tck_bench --suite "$suite" --out "$out" >"$out/bench-$suite.log" 2>&1
    done
    kill "$smi" 2>/dev/null || true
    ;;
  clocks)
    python3 scripts/clock_probe.py >"$out/clock-probe.txt" 2>&1
    cat "$out/clock-probe.txt"
    ;;
  profile)
    # Nsight Compute on one 4096^3 launch of cuBLAS and of each kernel, at the fixed base clock
    # Nsight Compute sets (585 MHz on a T4) and with caches flushed before each kernel. The SASS
    # counters give shared-memory wavefronts per instruction: 4 is conflict-free for ldmatrix.x4
    # and for a warp's 16-byte stores.
    ncu --target-processes all --clock-control base --cache-control all \
      --section SpeedOfLight --section Occupancy --section LaunchStats \
      --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,lts__t_sector_hit_rate.pct,smsp__sass_inst_executed_op_ldsm.sum,smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ldsm.sum,smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm.sum,smsp__sass_inst_executed_op_shared_st.sum,smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_st.sum,smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum \
      --csv --page raw ./build/tck_bench --once 4096 4096 4096 >"$out/ncu-profile-4096.csv" 2>"$out/ncu-profile-4096.log"
    grep -c '^"[0-9]' "$out/ncu-profile-4096.csv" | sed 's/^/profiled kernels: /'
    ;;
  fixedclock)
    # Kernel time of every implementation on every benchmark shape at the fixed 585 MHz base clock,
    # caches flushed, 3 launches each: a comparison the power cap cannot move.
    mkdir -p "$out/fixedclock"
    for suite in square llm; do
      ./build/tck_bench --list-shapes "$suite" | while read -r tag m n k; do
        ncu --target-processes all --clock-control base --cache-control all \
          --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second \
          --csv --page raw ./build/tck_bench --once "$m" "$n" "$k" --once-reps 3 \
          </dev/null >"$out/fixedclock/$suite-$tag-${m}x${n}x${k}.csv" 2>"$out/fixedclock/$suite-$tag-${m}x${n}x${k}.log"
      done
    done
    ls "$out/fixedclock"/*.csv | wc -l | sed 's/^/fixed-clock shapes: /'
    ;;
  accuracy)
    ./build/tck_bench --accuracy --out "$out" >"$out/accuracy.log" 2>&1
    cat "$out/accuracy.log"
    ;;
  python)
    pip install --no-build-isolation -v ./python >"$out/python-build.log" 2>&1
    python -m pytest -q python/tests >"$out/python-test.log" 2>&1
    tail -1 "$out/python-test.log"
    ;;
  attn-test)
    ./build/tck_test_attention >"$out/attn-test.log" 2>&1
    tail -1 "$out/attn-test.log"
    ;;
  attn-sanitize)
    for tool in memcheck racecheck synccheck initcheck; do
      compute-sanitizer --tool "$tool" --error-exitcode 1 ./build/tck_test_attention --quick \
        >"$out/attn-sanitizer-$tool.log" 2>&1
      log "$tool: $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$out/attn-sanitizer-$tool.log" | tail -1)"
    done
    ;;
  fa1)
    # FlashAttention 1.0.9 as a baseline (the phases below skip it when it is not installed).
    python3 -c "import flash_attn" 2>/dev/null || scripts/build_flash_attn1.sh /tmp/flash-attention-1 "$out/fa1-build.log"
    ;;
  attn-bench)
    # Needs the python phase (and fa1 for the FlashAttention 1 column).
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active \
      --format=csv -lms 250 >"$out/attn-clocks.csv" 2>&1 &
    local smi=$!
    python3 bench/bench_attention.py --rounds 15 --out "$out" >"$out/bench-attention.log" 2>&1
    kill "$smi" 2>/dev/null || true
    tail -3 "$out/bench-attention.log"
    ;;
  attn-fixedclock)
    # One call per implementation and shape at the fixed 585 MHz base clock, caches flushed; only
    # the kernels inside the NVTX range "measure" are profiled (not input setup or the reference).
    mkdir -p "$out/attn-fixedclock"
    python3 bench/bench_attention.py --list-shapes all | while read -r tag; do
      for impl in tck sdpa-efficient flash-attn-1; do
        ncu --target-processes all --clock-control base --cache-control all --nvtx --nvtx-include "measure/" \
          --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum \
          --csv --page raw python3 bench/bench_attention.py --once "$impl" "$tag" --once-reps 1 \
          </dev/null >"$out/attn-fixedclock/$tag-$impl.csv" 2>"$out/attn-fixedclock/$tag-$impl.log"
      done
    done
    ls "$out/attn-fixedclock"/*.csv | wc -l | sed 's/^/fixed-clock runs: /'
    ;;
  attn-profile)
    # Full sections for one prefill shape, tck against both baselines.
    for impl in tck sdpa-efficient flash-attn-1; do
      ncu --target-processes all --clock-control base --cache-control all --nvtx --nvtx-include "measure/" \
        --section SpeedOfLight --section Occupancy --section LaunchStats --section WarpStateStats \
        --section InstructionStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
        --csv --page details python3 bench/bench_attention.py --once "$impl" d128-s4k-causal --once-reps 1 \
        >"$out/attn-ncu-d128-s4k-causal-$impl.csv" 2>"$out/attn-ncu-d128-s4k-causal-$impl.log"
    done
    ;;
  *)
    echo "unknown phase: $1" >&2
    exit 2
    ;;
  esac
}

for phase in $phases; do
  log "phase $phase"
  run_phase "$phase"
done
log "done"
