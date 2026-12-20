#!/usr/bin/env bash
# Run from the repository root on the T4, after scripts/t4_suite.sh OUT build python.
set -euo pipefail
out=$(dirname "$0")
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_read.sum,lts__t_sector_hit_rate.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
nvcc -O2 -std=c++17 -arch=sm_75 -Iinclude "$out/raster.cu" build/libtck.a -o "$out/raster"
ncu --clock-control base --cache-control all -k regex:'hgemm_mma|gemm' --metrics "$metrics" --csv --page raw \
  python "$out/stride.py" > "$out/stride-ncu.csv" 2> "$out/stride-ncu.log"
ncu --clock-control base --cache-control all -k regex:hgemm_mma --metrics "$metrics" --csv --page raw \
  "$out/raster" > "$out/raster-ncu.csv" 2> "$out/raster-ncu.log"
rm -f "$out/raster"
