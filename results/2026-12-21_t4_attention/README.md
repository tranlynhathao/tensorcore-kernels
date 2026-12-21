# Attention forward on a Tesla T4 (Colab, 2026-12-21)

One run of `scripts/t4_suite.sh`:

```bash
scripts/t4_suite.sh results/2026-12-21_t4_attention build test sanitize attn-test attn-sanitize \
  python fa1 attn-bench attn-fixedclock attn-profile mutation
```

After it, two scripts kept in this folder ran on the same runtime:
- `stalls.sh`: warp stall reasons;
- `splits_sweep.py`: decode time against the number of key splits.

The tables below come from `python3 scripts/summarize_attention.py results/2026-12-21_t4_attention`.

**Environment**
- Hardware: Tesla T4, driver 580.82.07, 2 vCPUs.
- Software: CUDA 13.0, torch 2.14.1+cu130, Python 3.13.
- FlashAttention 1.0.9, built from source for sm_75 by `scripts/build_flash_attn1.sh`.
- Details: `system.txt`, `configure.log`, `bench-attention.log`.

## Checks

| Check | Result | Files |
|---|---|---|
| Build for sm_75, warnings as errors, no register spills | 77 kernels; 4 with spills inside the listed budget (attention `m128n64`, head size 64), 0 failing | `build.log`, `ptxas.txt` |
| GEMM tests | 411 checks, 0 failed | `test.log` |
| GEMM compute-sanitizer | memcheck 0 errors, racecheck 0 hazards, synccheck 0 errors, initcheck 0 errors | `sanitizer-*.log` |
| Attention tests | 2917 checks, 0 failed | `attn-test.log` |
| Attention compute-sanitizer (`--quick`) | memcheck 0 errors, racecheck 0 hazards, synccheck 0 errors, initcheck 0 errors | `attn-sanitizer-*.log` |
| PyTorch tests | 209 passed | `python-test.log` |
| Mutation check | 21 planted bugs (10 in the GEMM, 11 in attention), each built and run against the suite: 21 detected, 0 survived | `mutation.log`, `mutant-*.log` |

## How the speed was measured

The shapes, as (batch, query heads, KV heads, queries, keys, head size), all FP16:

| Tag | Shape |
|---|---|
| `d64-s1k` | (8, 16, 16, 1024, 1024, 64) |
| `d64-s4k` | (2, 16, 16, 4096, 4096, 64) |
| `d64-s16k` | (1, 8, 8, 16384, 16384, 64) |
| `d128-s1k` | (8, 16, 16, 1024, 1024, 128) |
| `d128-s4k` | (2, 16, 16, 4096, 4096, 128) |
| `d128-s16k` | (1, 8, 8, 16384, 16384, 128) |
| `gqa32x8-s4k` | (1, 32, 8, 4096, 4096, 128) |
| `gqa32x8-bB-kK` | (B, 32, 8, 1, K, 128), one decode step |
| `gqa32x8-b4-q4-k4k` | (4, 32, 8, 4, 4096, 128), four queries per step |
| `mha32-b1-kK` | (1, 32, 32, 1, K, 128) |
| `mha16-d64-b8-k4k` | (8, 16, 16, 1, 4096, 64) |

**Shapes and units**
- "-causal" adds the causal mask. In those shapes seq_q = seq_k, so tck's bottom-right causal
  alignment and PyTorch's top-left one give the same mask.
- TFLOPS count only the scores a query sees: 4 · d · (visible keys), so a causal call counts about
  half.
- GB/s is the K and V bytes of the call, read once, divided by the time.
- The baselines get K and V already expanded to every query head, outside the timed region; tck
  reads the grouped K and V.

**Clocks.** Each table is measured two ways, because the T4's 70 W power cap moves its clock.
- *Wall clock*: CUDA events, 15 rounds. Each round runs every implementation once, in a
  shuffled order, after a 16 MiB write that evicts L2. "x tck" is the median over rounds of
  t(other) / t(tck) in the same round, so above 1 means tck is faster.
  - `attn-clocks.csv` logs the clock every 250 ms during this phase: the SM clock ranged
    345–1590 MHz (median 975), and power reached the cap (median 67 W).
  - The clock-limit reasons were idle and power cap (`clocks_event_reasons` 0x1 and 0x4).
- *Fixed clock*: Nsight Compute locks the SM clock at its 585 MHz base value and flushes the
  caches before every launch; one call each. The time is the sum over the call's kernels (tck's
  split-KV calls add a merge kernel).
  - "lowest clock" is the lowest SM clock any of the three ran at: the lock held within 3%.
  - Files: `attn-fixedclock/<shape>-<impl>.csv`.

## Prefill (wall clock)

| Shape | tck ms | tck TFLOPS | x tck: SDPA mem-efficient | x tck: FlashAttention 1.0.9 | x tck: SDPA math | x tck: tck 1-pass |
|---|---:|---:|---:|---:|---:|---:|
| d64-s1k | 1.409 | 24.4 | 2.11 | 2.27 | 18.89 | 1.00 |
| d64-s1k-causal | 0.798 | 21.5 | 1.90 | 2.44 | 40.77 | 1.00 |
| d64-s4k | 5.532 | 24.9 | 2.20 | 2.29 | 18.61 | 1.00 |
| d64-s4k-causal | 2.589 | 26.6 | 2.12 | 1.90 | 49.73 | 0.99 |
| d64-s16k-causal | 10.808 | 25.4 | 2.29 | 1.82 | — | 1.00 |
| d128-s1k | 3.240 | 21.2 | 2.00 | 2.46 | 10.79 | 1.00 |
| d128-s1k-causal | 1.828 | 18.8 | 1.86 | 2.54 | 22.65 | 1.00 |
| d128-s4k | 12.010 | 22.9 | 2.25 | 2.57 | 11.11 | 1.02 |
| d128-s4k-causal | 6.414 | 21.4 | 2.10 | 2.50 | 23.92 | 1.00 |
| d128-s16k-causal | 21.875 | 25.1 | 2.26 | 2.65 | — | 1.00 |
| gqa32x8-s4k-causal | 6.381 | 21.5 | 2.19 | 2.59 | 24.62 | 1.00 |

## Decode (wall clock)

| Shape | tck ms | tck K+V GB/s | x tck: SDPA mem-efficient | x tck: FlashAttention 1.0.9 | x tck: SDPA math | x tck: tck 1-pass |
|---|---:|---:|---:|---:|---:|---:|
| gqa32x8-b1-k1k | 0.039 | 107.8 | 3.57 | 2.98 | 16.88 | 1.29 |
| gqa32x8-b1-k4k | 0.103 | 163.2 | 3.54 | 3.61 | 24.54 | 1.46 |
| gqa32x8-b1-k16k | 0.272 | 247.2 | 4.76 | 4.13 | 29.93 | 2.17 |
| gqa32x8-b1-k64k | 1.002 | 267.8 | 5.08 | 4.39 | 32.51 | 2.38 |
| gqa32x8-b8-k4k | 0.520 | 258.2 | 4.47 | 4.56 | 31.16 | 1.00 |
| gqa32x8-b8-k16k | 1.969 | 272.6 | 4.64 | 4.59 | 32.71 | 1.00 |
| gqa32x8-b32-k4k | 2.040 | 263.2 | 3.96 | 4.52 | 31.78 | 1.00 |
| mha32-b1-k4k | 0.333 | 201.7 | 1.17 | 1.11 | 7.60 | 1.00 |
| mha32-b1-k16k | 1.258 | 213.5 | 1.14 | 1.12 | 7.77 | 1.00 |
| mha16-d64-b8-k4k | 0.510 | 263.3 | 1.80 | 1.44 | 8.16 | 1.00 |
| gqa32x8-b4-q4-k4k | 0.285 | 235.7 | 4.08 | 4.82 | 31.83 | 1.00 |

## Prefill (fixed clock, 585 MHz)

| Shape | tck ms | SDPA ms | FA1 ms | SDPA / tck | FA1 / tck | tck tensor pipe | SDPA tensor pipe | FA1 tensor pipe | lowest clock MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d64-s1k | 2.280 | 4.744 | 4.703 | 2.08 | 2.06 | 66% | 30% | 31% | 574 |
| d64-s1k-causal | 1.428 | 2.650 | 2.957 | 1.86 | 2.07 | 60% | 29% | 31% | 575 |
| d64-s4k | 8.531 | 18.471 | 17.758 | 2.17 | 2.08 | 70% | 31% | 33% | 577 |
| d64-s4k-causal | 4.693 | 9.962 | 8.582 | 2.12 | 1.83 | 66% | 30% | 36% | 573 |
| d64-s16k-causal | 17.179 | 38.473 | 31.066 | 2.24 | 1.81 | 71% | 31% | 38% | 571 |
| d128-s1k | 4.883 | 10.009 | 11.382 | 2.05 | 2.33 | 60% | 29% | 25% | 574 |
| d128-s1k-causal | 3.006 | 5.543 | 6.802 | 1.84 | 2.26 | 55% | 28% | 24% | 572 |
| d128-s4k | 17.807 | 38.922 | 42.938 | 2.19 | 2.41 | 66% | 30% | 27% | 573 |
| d128-s4k-causal | 9.539 | 20.123 | 22.631 | 2.11 | 2.37 | 63% | 30% | 26% | 570 |
| d128-s16k-causal | 35.211 | 78.670 | 85.264 | 2.23 | 2.42 | 67% | 30% | 27% | 573 |
| gqa32x8-s4k-causal | 9.237 | 20.123 | 22.607 | 2.18 | 2.45 | 64% | 30% | 26% | 572 |

## Decode (fixed clock, 585 MHz)

| Shape | tck ms | SDPA ms | FA1 ms | SDPA / tck | FA1 / tck | tck DRAM GB/s | SDPA tensor pipe | FA1 tensor pipe | lowest clock MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gqa32x8-b1-k1k | 0.044 | 0.160 | 0.137 | 3.66 | 3.12 | 112 | 14% | 8% | 574 |
| gqa32x8-b1-k4k | 0.093 | 0.585 | 0.464 | 6.27 | 4.98 | 207 | 15% | 10% | 574 |
| gqa32x8-b1-k16k | 0.280 | 2.280 | 1.815 | 8.14 | 6.48 | 274 | 16% | 10% | 572 |
| gqa32x8-b1-k64k | 1.016 | 9.039 | 6.850 | 8.90 | 6.74 | 302 | 16% | 11% | 568 |
| gqa32x8-b8-k4k | 0.525 | 3.156 | 3.105 | 6.01 | 5.91 | 289 | 23% | 12% | 574 |
| gqa32x8-b8-k16k | 2.024 | 12.336 | 12.879 | 6.10 | 6.36 | 300 | 23% | 11% | 572 |
| gqa32x8-b32-k4k | 2.204 | 10.334 | 11.762 | 4.69 | 5.34 | 277 | 28% | 12% | 570 |
| mha32-b1-k4k | 0.319 | 0.583 | 0.457 | 1.83 | 1.43 | 240 | 15% | 10% | 569 |
| mha32-b1-k16k | 1.211 | 2.274 | 1.761 | 1.88 | 1.45 | 253 | 16% | 10% | 571 |
| mha16-d64-b8-k4k | 0.525 | 1.687 | 0.873 | 3.21 | 1.66 | 289 | 22% | 10% | 577 |
| gqa32x8-b4-q4-k4k | 0.326 | 1.605 | 1.879 | 4.93 | 5.77 | 235 | 23% | 10% | 577 |

## Reading the results

**Prefill: tck is 1.8–2.3 times as fast as the PyTorch kernel and 1.8–2.7 times as fast as
FlashAttention 1.0.9**, at either clock.
- At the fixed clock, tck keeps the tensor pipe busy 55–71% of the time. PyTorch's kernel reaches
  28–31% and FlashAttention 1 24–38%.
- tck reaches 19–27 TFLOPS on the wall clock. That is 29–41% of the T4's 65 TFLOPS FP16 peak,
  which assumes the 1590 MHz boost clock the board does not hold under this load.
- The math backend, which writes the score matrix to memory, is 11–50 times slower where it
  fits in memory.

**Decode with grouped-query attention (32 query heads, 8 KV heads): 3.0–5.1 times as fast** on
the wall clock, and 3.1–8.9 times at the fixed clock.
- Most of the gain comes from reading K and V once per group of query heads, where the
  baselines read them once per query head.
- At batch 1 the split over the keys adds up to 2.4 times on top: compare `tck` with
  `tck-1pass`.
- In the grouped-query calls of 0.5 ms or more, tck reaches 258–273 GB/s on the wall clock. At
  the fixed clock Nsight Compute measures up to 302 GB/s of DRAM reads; the T4's DRAM peak is
  320 GB/s.

**Decode with one KV head per query head (MHA): only 1.11–1.17 times as fast on the wall clock**
(1.4–1.9 at the fixed clock).
- Every implementation must read the whole cache once, so the call is bound by memory bandwidth.
- tck reaches 202–214 GB/s here, and the baselines 172–194 GB/s.
- The exception is `mha16-d64-b8-k4k`: 1.80 times the PyTorch kernel and 1.44 times
  FlashAttention 1 (263 GB/s against 147 and 182).
- Why tck stays near 200 GB/s at head size 128 and batch 1, against 263 GB/s at head size 64
  and batch 8, has not been measured.

**Short calls.**
- `gqa32x8-b1-k1k` (0.04 ms) is launch-bound: 108 GB/s.
- Batch 1 with 4096 keys runs at 163 GB/s.

## Other files

- `attn-ncu-d128-s4k-causal-*.csv`: full Nsight Compute sections for one prefill call of each
  implementation.
- `attn-stalls-d128-s4k-causal-*.csv`: warp stall reasons (`stalls.sh`).
- `splits.csv`: decode time by split count (`splits_sweep.py`).
- `tuning.md`: fixed-clock measurements of the kernel variants tried while tuning, most of them
  dropped.
