# Attention kernel variants at fixed clock (T4, 2026-12-21)

Measurements taken while tuning `src/attention.cu`, on the same Colab T4 as the rest of this run
(CUDA 13.0, torch 2.14.1+cu130). Each variant was built from a working copy of the kernel with
compile-time switches that are no longer in the code. Only the kept changes are in the commit, so
these numbers cannot be rebuilt from it. They are copied from the profiler output.

- **Method.** Nsight Compute with the SM clock locked at its 585 MHz base value and the caches
  flushed before every launch (`ncu --clock-control base --cache-control all`). One call of
  `bench/bench_attention.py --once`. Time is `gpu__time_duration.sum`; in brackets,
  `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`.
- **Shapes.** Batch 2, 16 heads, 4096 queries and 4096 keys (16384 for "16k"), FP16, head size
  64 or 128, with and without the causal mask.
- **Kernels.** `m128n64` is the kernel `auto` uses for these shapes; `m64n64` is listed where it
  was measured.
- **Validity.** Every variant passed the full correctness suite (2917 checks) before it was timed.
- **Comparisons.** Compare within a table only: each table was measured in one session, and the
  reference code changed between sessions.

## 1. Computing S of the next tile during the softmax, and 32 keys per tile

The overlapped variant computes S(t + 1) = Q K(t + 1)ᵀ in the same loop body as the softmax of
tile t. It uses two K and two V buffers, one barrier per tile, and the 64 KiB shared-memory opt-in.
At head size 128 it needed 32 keys per tile to stay under 255 registers.

| Variant (`m128n64`) | d128 causal ms | d128 ms | d64 causal ms | d64 ms |
|---|---:|---:|---:|---:|
| Reference: one K and one V buffer, 64 keys per tile | 9.484 (63.7%) | 17.789 (66.3%) | 6.203 (48.4%) | 9.722 (60.8%) |
| 32 keys per tile (head size 128 only) | 10.124 (60.4%) | 19.493 (60.5%) | | |
| Overlapped (32 keys per tile at d128, 64 at d64) | 10.110 (61.2%) | 20.884 (56.9%) | 5.815 (53.0%) | 11.269 (52.8%) |

| Variant (`m64n64`) | d128 causal ms | d128 ms | d64 causal ms | d64 ms |
|---|---:|---:|---:|---:|
| Reference | 10.255 (58.1%) | 19.420 (60.7%) | 5.065 (61.0%) | 9.987 (60.2%) |
| 32 keys per tile | 10.333 (58.6%) | 19.796 (60.0%) | | |
| Overlapped | 9.973 (61.6%) | 19.183 (62.9%) | 5.191 (59.6%) | 9.968 (61.2%) |

**Decision.** Removed the overlapped variant. With `m64n64` it gains 1–3% at head size 128, but
`m128n64` without it is faster at those shapes. With `m128n64` it loses 7–17% at head size 128.
Its one gain, d64 causal (5.82 against 6.20 ms), was overtaken in the next session by the
reference with `__launch_bounds__` (5.27 ms, table 2) and later by two blocks per SM (4.71 ms).

## 2. Lazy rescale, and two blocks per SM at head size 64

- **Lazy rescale.** Skips O *= exp2(m_old − m_new) when no row of the warp found a new maximum
  (one warp vote per tile).
- **Two blocks per SM.** `__launch_bounds__(256, 2)` for `m128n64` and `(128, 4)` for `m64n64`
  at head size 64.
- **Reference.** One block per SM (`__launch_bounds__(threads, 1)`), no lazy rescale.

| Variant (`m128n64`) | d128 causal ms | d128 ms | d64 causal ms | d64 ms |
|---|---:|---:|---:|---:|
| Reference | 9.489 (63.7%) | 17.792 (66.3%) | 5.265 (57.9%) | 9.895 (59.3%) |
| Lazy rescale | 9.982 (59.8%) | 19.249 (60.2%) | 5.971 (50.2%) | 9.996 (58.9%) |
| Two blocks per SM (d64) | | | 4.877 (63.0%) | 8.513 (70.5%) |

| Variant (`m64n64`) | d128 causal ms | d128 ms | d64 causal ms | d64 ms |
|---|---:|---:|---:|---:|
| Reference | 10.245 (58.2%) | 19.450 (60.6%) | 5.093 (60.6%) | 9.649 (62.2%) |
| Lazy rescale | 10.281 (57.9%) | 19.685 (59.6%) | 5.179 (58.5%) | 9.634 (62.1%) |
| Four blocks per SM (d64) | | | 5.371 (56.9%) | 9.815 (61.1%) |

**Decision.**
- Lazy rescale: dropped. It was slower everywhere except one tie (9.634 against 9.649 ms).
- Two blocks per SM for `m128n64` at head size 64: kept. Its spills were reduced further in
  tables 3 and 4.
- Four blocks per SM for `m64n64`: dropped.

## 3. Head size 64, two blocks per SM: where to find the registers

All rows are at head size 64.

| Variant | d64 causal ms | d64 ms | d64 16k causal ms |
|---|---:|---:|---:|
| `m128n64`, one block per SM (reference) | 5.272 (57.9%) | 9.902 (59.2%) | 19.326 (61.7%) |
| `m64n64`, reference | 5.099 (60.6%) | 9.649 (62.2%) | 19.059 (63.9%) |
| `m128n64`, two blocks, the regrouped `mma` order of table 6 undone | 4.939 (62.6%) | 8.578 (70.4%) | 17.977 (67.1%) |
| `m64n64`, three blocks per SM | 5.068 (60.2%) | 9.684 (62.0%) | 19.057 (63.2%) |
| `m128n64`, two blocks, Q kept in shared memory (frees 16 registers) | 5.054 (61.3%) | 9.196 (65.3%) | 18.284 (66.1%) |
| `m128n64`, two blocks, 32 keys per tile | 5.032 (62.1%) | 9.189 (66.1%) | 18.395 (66.3%) |
| `m128n64`, two blocks, 32 keys per tile, Q in shared memory | 5.785 (53.3%) | 10.497 (57.5%) | 21.210 (56.8%) |

**Decision.** Kept two blocks with Q in registers and 64 keys per tile. The ways of freeing
registers cost more than the small spill they remove.

## 4. `ldmatrix` addresses as one register XOR a constant (kept)

The swizzle flips only address bits 5 and 6 within a 128-byte row, so every k-step's address is
one base register XOR a constant. Before this change, each lane kept four addresses per operand.

| Variant (`m128n64`) | d128 causal ms | d128 ms | d64 causal ms | d64 ms |
|---|---:|---:|---:|---:|
| XOR addressing, one block per SM | 9.533 (63.4%) | 17.810 (65.9%) | 5.356 (56.6%) | 9.642 (61.4%) |
| XOR addressing, head size 64 at two blocks per SM (the committed kernel) | | | 4.707 (66.1%) | 8.528 (70.4%) |

The same code limited to two blocks per SM takes 12% less time than at one block (4.707 against
5.356 ms causal, 8.528 against 9.642 ms). It still spills: per HMMA instruction it executes 0.023
local loads (`LDL`) in both shapes, which is about three per warp and key tile. A warp runs 128
HMMA per 64-key tile at head size 64.

## 5. Loading the next K tile after the softmax (dropped)

| Variant (`m128n64`) | d128 causal ms | d128 ms | d64 causal ms | d64 ms |
|---|---:|---:|---:|---:|
| Next K load after the softmax, one block per SM | 9.806 (60.9%) | 18.589 (62.2%) | 5.649 (53.1%) | 9.599 (61.4%) |
| Same, head size 64 at two blocks per SM | | | 4.776 (64.7%) | 8.761 (68.0%) |

Measured right after table 4, it is slower than table 4 except at d64 with one block per SM
(9.599 against 9.642 ms).

## 6. Independent accumulators in Q Kᵀ (reverted)

Measured first, before table 1. The `mma` instructions of Q Kᵀ were regrouped so that
consecutive ones write different accumulators. That order stayed in the code of tables 1 and 2
and was undone for table 3. Measured at d128 causal with `m128n64`:

| Variant | ms | Tensor pipe |
|---|---:|---:|
| Before | 9.405 | 64.2% |
| After | 9.407 | 64.4% |

No gain, and it holds the K fragments of a whole k-step in registers.

## Instruction mix

Executed SASS instructions of one call: Nsight Compute SourceCounters, d128 without mask,
`m128n64`, the reference kernel of table 1.

- **Total.** 382,353,408 instructions, of which 134,217,728 (35.1%) are `HMMA.1688`. That is
  1.85 other instructions per HMMA.
- **Per HMMA, floating point and shared memory.**

  | Instruction | Per HMMA | What it does |
  |---|---:|---|
  | FMUL | 0.258 | rescaling O |
  | `LDSM` | 0.250 | `ldmatrix` |
  | FFMA | 0.160 | |
  | FMNMX | 0.141 | |
  | MUFU.EX2 | 0.133 | |
  | F2F | 0.129 | FP32 to FP16 |
  | FADD | 0.125 | |
  | STS | 0.032 | |
  | LDG | 0.032 | |

- **Per HMMA, integer and moves.** IMAD 0.082, IADD3 0.073, CS2R 0.066, PRMT 0.064, LEA 0.053,
  ISETP 0.048, LOP3 0.037.

At head size 64 the committed kernel executes 2.86 other instructions per HMMA without the mask
and 2.98 with it: the same softmax work per score, half the HMMA.
