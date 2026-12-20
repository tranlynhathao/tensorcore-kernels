# Design of the FP16 GEMM

`C = alpha * A * B + beta * C` with row-major FP16 `A` (m x k), `B` (k x n) and `C` (m x n),
products accumulated in FP32, one rounding to FP16 on store. The target is the Tesla T4
(Turing, sm_75): 40 SMs, 64 KiB of shared memory and 64K registers per SM, 4 MiB of L2,
320 GB/s of GDDR6, 65 TFLOPS of FP16 tensor-core throughput at the 1590 MHz boost clock.

## What sm_75 offers and lacks

| Feature | sm_75 (T4) | Consequence |
|---|---|---|
| `mma.sync.m16n8k8` (FP16 in, FP32 accumulate) | yes | the main kernel issues it directly as PTX |
| `ldmatrix` (`.x4`, `.trans`) | yes | 8x8 fragments come from shared memory in one instruction per four matrices |
| `cp.async` (global to shared without registers) | no, sm_80+ | tiles travel global → registers → shared, and the pipeline is built in registers |
| BF16 tensor cores, FP8, TMA, `wgmma` | no | FP16 only; these belong to later milestones on newer GPUs |

## Kernel structure (`src/hgemm_mma.cu`)

Each thread block computes one `BM x BN` tile of C and walks k in steps of `BK = 32`.
The default configuration is 128 x 128 with four warps of 64 x 64; the others
(128 x 256, 256 x 128, 64 x 64, 128 x 128 with eight warps) are template instances of the
same kernel.

1. **Tile order.** Blocks are numbered in groups of 8 tile rows walked column by column, so
   that blocks running at the same time read the same columns of B from L2.
2. **Global loads.** The `A` and `B` tiles are cut into 16-byte chunks; consecutive threads
   take consecutive chunks of a row, so each warp reads whole 64- or 128-byte segments.
   Chunks outside the matrix are zero.
3. **Two-stage register pipeline.** In iteration `kt`, the loads of tile `kt + 1` are issued
   first, the tensor-core math on tile `kt` runs while they are in flight, and the loaded
   registers are then stored into the second shared-memory buffer. One `__syncthreads()` per
   iteration is enough: the buffer written in iteration `kt` was last read in iteration
   `kt - 1`, before the barrier that ended it.
4. **Swizzled shared memory.** `ldmatrix` reads, for each 8x8 matrix, eight rows of one
   16-byte column; a warp's 128-bit stores write eight consecutive chunks per phase. Both are
   free of bank conflicts when the eight chunks fall into eight different 16-byte slots of a
   128-byte line. The layout XORs the slot with the row (`slot ^ row % 8`); for the 64-byte-wide
   A tile, where two rows share a line, with the line (`slot ^ line % 8`). Without it, `ldmatrix`
   on A is a 4-way conflict and on B an 8-way conflict (the `noswizzle` ablation).
5. **Fragments.** Per 16-wide k step, each warp issues one `ldmatrix.x4` per 16-row slice of A
   (the A fragments of two k8 steps) and one `ldmatrix.x4.trans` per pair of 8-column slices of B,
   then `(WM / 16) * (WN / 8) * 2` `mma.sync.m16n8k8`.
6. **Epilogue.** `alpha * acc + beta * C_old` in FP32, one rounding, written as `half2` when the
   row start is 4-byte aligned. `C` is read only when `beta != 0`, so with `beta == 0` it may hold
   anything, NaN included.

All configurations use at most 48 KiB of shared memory and no local memory: `ptxas` reports
0 bytes of spills for every kernel (see `results/*/ptxas.txt`).

## Any shape, any stride, any alignment

The 16-byte load path needs every chunk to be fully inside or fully outside the matrix and
aligned: `A` and `B` 16-byte aligned, `lda`, `ldb`, `k` and `n` multiples of 8. When that does
not hold, the same kernel is instantiated with a loader that reads every element on its own,
with a bounds check, so ragged shapes, odd leading dimensions and pointers offset by one element
are all computed by the tensor-core kernel rather than by a slow fallback. Offsets are computed in
64 bits; operands larger than 2^31 elements are tested.

## Validation before launch (`src/api.cu`)

A call is rejected with a status, before any work is queued, when:

- a dimension is negative or above `INT32_MAX`, a leading dimension is below the row length, or
  an operand's extent overflows 64 bits;
- a pointer is null (unless it is never read: `alpha == 0`, `k == 0`) or not 2-byte aligned;
- `C` overlaps `A` or `B` (byte ranges, conservatively);
- a pointer, or the last byte of its extent, is not device or managed memory of the current
  device (this catches a host pointer and the common slicing mistakes, not every span that
  crosses into another allocation);
- the algorithm needs a newer GPU, or an option is out of range.

A rejected call leaves no pending CUDA error, so a caller's later `cudaGetLastError()` is not
polluted, and the context stays usable (tested). Kernels are launched with `cudaLaunchKernel`,
whose return value reports launch errors without reading the global error state.

## How correctness is established (`tests/`)

- **Bit-exact tests.** Inputs are small integers, so every product and partial sum is an exact
  FP32 value and the order of accumulation does not matter. An int64 reference applies the same
  epilogue; every algorithm must match it bit for bit, on aligned, ragged, padded, misaligned,
  `k = 0`, `alpha = 0`, `alpha`/`beta` and wide-range (FP16 rounding) cases.
- **Random-input tests.** An FP64 reference also returns `S = |alpha| sum |a b| + |beta c|`,
  which bounds the error: `2 (k + 3) 2^-23 S` before the final rounding, plus that rounding.
  No element may exceed the bound, and the RMS relative error must stay below 2^-10.
- **Out-of-bounds writes.** C is surrounded by a sentinel pattern, including a guard band after
  its last row; any changed sentinel is a failure.
- **NaN and Inf** propagate like IEEE arithmetic (host reference).
- **compute-sanitizer**: memcheck, racecheck, synccheck and initcheck over the quick suite.
  Padding between rows of A and B is left uninitialized on purpose, so initcheck proves it is
  never read.
- **Mutation check** (`scripts/mutation_check.sh`): ten planted bugs, from a swapped fragment
  register to a dropped barrier or a 32-bit row offset; the suite must fail on each one.
