# Optimization log

How the FP16 GEMM went from 2% to 84% of cuBLAS on a Tesla T4, what each step bought, and what is
still missing. Unless a line says otherwise, numbers are for 4096 x 4096 x 4096 at a fixed clock
and come from `results/2026-12-20_t4_colab/` (`ncu-profile-4096.csv`, `fixedclock/`,
`bench-*.csv`, `clock-probe.txt`); the 8192³ analysis is in `results/2026-12-20_t4_8192_diagnosis/`.
Kernel structure is described in [design.md](design.md).

## How the numbers are taken

The T4 is a 70 W card. Under sustained tensor-core load it reaches that cap and lowers its own
clock (`clock-probe.txt`, a 4096³ `torch.matmul` loop for 6 s per setting):

| Clock lock requested | TFLOPS | SM clock min / median / max (MHz) | Power (W) | Throttle reason |
|---|---:|---:|---:|---|
| none | 17.2 | 480 / 495 / 510 | 66.2 | power cap |
| 1590 MHz | 16.0 | 450 / 450 / 465 | 65.5 | power cap |
| 1200 MHz | 16.0 | 420 / 435 / 450 | 65.2 | power cap |
| 900 MHz | 17.0 | 450 / 465 / 480 | 65.8 | power cap |
| 600 MHz | 17.4 | 480 / 480 / 495 | 65.9 | power cap |
| 495 MHz | 17.3 | 480 / 480 / 495 | 65.9 | power cap |

Locking the clock with `nvidia-smi -lgc` does not help: the cap wins at every setting. A wall-clock
time therefore depends on temperature, on the kernel's own power draw and on what ran just before
it. An early version of the benchmark ran the kernels in a fixed rotation, so each kernel always
followed the same neighbour, and the same kernel measured far slower under one name (`auto`) than
under the other (`mma128x128`). Two methods replaced it:

- **Fixed clock.** Nsight Compute locks the SM clock at the 585 MHz base value
  (`--clock-control base`) and flushes all caches before every launch; each kernel runs three
  times and the median counts. This compares kernels at equal clocks. The profiler also records
  the clock each launch actually ran at, which matters below.
- **Wall clock.** `tck_bench` times every kernel with CUDA events, flushing L2 before each call.
  In each round all kernels run once in a freshly shuffled order (fixed seed), and the reported
  ratio is the median over rounds of cuBLAS's time divided by the kernel's time in that round.
  Kernels that run close together see similar clocks, so the ratio is steadier than either time.

## The steps

| Step | ms | Share of cuBLAS | Tensor pipe busy | `ldmatrix` wavefronts / instr | Shared store wavefronts / instr |
|---|---:|---:|---:|---:|---:|
| 0. Naive, one thread per output | — | 2% (wall clock, 2048³) | — | — | — |
| 1. WMMA API, padded shared memory | 14.62 | 45% | 39% | — | 5.9 |
| 2. `mma.sync` + `ldmatrix`, plain layout | 21.68 | 30% | 27% | 24 | 4 |
| 3. + XOR-swizzled shared memory | 7.68 | 85% | 75% | 4 | 4 |
| 4. + 2-stage register pipeline | 7.76 | 84% | 78% | 4 | 4 |
| cuBLAS (`turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn`) | 6.54 | 100% | 88% | 4 | 3.6 |

A 16-byte access by a full warp, and an `ldmatrix.x4`, take 4 wavefronts when no two threads hit
the same shared-memory bank; more means bank conflicts serialize them.

**0. Naive.** FP32 multiply-adds on the CUDA cores; the tensor cores are idle. It is the
correctness baseline and shows the scale of the problem: 0.3–0.4 TFLOPS.

**1. WMMA.** The `nvcuda::wmma` API puts the tensor cores to work through a 128 x 128 x 32 tile
with padded shared memory. 45% of cuBLAS, but the tensor pipe is busy only 39% of the time.

**2. `mma.sync` and `ldmatrix` without a swizzle: slower than WMMA.** Issuing PTX directly gives
control of fragment layout and register use, but with a plain row-major shared-memory tile every
`ldmatrix.x4` takes 24 wavefronts instead of 4. Each 8 x 8 matrix reads eight rows of one 16-byte
column; in a plain layout those rows share banks, a 4-way conflict on the 64-byte-wide A tile and
an 8-way conflict on B, six-fold on average. The lower-level instruction alone bought nothing; the
memory layout decides.

**3. XOR swizzle: 2.8 times faster than step 2.** The 16-byte slot of each chunk is XORed with its
row (`slot ^ row % 8`, or the line for the A tile, where two rows share a 128-byte line). Both the
`ldmatrix` reads and the 16-byte stores that fill the tile drop to 4 wavefronts: no conflicts. 85%
of cuBLAS.

**4. Two-stage register pipeline: no measurable gain on the T4.** Turing has no `cp.async`, so
the overlap is built in registers: the global loads of tile `k + 1` are issued before the math on
tile `k`, and stored to the second shared-memory buffer afterwards. At the fixed clock the
pipelined kernel is 1% slower than the single-stage one at 4096³; on the wall clock it is 86%
against 83% at 4096³ and 78% against 79% at 2048³, within run-to-run noise. Across the 20 shapes
of the fixed-clock table the single-stage kernel is the fastest tck kernel at 9, by up to 4
points. A likely reason (not yet tested): at 252 registers per thread two 128-thread blocks fit
on an SM, and one block's loads already overlap the other block's math. `auto` still uses the
pipelined kernel; the choice should be made on a fresh run.

## Tile shapes

All are instances of the same kernel (fixed clock, 4096³):

| Tile, warps | Registers / thread | Blocks / SM | Tensor pipe busy | DRAM read MB | ms | Share of cuBLAS |
|---|---:|---:|---:|---:|---:|---:|
| 128 x 128, 4 warps of 64 x 64 (default) | 252 | 2 | 78% | 684 | 7.76 | 84% |
| 128 x 256, 8 warps of 64 x 64 | 242 | 1 | 57% | 498 | 10.08 | 65% |
| 256 x 128, 8 warps of 64 x 64 | 246 | 1 | 55% | 620 | 10.59 | 62% |
| 128 x 128, 8 warps of 64 x 32 | 158 | 1 | 52% | 1613 | 11.18 | 59% |
| 64 x 64, 4 warps of 32 x 32 | 96 | 5 | 43% | 1344 | 14.07 | 46% |
| cuBLAS, 256 x 128 | 234 | 1 | 88% | 646 | 6.54 | 100% |

cuBLAS and tck's big tiles run the same 8 warps per SM, and tck's big tiles even read less from
DRAM, yet they keep the tensor pipe busy only 55–57% of the time against cuBLAS's 88%. Closing that
gap is the main open problem: a big tile with the default kernel's efficiency per cycle would also
fix the 8192³ case below.

## Choosing a kernel (`auto`)

`m <= 64` takes the 64 x 64 tile; otherwise the 128 x 128 tile when its tiles number at least the
SM count (40 on the T4), else 64 x 64. In this run `auto` is within 2 points of the best tck kernel
at every fixed-clock shape except 8192³ and the shapes where the single-stage variant leads.

## Known issue: 8192³ at 47% of cuBLAS

At 8192³ the 128 x 128 kernel reads 16.8 GB from DRAM, against 3.8 GB for cuBLAS; its L2 hit rate
falls to 45% with the 16 KiB row stride. That traffic costs power: the board reaches its cap and
runs the kernel at about 320 MHz although Nsight Compute locked 585 MHz. Counted in cycles, the
kernel does 85% of cuBLAS's work, the same as at 6144³; the whole loss is the clock. Padding the
rows to 8256 elements cuts the traffic to 7.2 GB and gives 83% of cuBLAS. The raster group (how
many tile rows are launched side by side) changes the traffic a lot: at 8192³ a group of 2 reads
8.9 GB and the default of 8 reads 16.5 GB; at 4096³ and 6144³ a group of 4 reads the least.

## Decode shapes (m = 16)

For the 16-row layers of a decoder, cuBLAS splits k across blocks and adds a reduction kernel
(`splitKreduce_kernel`); tck runs 64-row tiles of which only 16 rows hold data. At the fixed clock
cuBLAS wins (tck at 66–84%); on the wall clock, where these memory-bound calls run at a higher
clock, tck is at 79–109%.

## Next steps

1. Cut the DRAM traffic of large problems: a 256 x 128 tile as efficient per cycle as the 128 x 128
   one, or a raster group chosen by problem size. Target: 90% of cuBLAS at equal clocks, 8192³
   included.
2. Decide between the single-stage and the pipelined kernel for `auto` from a fresh run.
3. Decode shapes: 16-row tiles and split-k.
4. Beyond GEMM on the same hardware: a fused attention kernel built on `mma.sync.m16n8k8`, and an
   INT8 GEMM on the T4's integer tensor cores.

## Reproduce

```bash
scripts/colab.sh up
scripts/colab.sh push
scripts/colab.sh run results/t4 all
scripts/colab.sh pull results/t4
python3 scripts/summarize.py results/t4
scripts/colab.sh down
```
