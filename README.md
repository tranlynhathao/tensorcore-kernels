# tensorcore-kernels

Hand-written FP16 GEMM for NVIDIA tensor cores, in CUDA C++ with inline PTX
(`mma.sync`, `ldmatrix`), measured against cuBLAS on the same GPU. First target: the
**Tesla T4** (Turing, sm_75), the GPU Google Colab offers.

## Results on a Tesla T4 (Colab, 2026-12-20)

One run of the full suite (`results/2026-12-20_t4_colab/`, CUDA 13.0, cuBLAS 13.1). Two kinds of
timing, because the T4's 70 W power cap moves its clock: under sustained tensor-core load it runs
at 435–495 MHz instead of its 1590 MHz boost, and locking the clock does not stop that
(`clock-probe.txt`).

- **Fixed clock**: Nsight Compute locks the SM clock at the 585 MHz base value and flushes the
  caches before every launch; median of 3 launches. This compares kernels at equal clocks.
- **Wall clock**: CUDA events, as a program sees it. Every kernel is timed next to cuBLAS in each
  round, in a shuffled order, and the figure is the median of the per-round ratios. It is noisy:
  at 2048 x 28672 x 4096 the same kernel measured 91% as `auto` and 79% under its own name.

Speed of `tck.hgemm` (`algo="auto"`) as a share of cuBLAS's speed:

| Shape (m x n x k) | Fixed clock | Wall clock |
|---|---:|---:|
| 512 x 512 x 512 | 81% | 91% |
| 1024 x 1024 x 1024 | 78% | 80% |
| 2048 x 2048 x 2048 | 76% | 77% |
| 4096 x 4096 x 4096 | 84% | 84% |
| 6144 x 6144 x 6144 | 84% | 84% |
| 8192 x 8192 x 8192 | **47%** (known issue, below) | 47% |
| decode, 16 x 4096 x 4096 | 83% | 109% |
| decode, 16 x 28672 x 4096 | 66% | 79% |
| 256 x 4096 x 4096 | 82% | 82% |
| prefill, 2048 x 4096 x 4096 | 82% | 82% |
| prefill, 2048 x 28672 x 4096 | 84% | 91% |

- **Large problems: 82–84% of cuBLAS at equal clocks.** At 4096³ cuBLAS keeps the tensor pipe
  busy 88% of the time and tck 78%. cuBLAS uses a 256 x 128 tile at 234 registers per thread;
  tck's 128 x 128 kernel uses 252, and tck's own 256 x 128 and 128 x 256 tiles reach only 55–57%.
- **Known issue at 8192³.** The 128 x 128 kernel reads 16.8 GB from DRAM there, against
  cuBLAS's 3.8 GB (L2 hit rate 45% at the 16 KiB row stride). The board reaches its power cap and
  drops the clock to about 320 MHz even under Nsight Compute's lock. Per clock cycle the kernel
  still does 85% of cuBLAS's work; padding the rows to 8256 elements gives 83%. Data and
  reproduction: [`results/2026-12-20_t4_8192_diagnosis/`](results/2026-12-20_t4_8192_diagnosis/).
- **Decode shapes (m = 16).** cuBLAS splits k across blocks and adds a reduction kernel; tck runs
  64-row tiles of which 16 rows are real. At equal clocks cuBLAS wins (66–84%). On the wall
  clock these memory-bound calls run at a higher clock and tck is at 79–109%.
- **Accuracy.** The same RMS relative error as cuBLAS against an FP64 reference (2.08e-4 at
  4096³), every element within its derived error bound (at most 5% of it at 4096³), and a lower
  error than cuBLAS at k = 8192 (RMS 2.08e-4 against 2.93e-4).

How the kernel got there, at 4096³ and fixed clock (full story in
[docs/optimization-log.md](docs/optimization-log.md)):

| Step | ms | Share of cuBLAS | Tensor pipe busy | `ldmatrix` wavefronts per instruction |
|---|---:|---:|---:|---:|
| WMMA API, padded shared memory | 14.62 | 45% | 39% | — |
| `mma.sync` + `ldmatrix`, plain shared-memory layout | 21.68 | 30% | 27% | 24 (6-way bank conflicts) |
| + XOR-swizzled shared memory | 7.68 | 85% | 75% | 4 (conflict-free) |
| + 2-stage register pipeline | 7.76 | 84% | 78% | 4 |
| cuBLAS | 6.54 | 100% | 88% | 4 |

The naive kernel (one thread per output, FP32 FMA) runs at 2% of cuBLAS (wall clock, 2048³).

## Correctness and safety evidence

Every number above comes from kernels that passed all of the following on the same T4
(logs in `results/`):

| Check                                                       | What it shows                                                                                                                                     |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Bit-exact tests (int64 reference)                           | every algorithm, aligned / ragged / padded / misaligned / `k = 0` / `alpha = 0` / `alpha`, `beta` shapes, matches bit for bit                     |
| Random inputs vs FP64                                       | error never above a derived worst-case bound; RMS relative error at the FP16 rounding floor                                                       |
| Sentinel and guard band around C                            | no write outside the output matrix                                                                                                                |
| NaN-poisoned padding                                        | no read past the end of a row of A or B                                                                                                           |
| NaN / Inf inputs                                            | propagate like IEEE arithmetic                                                                                                                    |
| compute-sanitizer memcheck, racecheck, synccheck, initcheck | 0 errors, 0 hazards                                                                                                                               |
| A operand of 2^31 + 262144 elements                         | 64-bit offsets are correct                                                                                                                        |
| Argument validation                                         | bad shapes, strides, null / misaligned / host pointers, aliasing return a status; no crash, no pending CUDA error                                 |
| Mutation check                                              | ten planted kernel bugs (swapped fragment register, dropped barrier, 32-bit row offset, off-by-one predicates, ...); the suite fails on every one |

How each of these works: [docs/design.md](docs/design.md).

## Using it

C++ (`include/tck/tck.h`):

```cpp
#include "tck/tck.h"

// C = alpha * A * B + beta * C, row-major FP16, FP32 accumulation
tck::Status s = tck::hgemm(m, n, k, 1.0f, A, lda, B, ldb, 0.0f, C, ldc, stream);
if (s != tck::Status::kSuccess) std::fprintf(stderr, "%s\n", tck::status_string(s));
```

PyTorch (`python/`):

```python
import torch, tck

a = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
c = tck.hgemm(a, b)                           # like a @ b, FP32 accumulation
tck.hgemm(a, b, c, alpha=0.5, beta=1.0)       # c = 0.5 a @ b + c, in place
tck.hgemm(a[:, 1:], b[1:], algo="mma64x64")   # strided, misaligned views work too
```

## Building and running

On any Linux machine with an NVIDIA GPU (sm_75 or newer) and the CUDA toolkit:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # -DCMAKE_CUDA_ARCHITECTURES=75 by default
cmake --build build -j
./build/tck_test                                 # correctness, all algorithms
./build/tck_bench --suite square                 # against cuBLAS
pip install --no-build-isolation ./python && pytest python/tests
python demo/demo.py                              # correctness, input checks, optimization steps, speed
```

On a Colab T4 from a laptop without an NVIDIA GPU, with the
[Colab CLI](https://github.com/googlecolab/google-colab-cli) (`google-colab-cli`, tested with 0.8.1) signed in:

```bash
scripts/colab.sh up                          # starts a T4 runtime (uses Colab compute units)
scripts/colab.sh push                        # copies this working tree
scripts/colab.sh run results/t4 all          # build, tests, sanitizers, mutation check, benchmarks, ncu
scripts/colab.sh pull results/t4             # brings the logs and CSVs back
scripts/colab.sh down                        # stops the runtime
python3 scripts/summarize.py results/t4      # Markdown tables from the CSVs
```

## Layout

| Path                                       | Contents                                                                          |
| ------------------------------------------ | --------------------------------------------------------------------------------- |
| `include/tck/tck.h`                        | public API                                                                        |
| `src/api.cu`                               | argument validation and dispatch                                                  |
| `src/hgemm_mma.cu`                         | the main kernel: `mma.sync` + `ldmatrix` + swizzle + 2-stage pipeline             |
| `src/hgemm_wmma.cu`, `src/hgemm_simple.cu` | WMMA and naive baselines, `beta * C` scaling                                      |
| `src/common.cuh`                           | tile loader, epilogue, tile rasterization                                         |
| `tests/`                                   | correctness driver and reference kernels                                          |
| `bench/`                                   | cuBLAS comparison, accuracy and profiling driver                                  |
| `python/`                                  | PyTorch extension and its tests                                                   |
| `demo/`                                    | a short tour to run on any NVIDIA GPU, such as a Colab T4                         |
| `scripts/`                                 | T4 suite, Colab driver, mutation check, result tables                             |
| `docs/`                                    | design notes and the optimization log                                             |
| `.github/workflows/`                       | CI: compiles everything for sm_75 with warnings as errors (no GPU on the runners) |
| `results/`                                 | logs and CSVs of each T4 run                                                      |
