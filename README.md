# tensorcore-kernels

Hand-written FP16 GEMM for NVIDIA tensor cores, in CUDA C++ with inline PTX
(`mma.sync`, `ldmatrix`), measured against cuBLAS on the same GPU. First target: the
**Tesla T4** (Turing, sm_75), the GPU Google Colab offers.

<!-- RESULTS -->

## Correctness and safety evidence

Every number above comes from kernels that passed all of the following on the same T4
(logs in `results/`):

| Check | What it shows |
|---|---|
| Bit-exact tests (int64 reference) | every algorithm, aligned / ragged / padded / misaligned / `k = 0` / `alpha = 0` / `alpha`, `beta` shapes, matches bit for bit |
| Random inputs vs FP64 | error never above a derived worst-case bound; RMS relative error at the FP16 rounding floor |
| Sentinel and guard band around C | no write outside the output matrix |
| NaN-poisoned padding | no read past the end of a row of A or B |
| NaN / Inf inputs | propagate like IEEE arithmetic |
| compute-sanitizer memcheck, racecheck, synccheck, initcheck | 0 errors, 0 hazards |
| A operand of 2^31 + 262144 elements | 64-bit offsets are correct |
| Argument validation | bad shapes, strides, null / misaligned / host pointers, aliasing return a status; no crash, no pending CUDA error |
| Mutation check | ten planted kernel bugs (swapped fragment register, dropped barrier, 32-bit row offset, off-by-one predicates, ...); the suite fails on every one |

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

| Path | Contents |
|---|---|
| `include/tck/tck.h` | public API |
| `src/api.cu` | argument validation and dispatch |
| `src/hgemm_mma.cu` | the main kernel: `mma.sync` + `ldmatrix` + swizzle + 2-stage pipeline |
| `src/hgemm_wmma.cu`, `src/hgemm_simple.cu` | WMMA and naive baselines, `beta * C` scaling |
| `src/common.cuh` | tile loader, epilogue, tile rasterization |
| `tests/` | correctness driver and reference kernels |
| `bench/` | cuBLAS comparison, accuracy and profiling driver |
| `python/` | PyTorch extension and its tests |
| `demo/` | a short tour to run on any NVIDIA GPU, such as a Colab T4 |
| `scripts/` | T4 suite, Colab driver, mutation check, result tables |
| `docs/` | design notes |
| `.github/workflows/` | CI: compiles everything for sm_75 with warnings as errors (no GPU on the runners) |
| `results/` | logs and CSVs of each T4 run |
