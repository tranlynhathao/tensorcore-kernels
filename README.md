# tensorcore-kernels

Hand-written FP16 kernels for NVIDIA tensor cores, in CUDA C++ with inline PTX (`mma.sync`,
`ldmatrix`): a GEMM measured against cuBLAS, and a fused attention forward kernel measured
against FlashAttention 1 and PyTorch on the same GPU. First target: the **Tesla T4** (Turing,
sm_75), the GPU Google Colab offers.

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

## Attention on a Tesla T4 (Colab, 2026-12-21)

`tck.attention` computes softmax(scale · Q Kᵀ + mask) V in one kernel, FlashAttention-style:
- causal or not;
- grouped-query attention (several query heads per KV head);
- head size 64 or 128, with a log-sum-exp output for a later merge.

FlashAttention 2 and 3, and PyTorch's flash and cuDNN backends, need sm_80 or newer and do not
run on a T4. tck is therefore compared with what does run there:
- **FlashAttention 1.0.9**, the last release with Turing support, built from source for sm_75
  (`scripts/build_flash_attn1.sh`);
- PyTorch's `scaled_dot_product_attention` with its **memory-efficient** backend (a CUTLASS
  kernel);
- the same function with its **math** backend.

Both clocks are used, as above. "x" is the time of the other implementation divided by tck's
time, in the same round, median of 15 rounds. Above 1 means tck is faster.

Prefill, 4096 queries × 4096 keys (head size 128: batch 2, 16 heads; GQA: 32 query heads,
8 KV heads):

| Shape | tck ms (wall) | tck TFLOPS | x PyTorch memory-efficient | x FlashAttention 1 | Tensor pipe busy at fixed clock: tck / PyTorch / FA1 |
|---|---:|---:|---:|---:|---:|
| head 128 | 12.01 | 22.9 | 2.25 | 2.57 | 66% / 30% / 27% |
| head 128, causal | 6.41 | 21.4 | 2.10 | 2.50 | 63% / 30% / 26% |
| head 64, causal | 2.59 | 26.6 | 2.12 | 1.90 | 66% / 30% / 36% |
| GQA 32/8, head 128, causal | 6.38 | 21.5 | 2.19 | 2.59 | 64% / 30% / 26% |

Decode, one new token against a cache of K keys (head size 128):

| Shape | tck ms (wall) | K+V read GB/s | x PyTorch memory-efficient | x FlashAttention 1 |
|---|---:|---:|---:|---:|
| GQA 32/8, batch 1, 16k keys | 0.272 | 247 | 4.76 | 4.13 |
| GQA 32/8, batch 1, 64k keys | 1.002 | 268 | 5.08 | 4.39 |
| GQA 32/8, batch 8, 16k keys | 1.969 | 273 | 4.64 | 4.59 |
| MHA 32 heads, batch 1, 16k keys | 1.258 | 214 | 1.14 | 1.12 |

All 22 shapes, the fixed-clock tables and the clock log:
[`results/2026-12-21_t4_attention/`](results/2026-12-21_t4_attention/).

- **Prefill.** Over all 11 prefill shapes tck is 1.8–2.3 times as fast as PyTorch's kernel and
  1.8–2.7 times as fast as FlashAttention 1, at either clock.
  - At the fixed clock it keeps the tensor pipe busy 55–71% of the time, against 24–38% for
    the other two.
  - The math backend is 11–50 times slower.
- **Decode with grouped-query attention.** tck is 3.0–5.1 times as fast on the wall clock.
  - tck reads K and V once per group of query heads; the baselines get K and V expanded to every
    query head (outside the timing) and read them once per query head.
  - A split over the keys keeps the 40 SMs busy at batch 1, merged by a second kernel.
- **Decode with one KV head per query head.** All implementations read the same bytes and are
  bound by memory bandwidth, so tck is only 1.11–1.17 times as fast on the wall clock. With head
  size 64 at batch 8 it is 1.44–1.80 times as fast.
- **Not yet done.** There is no backward pass. Head sizes other than 64 and 128 are refused.

Design, semantics (the causal mask is aligned to the bottom-right corner, as in decoding with a
KV cache) and the optimization log: [docs/attention.md](docs/attention.md).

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

The attention kernel passed the following on the same T4 (`results/2026-12-21_t4_attention/`):

| Check | What it shows |
|---|---|
| Lookup test | each query matches one key, whose score is above every other by at least 2048; O must equal that key's V row bit for bit (every kernel, head size, mask and split, with GQA, ragged sizes and broadcast K/V) |
| Uniform test | with K = 0 every visible key has the same weight; O must equal the exact mean of the visible V rows, which catches a mask that is off by one key |
| Random inputs vs FP64 | error never above a derived worst-case bound; RMS relative error below 2^-10; log-sum-exp within its bound |
| NaN in one key | reaches exactly the rows that see that key |
| Sentinels around O and LSE | no write outside the outputs |
| compute-sanitizer memcheck, racecheck, synccheck, initcheck | 0 errors, 0 hazards |
| Argument validation | 27 bad calls (sizes, scale, pointers, strides, aliasing, workspace) each return their status; no crash, no pending CUDA error |
| Mutation check | eleven planted attention bugs (causal diagonal off by one, diagonal tile left unmasked, dropped rescale, wrong GQA head mapping, missing barrier, key-tail over-read, unnormalized split merge, workspace too small, missing aliasing check, ...); the suite fails on every one |
| PyTorch tests | 209 tests against an FP32 reference and PyTorch's own SDPA |

In all, 2917 C++ checks and 209 PyTorch tests. How they work: [docs/attention.md](docs/attention.md).

## Using it

C++ (`include/tck/tck.h`):

```cpp
#include "tck/tck.h"

// C = alpha * A * B + beta * C, row-major FP16, FP32 accumulation
tck::Status s = tck::hgemm(m, n, k, 1.0f, A, lda, B, ldb, 0.0f, C, ldc, stream);
if (s != tck::Status::kSuccess) std::fprintf(stderr, "%s\n", tck::status_string(s));

// Attention, [batch, heads, seq, head_dim] tensors; strides in elements for batch, head, seq
tck::AttentionArgs a;
a.batch = b; a.heads_q = 32; a.heads_kv = 8; a.seq_q = sq; a.seq_k = sk; a.head_dim = 128;
a.q = q; a.k = k; a.v = v; a.o = o;              // plus a.q_strides, a.k_strides, ...
a.scale = 1.0f / std::sqrt(128.0f);
a.causal = true;
tck::AttentionPlan plan;                         // which kernel, how many key splits, workspace
tck::attention_plan(a, {}, &plan);
tck::AttentionOptions opt;
opt.workspace = workspace; opt.workspace_bytes = plan.workspace_bytes;
s = tck::attention(a, stream, opt);
```

PyTorch (`python/`):

```python
import torch, tck

a = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.half)
c = tck.hgemm(a, b)                           # like a @ b, FP32 accumulation
tck.hgemm(a, b, c, alpha=0.5, beta=1.0)       # c = 0.5 a @ b + c, in place
tck.hgemm(a[:, 1:], b[1:], algo="mma64x64")   # strided, misaligned views work too

q = torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.half)
k = torch.randn(1, 8, 4096, 128, device="cuda", dtype=torch.half)   # 8 KV heads: GQA
v = torch.randn_like(k)
o = tck.attention(q, k, v, causal=True)       # like scaled_dot_product_attention(..., enable_gqa=True)
o, lse = tck.attention(q[:, :, -1:], k, v, return_lse=True)   # one decode step, keys split automatically
```

## Building and running

On any Linux machine with an NVIDIA GPU (sm_75 or newer) and the CUDA toolkit:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # -DCMAKE_CUDA_ARCHITECTURES=75 by default
cmake --build build -j
./build/tck_test                                 # correctness, all algorithms
./build/tck_bench --suite square                 # against cuBLAS
./build/tck_test_attention                       # attention correctness, every kernel and split
python bench/bench_attention.py --suite all      # attention against FlashAttention 1 and PyTorch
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
| `src/api.cu` | GEMM argument validation and dispatch |
| `src/hgemm_mma.cu` | the GEMM kernel: `mma.sync` + `ldmatrix` + swizzle + 2-stage pipeline |
| `src/hgemm_wmma.cu`, `src/hgemm_simple.cu` | WMMA and naive baselines, `beta * C` scaling |
| `src/common.cuh` | GEMM tile loader, epilogue, tile rasterization |
| `src/attention.cu` | the attention kernels (prefill and decode configurations) and the split-merge kernel |
| `src/attention_api.cu` | attention argument validation, kernel and split choice |
| `src/ptx.cuh`, `src/params.h` | inline PTX wrappers shared by both kernels; kernel parameter structs |
| `tests/` | correctness drivers and reference kernels |
| `bench/` | cuBLAS comparison, accuracy and profiling driver; attention benchmark against FlashAttention 1 and PyTorch |
| `python/` | PyTorch extension and its tests |
| `demo/` | a short tour to run on any NVIDIA GPU, such as a Colab T4 |
| `scripts/` | T4 suite, Colab driver, mutation check, spill check, FlashAttention 1 build for sm_75, result tables |
| `docs/` | design notes and optimization logs of both kernels |
| `.github/workflows/` | CI: compiles everything for sm_75 with warnings as errors, and fails on register spills outside one measured, listed exception (no GPU on the runners) |
| `results/` | logs and CSVs of each T4 run |

## License

MIT, see [LICENSE](LICENSE). `scripts/build_flash_attn1.sh` downloads FlashAttention 1.0.9
(BSD 3-Clause) to build a benchmark baseline; none of its code is part of this repository.
