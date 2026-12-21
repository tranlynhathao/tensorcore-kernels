# Attention forward kernel

`tck::attention` (`src/attention.cu`, `src/attention_api.cu`) computes, for every batch entry and
query head,

O = softmax(scale · Q Kᵀ + mask) V

with FP16 inputs and output, and FP32 scores, softmax and accumulators. Q is
`[batch, heads_q, seq_q, head_dim]`, K and V are `[batch, heads_kv, seq_k, head_dim]`, and any
strides are accepted as long as `head_dim` is contiguous. `heads_q` must be a multiple of
`heads_kv` (multi-query and grouped-query attention); `head_dim` is 64 or 128. The kernel can also
return the log-sum-exp of each row, as a backward pass or a later merge would need. It is a
FlashAttention-style kernel: the scores never leave the chip, and K and V are read once per
group of query heads.

## Why a new kernel on the T4

The fast fused attention kernels in use today need sm_80 or newer. FlashAttention 2 and 3 do, and
so do PyTorch's flash and cuDNN backends. On the Colab T4, PyTorch 2.14 refuses both ("Flash
attention only supports gpu architectures in the range [sm80, sm121]"). What runs on a T4, and
what tck is compared with:

| Baseline | What it is |
|---|---|
| FlashAttention 1.0.9 | the last FlashAttention release that runs on Turing, built from source for sm_75 by `scripts/build_flash_attn1.sh` (unchanged code; the build flags are set for sm_75 only and C++20) |
| PyTorch SDPA, memory-efficient backend | the CUTLASS kernel from xFormers (`fmha_cutlassF_f16_aligned_32x128_rf_sm75` on this GPU) |
| PyTorch SDPA, math backend | `softmax(Q Kᵀ) V` as separate operations, with the score matrix in memory |

Neither FlashAttention 1 nor PyTorch's kernels share K and V between the query heads of a group,
so the benchmark expands K and V to `heads_q` heads for them, before any timing. That is their
most favourable input: they read more bytes, but pay nothing for the copy.

## Kernel structure

1. **Work split.** One block per (row block, key split, batch, KV head). Its rows are *virtual
   rows*: with `group = heads_q / heads_kv`, row `r` is query row `r / group` of query head
   `hk · group + r % group`. All the query heads that share a KV head go through the same block,
   so every K and V tile is read once per group, not once per query head. In a decode step with
   8 KV heads and 32 query heads this reads a quarter of the bytes that per-head kernels read.
2. **Q** is loaded once, stored into shared memory and moved into registers as `ldmatrix`
   fragments (`head_dim / 4` registers per 16 rows). Its shared memory is then reused for K and V.
3. **K and V.** sm_75 has no `cp.async`: every thread loads 16-byte chunks into registers and
   stores them into XOR-swizzled shared memory (chunk' = chunk ^ (row % 8)), which keeps both the
   128-bit stores and `ldmatrix` free of bank conflicts. One K and one V buffer: V(t) is in flight
   during Q K(t)ᵀ, K(t + 1) during the softmax and P V(t); two barriers per key tile.
4. **S = Q Kᵀ** with `mma.sync.m16n8k8` (FP16 in, FP32 accumulate); K fragments come from
   `ldmatrix.x4`. A lane's `ldmatrix` address for every k-step is one register XOR a constant
   (the swizzle only flips address bits 5 and 6 within a 128-byte row), so the addresses cost
   one register per operand.
5. **Online softmax in base 2.** The scale times log2(e) is folded into one FMA per score,
   followed by `ex2.approx.ftz`. Each row keeps its running maximum m and sum l in registers; the
   four lanes that hold a row reduce the maximum with two shuffles. Masks are applied only to the
   key tiles that reach past the most restrictive row of the block.
6. **P V without shared memory.** The FP32 accumulator fragment of S has the layout of the FP16 A
   fragment of the next `mma`, so P is converted in registers and fed straight in. V fragments come
   from `ldmatrix.x4.trans`.
7. **Epilogue.** l is summed over the four lanes of the row, O = acc / l (correctly rounded
   division) is written with 16-byte stores, and the log-sum-exp is (m · scale · log2 e + log2 l) ·
   ln 2.

## Configurations

| `algo` | Rows per block | Warps | Keys per tile | Used by `auto` for | Registers (D = 64 / 128) | Blocks per SM (D = 64 / 128) |
|---|---:|---|---:|---|---:|---:|
| `m16n64` | 16 | 4, each taking a quarter of every key tile | 64 | up to 16 rows per KV head (decoding) | 109–114 / 178–182 | 4 / 2 |
| `m64n64` | 64 | 4, 16 rows each | 64 | 17–64 rows | 158–168 / 226–230 | 3 / 2 |
| `m128n64` | 128 | 8, 16 rows each | 64 | more rows | 128 / 208–216 | 2 / 1 |

Rows count virtual rows (`seq_q · group`). Registers per thread come from `ptxas`, over the four
causal and split variants of each kernel (`results/2026-12-21_t4_attention/ptxas.txt`). Blocks per SM
follow from them (65,536 registers per SM, allocated in units of 256 per warp) and from shared
memory (64 KiB per SM; 16 KiB per block at head size 64, 32 KiB at 128). Nsight Compute reports
the same limit of 1 block for `m128n64` at head size 128.

- In `m16n64`, the four warps share the same 16 rows and split each key tile among themselves;
  at the end, warps 1 to 3 leave (m, l, O) in shared memory and warp 0 merges them. This gives a
  decode step four warps of memory traffic per block without wasting rows of the 16-row `mma`.
- `m128n64` with `head_dim` 64 is limited to 128 registers (`__launch_bounds__(256, 2)`) so that
  two blocks share an SM. `ptxas` then keeps a few loop invariants in local memory: 20–36 bytes
  of spill stores per variant, and about three local loads per warp and key tile when it runs. The
  same code still takes 12% less time than at one block per SM (4.71 against 5.36 ms, d64 causal
  4096 × 4096, fixed clock; log below). `scripts/check_spills.py` accepts spills in this one
  configuration, up to a budget, and fails the build on any other.

## Split over the keys (flash-decoding)

A block handles all keys of its rows unless the keys are split. With `num_splits = s > 1`, `s`
blocks share the key tiles of one row block. Each writes its unnormalized FP32 O and (m · scale ·
log2 e, l) per row into a workspace, and a second kernel merges them:
O = Σ exp2(mᵢ − M) Oᵢ / Σ exp2(mᵢ − M) lᵢ with M the largest mᵢ. Splits that saw no visible key
(l = 0) are skipped.

`num_splits = 0` (the default) chooses a count:
- The keys are split only when the row blocks occupy less than 80% of the SMs, each split
  keeping at least two key tiles. A call with few row blocks reads K and V once and is bound by
  memory bandwidth, and on the T4 one block per SM already draws most of it (sweep below).
- Among the allowed counts, the fewest splits whose wave efficiency (the share of SMs busy over
  the waves the grid needs) is within 85% of the best one win. This is the rule FlashAttention 2
  uses.

The workspace is `splits · batch · heads_q · seq_q · (head_dim + 2) · 4` bytes, and
`attention_plan` reports it.
- The PyTorch binding allocates it from PyTorch's caching allocator.
- A C++ caller passes it in `AttentionOptions`. Without it, an automatic split falls back to a
  single pass, and an explicit split is refused.

Speed against the split count, measured on the wall clock. Each figure is the median over 25
rounds of t(1 pass) / t(s splits) in the same round, so above 1 means the split helped. The calls
come in a shuffled order, each after an L2 flush (`results/2026-12-21_t4_attention/splits.csv`):

| Batch, query heads, KV heads, queries, keys, head size | Row blocks | Auto | 1 pass, GB/s | 2 splits | 4 splits | 5 splits | 8 splits | 32 splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1, 32, 32, 1, 4096, 128 | 32 | 1 | 221 | 1.05 | 1.01 | 1.02 | 0.96 | 0.88 |
| 1, 32, 32, 1, 16384, 128 | 32 | 1 | 258 | 1.00 | 1.00 | 1.00 | 0.95 | 0.97 |
| 8, 16, 16, 1, 4096, 64 | 128 | 1 | 264 | 0.99 | 0.98 | 0.98 | 0.98 | 0.94 |
| 8, 32, 8, 1, 4096, 128 | 64 | 1 | 263 | 0.97 | 0.95 | 0.96 | 0.95 | 0.88 |
| 4, 32, 8, 4, 4096, 128 | 32 | 1 | 252 | 0.96 | 0.94 | 0.93 | 0.90 | 0.73 |
| 1, 32, 8, 1, 4096, 128 | 8 | 5 | 117 | 1.67 | 1.71 | 1.68 | 1.63 | 1.35 |
| 1, 32, 8, 1, 16384, 128 | 8 | 5 | 130 | 1.92 | 1.95 | 1.94 | 1.90 | 1.76 |

With 32 or more row blocks, no split count beats a single pass by more than 5%, and most lose.
The one 5% gain (2 splits, 32 heads, 4096 keys) is not taken by the rule. With 8 row blocks,
every split from 2 to 8 is within 5% of the best count, and the 5 splits the rule picks are within
1.5% of it.

## Semantics

- **Causal mask, aligned to the bottom-right corner:** query i sees key j when
  j ≤ i + seq_k − seq_q, as in decoding with a KV cache and in FlashAttention 2.1 and later. When
  seq_q = seq_k this is the usual lower triangle, the same as PyTorch's `is_causal`; when they
  differ, PyTorch aligns the triangle to the top-left corner instead.
- **A row that sees no key** (causal with seq_q > seq_k, or seq_k = 0) gets O = 0 and
  log-sum-exp = −∞.
- **NaN and Inf.** A NaN in Q, or in K or V of a visible key, makes the row NaN. A NaN in K of a
  masked key does not reach the output. A NaN or Inf in V of a masked key that shares a key tile
  with visible keys does (0 · NaN inside the `mma`), as in other fused kernels that multiply P by
  whole V tiles; fully masked key tiles are never read.

## Validation before launch (`src/attention_api.cu`)

Nothing reaches a kernel until all of these pass; each failure returns a `Status`, with no CUDA
call made and no error left pending:

- `head_dim` 64 or 128; `scale` finite and positive; a known `algo`; `num_splits` ≥ 0;
  non-negative sizes; `heads_q` a multiple of `heads_kv`; `seq_q · group` and `seq_k` small
  enough for the int32 tile indices of the kernel. Empty problems (a size of 0) succeed at once.
- q, k, v and o 16-byte aligned, every stride a non-negative multiple of 8, the byte span of each
  operand computed without int64 overflow, and an output that does not overlap itself.
- Compute capability 7.5 or newer; every pointer device memory of the current device, the whole
  span inside its allocation.
- No overlap between an output (o, lse) and any other operand; inputs may overlap one another,
  and a stride may be 0 (K and V broadcast over the batch).
- The workspace, when used: 16-byte aligned, large enough, device memory, not overlapping any
  operand.

## How correctness is established (`tests/test_attention.cu`)

- **Exact tests.** In the *lookup* test, Q row i holds 1024 · code(target_i) and K row j holds
  code(j), with code(x) the 16 bits of x as ±1. The target key scores 16 · 1024 and every other
  key at most 14 · 1024, so the others get exp2(−300) = 0 and O must equal the target's V row bit
  for bit (or 0 when the row sees no key); LSE is checked too. This catches any row, key, head,
  batch or tile indexing error and any wrong rescale. In the *uniform* test K = 0, so every
  visible key gets the same weight, and V holds small integers: the sums are exact and O must
  equal fl16(fl32(sum) / n). A mask off by one key changes the mean.
- **Random inputs** (σ = 1 and σ = 2) against an FP64 reference, with a worst-case error bound
  per element (FP16 rounding of P and O, exp2 and FP32 accumulation, derived in the test) and RMS
  relative error below 2^-10; LSE within its own derived bound.
- **NaN placement.** A NaN in K at one key must reach exactly the rows that see that key.
- **Layouts:** `[b, h, s, d]`, `[b, s, h, d]` views, padded rows, and K and V broadcast over the
  batch (stride 0), rotated so that every shape meets every layout.
- **Shapes:** a single element, decode with groups, ragged sizes (37 queries, 200 keys), causal
  with more queries than keys, MQA with odd sizes, 300 and 1000 square, 64 × 4096 chunks, decode
  batches, speculative decoding (5 queries). Every algorithm with 1, automatic and 3 splits.
- **Out-of-bounds writes:** sentinels around O and LSE.
- **Argument validation:** 27 bad calls (sizes, scale, null, misaligned and host pointers, strides,
  a span past its allocation, outputs overlapping themselves or an input, workspace misuse); each
  must return its status and leave the output untouched.
- **compute-sanitizer** memcheck, racecheck, synccheck and initcheck over the quick suite.
- **Mutation check** (`scripts/mutation_check.sh`): eleven planted attention bugs (causal
  diagonal off by one, diagonal tile left unmasked, dropped rescale, wrong exponent base for a
  row with no key, wrong GQA head mapping, a missing barrier, a key-tail over-read, LSE in base 2,
  unnormalized split merge, a workspace 8 bytes per row short, a missing aliasing check). The
  suite must fail on each one.
- **PyTorch tests** (`python/tests/test_attention_torch.py`): against an FP32 reference for every
  algorithm, head size, mask and seven shapes; never less accurate than PyTorch's own SDPA on the
  same inputs; views, packed QKV, broadcast K and V, unaligned inputs, streams, determinism.

## Optimization log

Nsight Compute at the fixed 585 MHz base clock, one call, caches flushed. Prefill shapes: batch
2, 16 heads, 4096 × 4096, `m128n64`. Every variant passed the full test suite before it was
timed.

The dropped variants are no longer in the code. All their measurements, each against a
reference timed in the same session, are in
[`results/2026-12-21_t4_attention/tuning.md`](../results/2026-12-21_t4_attention/tuning.md).

| Change | Effect | Kept |
|---|---|---|
| `mma` of Q Kᵀ regrouped so that consecutive ones write different accumulators | d128 causal 9.405 → 9.407 ms (64.2% → 64.4%) | no |
| S of tile t + 1 computed in the same loop body as the softmax of tile t: two K and two V buffers, one barrier per tile, 32 keys per tile at d128 to stay under 255 registers | d128 causal 9.48 → 10.11 ms, d128 17.79 → 20.88 ms | no |
| 32 keys per tile at d128 | d128 causal 9.48 → 10.12 ms, d128 17.79 → 19.49 ms | no |
| Lazy rescale: skip O *= exp2(m_old − m_new) when no row of the warp found a new maximum (one vote per tile) | d128 causal 9.49 → 9.98 ms, d64 causal 5.27 → 5.97 ms | no |
| d64: 128 registers, so two blocks share an SM | d64 causal 5.36 → 4.71 ms, d64 9.64 → 8.53 ms (same code at one and two blocks per SM) | yes |
| d64, two blocks: Q kept in shared memory, or 32 keys per tile, to remove the small spill | 4.94 → 5.05 or 5.03 ms (d64 causal) | no |
| `ldmatrix` addresses as one register XOR a constant: 2 address registers per lane instead of 8 | d64 causal (two blocks) 4.94 → 4.71 ms; d128 causal 9.49 → 9.53 ms (different sessions) | yes |
| Next K tile loaded after the softmax instead of before it | d128 causal 9.53 → 9.81 ms, d64 causal (two blocks) 4.71 → 4.78 ms | no |

For scale, in the final run at d128 causal: PyTorch's memory-efficient kernel takes 20.12 ms,
FlashAttention 1.0.9 22.63 ms, and tck 9.54 ms.

Where the time goes. Nsight Compute's source counters at d128 without the mask, on the reference
kernel of table 1 in `tuning.md`:
- **Instruction mix.** 35% of the executed instructions are HMMA. Per HMMA the kernel also
  executes:

  | Instruction | Per HMMA | What it does |
  |---|---:|---|
  | FMUL | 0.258 | rescaling O |
  | `ldmatrix` | 0.250 | |
  | FFMA | 0.160 | |
  | FMNMX | 0.141 | |
  | MUFU.EX2 | 0.133 | |
  | F2F | 0.129 | FP32 to FP16 |
  | FADD | 0.125 | |
  | IMAD, IADD3, LEA, ISETP, LOP3 | 0.29 | addresses and loop control |

- **Issue rate.** At d128 causal each warp issues one instruction every 8.68 cycles
  (`results/2026-12-21_t4_attention/attn-stalls-d128-s4k-causal-tck.csv`).
  - With 212 registers per thread one block of 8 warps fits on an SM, two warps per scheduler,
    so a scheduler issues in 23% of its cycles.
  - About a third of the instructions are HMMA, and one m16n8k8 HMMA occupies its partition's
    tensor pipe for 8 cycles (65 TFLOPS at 1590 MHz is 256 FLOP per cycle per partition). That
    is how 23% issue becomes 63% tensor-pipe time.
  - The 8.68 cycles split as: 2.50 waiting on a fixed-latency dependency, 1.70 on the busy
    tensor pipe, 1.00 issuing, 0.94 on shared-memory results, 0.73 at barriers, 0.70 on a full
    shared-memory queue, 0.61 on global loads.
  - More warps per scheduler would hide the waits, but each warp's 16 rows of S and O need the
    registers.
  - The baselines: PyTorch's kernel also runs two warps per scheduler; FlashAttention 1 runs one
    (255 registers). Both wait longer on global memory (1.42 and 0.94 cycles per instruction)
    and keep the tensor pipe busy 30% and 26% of the time.
- **Why the two attempts to raise the issue rate lost.** The lazy rescale adds a vote and a
  branch inside the softmax. The overlapped loop needs the registers of a second score tile.

## Reproduce

```bash
scripts/colab.sh up && scripts/colab.sh push
scripts/colab.sh run results/t4 build attn-test attn-sanitize python fa1 attn-bench attn-fixedclock attn-profile mutation
scripts/colab.sh pull results/t4
python3 scripts/summarize_attention.py results/t4
```

The `fa1` phase builds FlashAttention 1.0.9 for sm_75 when `import flash_attn` fails; on a Colab
T4 that takes about 12 minutes.
