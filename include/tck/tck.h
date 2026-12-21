// tck: hand-written tensor-core kernels.
//
// First target: NVIDIA Tesla T4 (Turing, sm_75). All matrices are row-major FP16 in device memory;
// products are accumulated in FP32 and rounded to FP16 once, on store.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace tck {

enum class Status : int {
  kSuccess = 0,
  kInvalidValue = 1,       // bad dimension, leading dimension, option, or a null or misaligned pointer
  kAliasing = 2,           // the output overlaps an input
  kNotDeviceMemory = 3,    // a pointer is not device or managed memory of the current device
  kUnsupportedDevice = 4,  // the algorithm needs a newer GPU
  kCudaError = 5,          // the CUDA runtime reported an error
};

// Kernel implementations. kAuto picks one from the problem shape.
enum class Algo : int {
  kAuto = 0,
  kNaive = 1,                   // one thread per output element, CUDA cores
  kWmma = 2,                    // WMMA API, 128x128x32 tile, padded shared memory, no pipelining
  kMma128x128 = 3,              // mma.sync + ldmatrix + XOR-swizzled shared memory + 2-stage pipeline
  kMma128x256 = 4,
  kMma256x128 = 5,
  kMma64x64 = 6,
  kMma128x128W8 = 7,            // 128x128 tile with 8 warps of 64x32
  // Ablations of kMma128x128, kept so that docs/optimization-log.md can be reproduced.
  kMma128x128NoSwizzle = 8,     // plain row-major shared memory (ldmatrix bank conflicts)
  kMma128x128SingleStage = 9,   // load, wait, compute: no overlap of global loads with math
};

struct HgemmOptions {
  Algo algo = Algo::kAuto;
  // Output tile rows launched next to each other, so that consecutive blocks reuse the same
  // columns of B from L2. 1 launches tiles in plain row order.
  int raster_group = 8;
};

const char* status_string(Status status) noexcept;
const char* algo_name(Algo algo) noexcept;

// The algorithm kAuto selects for an m x n x k problem on the current device.
Algo auto_algo(int64_t m, int64_t n, int64_t k) noexcept;

// C = alpha * A * B + beta * C
//
//   A: m x k, leading dimension lda >= max(1, k)
//   B: k x n, leading dimension ldb >= max(1, n)
//   C: m x n, leading dimension ldc >= max(1, n)
//
// Dimensions must fit in int32; offsets are computed in 64 bits. When beta == 0, C is only
// written, so it may hold anything (NaN included). When k == 0 or alpha == 0, A and B are not
// read and C = beta * C. When m == 0 or n == 0 the call does nothing and returns kSuccess.
//
// Every argument is checked before any work is queued: pointers must be 2-byte aligned device
// (or managed) memory of the current device, and C must not overlap A or B. A rejected call
// returns a status and leaves the CUDA context and C untouched. The call is asynchronous with
// respect to the host, ordered on `stream`.
Status hgemm(int64_t m, int64_t n, int64_t k, float alpha, const __half* A, int64_t lda,
             const __half* B, int64_t ldb, float beta, __half* C, int64_t ldc,
             cudaStream_t stream = nullptr, const HgemmOptions& options = {}) noexcept;

// ---------------------------------------------------------------------------------------------
// Attention: O = softmax(scale * Q K^T + mask) V, FlashAttention-style (one pass over the keys,
// online softmax, no seq_q x seq_k matrix in memory). FP16 inputs and output, FP32 accumulation.

// Kernel configurations: rows of Q per block x keys per step, and how the warps share the work.
enum class AttnAlgo : int {
  kAuto = 0,
  kM64N64 = 1,   // 4 warps, 16 rows each
  kM128N64 = 2,  // 8 warps, 16 rows each
  kM16N64 = 3,   // 4 warps on the same 16 rows, each on a quarter of every key block (decoding)
};

// Tensors are [batch, heads, seq, head_dim] in device memory. Strides are in elements, for the
// batch, head and sequence dimensions; head_dim is contiguous. So both the [b, h, s, d] layout of
// torch's scaled_dot_product_attention and the [b, s, h, d] layout of FlashAttention work
// without a copy.
struct AttentionArgs {
  int64_t batch = 0;
  int64_t heads_q = 0;
  int64_t heads_kv = 0;  // heads_q must be a multiple: query head h uses key/value head h / (heads_q / heads_kv)
  int64_t seq_q = 0;
  int64_t seq_k = 0;
  int64_t head_dim = 0;  // 64 or 128
  const __half* q = nullptr;
  int64_t q_strides[3] = {};
  const __half* k = nullptr;
  int64_t k_strides[3] = {};
  const __half* v = nullptr;
  int64_t v_strides[3] = {};
  __half* o = nullptr;  // [batch, heads_q, seq_q, head_dim]
  int64_t o_strides[3] = {};
  float* lse = nullptr;  // optional, [batch, heads_q, seq_q] contiguous: log(sum(exp(scale * s)))
  float scale = 0.f;     // softmax scale, finite and > 0; usually 1 / sqrt(head_dim)
  // Query i sees key j when j <= i + seq_k - seq_q (aligned to the bottom-right corner, as in
  // decoding with a KV cache; equal to the usual lower triangle when seq_q == seq_k). A query that
  // sees no key gets O = 0 and lse = -inf.
  bool causal = false;
};

struct AttentionOptions {
  AttnAlgo algo = AttnAlgo::kAuto;
  // Blocks that share the keys of one row block. 0 picks a count when the batch and heads alone
  // would leave SMs idle (decoding, long contexts); 1 is a single pass. Above 1, each block writes
  // a partial result to `workspace` and a second kernel combines them.
  int num_splits = 0;
  void* workspace = nullptr;  // 16-byte aligned device memory, see attention_plan
  size_t workspace_bytes = 0;
};

// What attention() would run: the kernel, the split count and the workspace that split needs.
// With num_splits == 0 the split is chosen as if the workspace were unlimited; when attention()
// then gets less workspace than that, it runs a single pass instead.
struct AttentionPlan {
  AttnAlgo algo = AttnAlgo::kAuto;
  int num_splits = 1;
  size_t workspace_bytes = 0;
};

const char* attn_algo_name(AttnAlgo algo) noexcept;

Status attention_plan(const AttentionArgs& args, const AttentionOptions& options, AttentionPlan* plan) noexcept;

// Every argument is checked before any work is queued, as for hgemm: shapes and strides (no
// int64 overflow; the output may not overlap itself), 16-byte aligned q, k, v, o with strides that
// are multiples of 8, device memory of the current device, and no overlap between an output
// (o, lse) and any other operand. Inputs may overlap each other, and a stride may be 0 (for
// example K and V broadcast over the batch). Asynchronous, ordered on `stream`.
Status attention(const AttentionArgs& args, cudaStream_t stream = nullptr,
                 const AttentionOptions& options = {}) noexcept;

}  // namespace tck
