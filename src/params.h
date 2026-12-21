// Internal interface between the validated API and the kernels.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "tck/tck.h"

namespace tck::detail {

// A problem that already passed validation in api.cu: m, n, k > 0 and fit in int32, the operand
// extents do not overflow int64, and the tile grid fits in a 1-D launch.
struct GemmParams {
  const __half *A;
  const __half *B;
  __half *C;
  int64_t lda;
  int64_t ldb;
  int64_t ldc;
  int m;
  int n;
  int k;
  float alpha;
  float beta;
  int raster_group;
  bool c_pair_stores; // C rows are 4-byte aligned, so two adjacent columns can be stored as half2
};

// True when every 8-element chunk of A and B that a tile loads is either fully inside the matrix
// or fully outside it, and 16-byte aligned: the vector (128-bit) load path is then legal.
bool vector_loads_ok(const GemmParams &p) noexcept;

// Tiles of the given algorithm, for grid-size checks.
void tile_shape(Algo algo, int *bm, int *bn) noexcept;

cudaError_t launch_scale(const GemmParams &p, cudaStream_t stream) noexcept;
cudaError_t launch_naive(const GemmParams &p, cudaStream_t stream) noexcept;
cudaError_t launch_wmma(const GemmParams &p, cudaStream_t stream) noexcept;
cudaError_t launch_mma(const GemmParams &p, Algo algo, cudaStream_t stream) noexcept;

// Device memory of `device` at ptr and at ptr + bytes - 1 (or managed memory).
Status check_device_memory(const void *ptr, int64_t bytes, int device) noexcept;

// ---------------------------------------------------------------------------------------------
// Attention. Validated in attention_api.cu: every extent fits in int64, q/k/v/o are 16-byte
// aligned with strides that are multiples of 8 elements, and the sizes below fit in int.
//
// Rows of a block are "virtual rows" r in [0, rows): the `group` query heads that share one
// key/value head are packed together, r -> (query row r / group, query head hk * group + r % group).
// One block reads each key/value tile once for the whole group.
struct AttnParams {
  const __half *q;
  const __half *k;
  const __half *v;
  __half *o;
  float *lse;                          // may be null
  int64_t q_stride[3], k_stride[3], v_stride[3], o_stride[3]; // batch, head, row
  int batch;
  int heads_q;
  int heads_kv;
  int group;                           // heads_q / heads_kv
  int seq_q;
  int seq_k;
  int rows;                            // seq_q * group
  int64_t causal_offset;               // seq_k - seq_q
  float scale_log2;                    // scale * log2(e)
  int m_blocks;                        // ceil(rows / BM)
  // Split over the keys: split s covers key tiles [s * tiles_per_split, (s + 1) * tiles_per_split).
  int num_splits;
  int tiles_per_split;
  float *o_part;                       // [num_splits][batch][heads_q][seq_q][head_dim], unnormalized
  float2 *ml_part;                     // same rows: (running max * scale * log2(e), sum of exp2)
};

// Shared memory, threads and rows of Q per block of one configuration and head dimension.
struct AttnKernelInfo {
  int bm;
  int bn;
  int threads;
  int smem_bytes;
};
bool attn_kernel_info(AttnAlgo algo, int head_dim, AttnKernelInfo *info) noexcept;

// Launches the attention kernel (and, when p.num_splits > 1, the combine kernel).
cudaError_t launch_attention(const AttnParams &p, AttnAlgo algo, int head_dim, bool causal, cudaStream_t stream) noexcept;

} // namespace tck::detail
