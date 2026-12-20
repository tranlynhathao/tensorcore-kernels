// FP16 GEMM with the WMMA API (16x16x16 fragments): the first tensor-core step of the
// optimization log. 128x128x32 block tile, 8 warps of 32x64, padded shared memory, one stage.

#include <mma.h>

#include <cuda_fp16.h>

#include "common.cuh"
#include "params.h"

namespace tck::detail {
namespace {

constexpr int kBM = 128, kBN = 128, kBK = 32;
constexpr int kWarpsM = 4, kWarpsN = 2;
constexpr int kWM = kBM / kWarpsM; // 32
constexpr int kWN = kBN / kWarpsN; // 64
constexpr int kThreads = kWarpsM * kWarpsN * 32;
constexpr int kPad = 8; // halves; keeps rows 16-byte aligned and staggers banks
constexpr int kLdA = kBK + kPad;
constexpr int kLdB = kBN + kPad;

template <bool kVec> __global__ void __launch_bounds__(kThreads) hgemm_wmma_kernel(const GemmParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  __trap(); // the host never launches this below sm_70
#else
  using namespace nvcuda;
  // wmma::load_matrix_sync needs 256-bit aligned pointers: every fragment origin below is a
  // multiple of 32 bytes from these bases.
  __shared__ __align__(128) __half sa[kBM * kLdA];
  __shared__ __align__(128) __half sb[kBK * kLdB];
  __shared__ __align__(128) float sc[kThreads / 32][16 * 16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp % kWarpsM;
  const int warp_n = warp / kWarpsM;

  int tile_m, tile_n;
  raster(blockIdx.x, ceil_div(p.m, kBM), ceil_div(p.n, kBN), p.raster_group, tile_m, tile_n);
  const int64_t block_m = int64_t(tile_m) * kBM;
  const int64_t block_n = int64_t(tile_n) * kBN;
  const int rows_a = int(p.m - block_m);
  const int cols_b = int(p.n - block_n);
  const __half *const gA = p.A + block_m * p.lda;
  const __half *const gB = p.B + block_n;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kWM / 16][kWN / 16];
#pragma unroll
  for (int i = 0; i < kWM / 16; ++i)
#pragma unroll
    for (int j = 0; j < kWN / 16; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  TileLoader<kBM, kBK, kThreads, kVec> load_a;
  TileLoader<kBK, kBN, kThreads, kVec> load_b;

  for (int k0 = 0; k0 < p.k; k0 += kBK) {
    load_a.load(gA + k0, p.lda, rows_a, p.k - k0, tid);
    load_b.load(gB + int64_t(k0) * p.ldb, p.ldb, p.k - k0, cols_b, tid);
    load_a.store(sa, [](int r, int c) { return r * kLdA + c * 8; }, tid);
    load_b.store(sb, [](int r, int c) { return r * kLdB + c * 8; }, tid);
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[kWM / 16];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[kWN / 16];
#pragma unroll
      for (int i = 0; i < kWM / 16; ++i) wmma::load_matrix_sync(fa[i], sa + (warp_m * kWM + i * 16) * kLdA + kk, kLdA);
#pragma unroll
      for (int j = 0; j < kWN / 16; ++j) wmma::load_matrix_sync(fb[j], sb + kk * kLdB + warp_n * kWN + j * 16, kLdB);
#pragma unroll
      for (int i = 0; i < kWM / 16; ++i)
#pragma unroll
        for (int j = 0; j < kWN / 16; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
    __syncthreads();
  }

  // The accumulator layout is opaque: stage each 16x16 fragment through shared memory, then each
  // lane writes 8 consecutive columns of one row.
  float *const stage = sc[warp];
#pragma unroll
  for (int i = 0; i < kWM / 16; ++i) {
#pragma unroll
    for (int j = 0; j < kWN / 16; ++j) {
      wmma::store_matrix_sync(stage, acc[i][j], 16, wmma::mem_row_major);
      __syncwarp();
      const int r = lane >> 1;
      const int c = (lane & 1) * 8;
      const int64_t row = block_m + warp_m * kWM + i * 16 + r;
      const int64_t col = block_n + warp_n * kWN + j * 16 + c;
#pragma unroll
      for (int e = 0; e < 8; e += 2) store_pair(p, row, col + e, stage[r * 16 + c + e], stage[r * 16 + c + e + 1]);
      __syncwarp();
    }
  }
#endif
}

} // namespace

cudaError_t launch_wmma(const GemmParams &p, cudaStream_t stream) noexcept {
  const void *kernel = vector_loads_ok(p) ? reinterpret_cast<const void *>(hgemm_wmma_kernel<true>)
                                          : reinterpret_cast<const void *>(hgemm_wmma_kernel<false>);
  const int64_t tiles = int64_t(ceil_div(p.m, kBM)) * ceil_div(p.n, kBN);
  GemmParams args = p;
  void *kernel_args[] = { &args };
  return cudaLaunchKernel(kernel, dim3(static_cast<unsigned>(tiles)), dim3(kThreads), kernel_args, 0, stream);
}

} // namespace tck::detail
