// The two kernels that do not use tensor cores:
//   - scale: C = beta * C, for k == 0 or alpha == 0 (A and B are not read);
//   - naive: one thread per output element, FP32 FMA over k. The baseline of the optimization log.

#include <algorithm>

#include <cuda_fp16.h>

#include "common.cuh"
#include "params.h"

namespace tck::detail {
namespace {

__global__ void scale_kernel(const GemmParams p) {
  const int64_t total = int64_t(p.m) * p.n;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    __half *const c = p.C + (i / p.n) * p.ldc + i % p.n;
    *c = p.beta == 0.f ? __ushort_as_half(0) : __float2half_rn(p.beta * __half2float(*c));
  }
}

constexpr int kNaiveX = 32;
constexpr int kNaiveY = 8;

__global__ void __launch_bounds__(kNaiveX *kNaiveY) naive_kernel(const GemmParams p) {
  const int64_t col = int64_t(blockIdx.x) * kNaiveX + threadIdx.x;
  if (col >= p.n) return;
  const int64_t row_stride = int64_t(gridDim.y) * kNaiveY;
  for (int64_t row = int64_t(blockIdx.y) * kNaiveY + threadIdx.y; row < p.m; row += row_stride) {
    const __half *const a = p.A + row * p.lda;
    const __half *b = p.B + col;
    float acc = 0.f;
    for (int kk = 0; kk < p.k; ++kk, b += p.ldb) acc = fmaf(__half2float(a[kk]), __half2float(*b), acc);
    store_one(p, p.C + row * p.ldc + col, acc);
  }
}

} // namespace

cudaError_t launch_scale(const GemmParams &p, cudaStream_t stream) noexcept {
  const int64_t total = int64_t(p.m) * p.n;
  const int64_t blocks = std::min<int64_t>(ceil_div<int64_t>(total, 256), int64_t(1) << 20);
  GemmParams args = p;
  void *kernel_args[] = { &args };
  return cudaLaunchKernel(
      reinterpret_cast<const void *>(scale_kernel), dim3(static_cast<unsigned>(blocks)), dim3(256), kernel_args, 0,
      stream
  );
}

cudaError_t launch_naive(const GemmParams &p, cudaStream_t stream) noexcept {
  const int64_t gx = ceil_div<int64_t>(p.n, kNaiveX);
  const int64_t gy = std::min<int64_t>(ceil_div<int64_t>(p.m, kNaiveY), 65535);
  GemmParams args = p;
  void *kernel_args[] = { &args };
  return cudaLaunchKernel(
      reinterpret_cast<const void *>(naive_kernel), dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)),
      dim3(kNaiveX, kNaiveY), kernel_args, 0, stream
  );
}

} // namespace tck::detail
