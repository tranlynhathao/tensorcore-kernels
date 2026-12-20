// FP16 GEMM on Turing tensor cores with mma.sync.m16n8k8, ldmatrix and swizzled shared memory.
//
// sm_75 has neither cp.async nor TMA, so global memory reaches shared memory through registers.
// With two stages, the global loads of tile k+1 are issued before the tensor-core math on tile k
// and stored to the other shared-memory buffer after it, so their latency hides behind the math.
// One __syncthreads per k-tile orders both buffers (see the comment in the main loop).

#include <cuda_fp16.h>

#include "common.cuh"
#include "params.h"

namespace tck::detail {
namespace {

// ---------------------------------------------------------------------------------------------
// PTX wrappers (sm_75+).

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Four 8x8 b16 matrices; lanes 8i..8i+7 give the row addresses of matrix i.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const __half *p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const __half *p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
#endif
}

// D = A(16x8, row) * B(8x8, col) + D, FP16 inputs, FP32 accumulators.
__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// ---------------------------------------------------------------------------------------------
// Shared-memory layouts, in units of 16-byte chunks (8 halves).
//
// ldmatrix reads 8 rows of one chunk column per 8x8 matrix; a 128-bit store from a warp writes
// 8 consecutive chunks per phase. Both are conflict-free when the 8 chunks land in 8 different
// 16-byte slots of a 128-byte line. The XOR swizzle permutes slots by the row so that this holds:
//   - 8 or more chunks per row: slot' = slot ^ (row % 8)
//   - 4 chunks per row (BK = 32): two rows share a 128-byte line, slot' = slot ^ (line % 8)
// Without the swizzle (the ablation), ldmatrix on a 64-byte-wide A tile is a 4-way bank
// conflict and on a 256-byte-wide B tile an 8-way one.

template <int COLS, bool kSwizzle> struct SmemLayout {
  static constexpr int kChunksPerRow = COLS / 8;
  static_assert(kChunksPerRow == 4 || kChunksPerRow % 8 == 0, "unsupported tile width");

  __device__ __forceinline__ static int offset(int row, int chunk) {
    if constexpr (!kSwizzle) {
      return row * COLS + chunk * 8;
    } else if constexpr (kChunksPerRow == 4) {
      const int line = row >> 1;
      const int slot = ((row & 1) << 2) | chunk;
      return (line * 8 + (slot ^ (line & 7))) * 8;
    } else {
      return (row * kChunksPerRow + ((chunk & ~7) | ((chunk & 7) ^ (row & 7)))) * 8;
    }
  }
};

// ---------------------------------------------------------------------------------------------

template <int BM_, int BN_, int BK_, int WM_, int WN_, int STAGES_, bool SWIZZLE_> struct MmaConfig {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_;
  static constexpr int kStages = STAGES_;
  static constexpr bool kSwizzle = SWIZZLE_;
  static constexpr int kWarpsM = BM / WM;
  static constexpr int kWarpsN = BN / WN;
  static constexpr int kThreads = kWarpsM * kWarpsN * 32;
  static constexpr int kMTiles = WM / 16; // m16 tiles per warp
  static constexpr int kNTiles = WN / 8;  // n8 tiles per warp
  static constexpr int kTileA = BM * BK;  // halves per stage
  static constexpr int kTileB = BK * BN;
  static constexpr int kSmemBytes = kStages * (kTileA + kTileB) * int(sizeof(__half));

  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  static_assert(WM % 16 == 0 && WN % 16 == 0, "warp tile must be a multiple of 16x16");
  static_assert(BM % WM == 0 && BN % WN == 0, "block tile must be a multiple of the warp tile");
  static_assert(kStages == 1 || kStages == 2, "1 or 2 stages");
  static_assert(kSmemBytes <= 48 * 1024, "more than 48 KiB needs an opt-in attribute");
};

template <class Cfg, bool kVec> __global__ void __launch_bounds__(Cfg::kThreads) hgemm_mma_kernel(const GemmParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  __trap(); // the host never launches this below sm_75
#else
  constexpr int BM = Cfg::BM, BN = Cfg::BN, BK = Cfg::BK, WM = Cfg::WM, WN = Cfg::WN;
  constexpr int kMTiles = Cfg::kMTiles, kNTiles = Cfg::kNTiles;
  using LayoutA = SmemLayout<BK, Cfg::kSwizzle>;
  using LayoutB = SmemLayout<BN, Cfg::kSwizzle>;
  using LoaderA = TileLoader<BM, BK, Cfg::kThreads, kVec>;
  using LoaderB = TileLoader<BK, BN, Cfg::kThreads, kVec>;

  extern __shared__ __align__(128) unsigned char smem_raw[];
  __half *const smem = reinterpret_cast<__half *>(smem_raw);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp % Cfg::kWarpsM;
  const int warp_n = warp / Cfg::kWarpsM;

  int tile_m, tile_n;
  raster(blockIdx.x, ceil_div(p.m, BM), ceil_div(p.n, BN), p.raster_group, tile_m, tile_n);
  const int64_t block_m = int64_t(tile_m) * BM;
  const int64_t block_n = int64_t(tile_n) * BN;
  const int rows_a = int(p.m - block_m);
  const int cols_b = int(p.n - block_n);
  const __half *const gA = p.A + block_m * p.lda;
  const __half *const gB = p.B + block_n;
  const int k_tiles = ceil_div(p.k, BK);

  float acc[kMTiles][kNTiles][4];
#pragma unroll
  for (int i = 0; i < kMTiles; ++i)
#pragma unroll
    for (int j = 0; j < kNTiles; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  LoaderA load_a;
  LoaderB load_b;

  auto stage_a = [&](int s) { return smem + s * (Cfg::kTileA + Cfg::kTileB); };
  auto stage_b = [&](int s) { return smem + s * (Cfg::kTileA + Cfg::kTileB) + Cfg::kTileA; };

  auto load_tile = [&](int kt) {
    const int k0 = kt * BK;
    load_a.load(gA + k0, p.lda, rows_a, p.k - k0, tid);
    load_b.load(gB + int64_t(k0) * p.ldb, p.ldb, p.k - k0, cols_b, tid);
  };
  auto store_tile = [&](int s) {
    load_a.store(stage_a(s), [](int r, int c) { return LayoutA::offset(r, c); }, tid);
    load_b.store(stage_b(s), [](int r, int c) { return LayoutB::offset(r, c); }, tid);
  };

  // Fragment maps (PTX ISA, mma.m16n8k8 .f16): with g = lane / 4 and t = lane % 4,
  //   A regs {a0a1, a2a3} hold rows g and g + 8, columns 2t, 2t + 1;
  //   B reg  {b0b1}       holds k rows 2t, 2t + 1 of column g;
  //   C      {c0c1, c2c3} rows g and g + 8, columns 2t, 2t + 1.
  // ldmatrix.x4 on a 16x16 A block (matrices: rows 0-7|8-15 x k 0-7|8-15) yields the A fragments
  // of two k8 steps. ldmatrix.x4.trans on the k-major B tile yields the B fragments of two n8
  // tiles for two k8 steps.
  auto compute = [&](int s) {
    const __half *const sa = stage_a(s);
    const __half *const sb = stage_b(s);
    const int mat = lane >> 3;
    const int mat_row = lane & 7;
#pragma unroll
    for (int ks = 0; ks < BK / 16; ++ks) {
      uint32_t af[kMTiles][4];
      uint32_t bf[kNTiles][2];
#pragma unroll
      for (int i = 0; i < kMTiles; ++i) {
        const int row = warp_m * WM + i * 16 + (mat & 1) * 8 + mat_row;
        ldmatrix_x4(af[i], sa + LayoutA::offset(row, ks * 2 + (mat >> 1)));
      }
#pragma unroll
      for (int j = 0; j < kNTiles / 2; ++j) {
        const int krow = ks * 16 + (mat & 1) * 8 + mat_row;
        const int chunk = (warp_n * WN) / 8 + 2 * j + (mat >> 1);
        uint32_t r[4];
        ldmatrix_x4_trans(r, sb + LayoutB::offset(krow, chunk));
        bf[2 * j][0] = r[0];
        bf[2 * j][1] = r[1];
        bf[2 * j + 1][0] = r[2];
        bf[2 * j + 1][1] = r[3];
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int i = 0; i < kMTiles; ++i)
#pragma unroll
          for (int j = 0; j < kNTiles; ++j) mma_m16n8k8(acc[i][j], af[i][2 * kk], af[i][2 * kk + 1], bf[j][kk]);
    }
  };

  if constexpr (Cfg::kStages == 2) {
    load_tile(0);
    store_tile(0);
    __syncthreads();
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = kt & 1;
      const bool has_next = kt + 1 < k_tiles;
      if (has_next) load_tile(kt + 1); // global loads in flight during the math below
      compute(cur);
      // Buffer cur ^ 1 was last read by compute() in iteration kt - 1, which every thread
      // finished before the barrier that ended that iteration, so it can be overwritten now.
      if (has_next) store_tile(cur ^ 1);
      // Makes the new tile visible, and keeps any thread from overwriting buffer cur in the
      // next iteration while others still read it.
      __syncthreads();
    }
  } else {
    for (int kt = 0; kt < k_tiles; ++kt) {
      load_tile(kt);
      store_tile(0);
      __syncthreads();
      compute(0);
      __syncthreads();
    }
  }

  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int i = 0; i < kMTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kNTiles; ++j) {
      const int64_t row = block_m + warp_m * WM + i * 16 + g;
      const int64_t col = block_n + warp_n * WN + j * 8 + 2 * t;
      store_pair(p, row, col, acc[i][j][0], acc[i][j][1]);
      store_pair(p, row + 8, col, acc[i][j][2], acc[i][j][3]);
    }
  }
#endif
}

template <class Cfg> cudaError_t launch_config(const GemmParams &p, cudaStream_t stream) {
  const bool vec = vector_loads_ok(p);
  const void *kernel = vec ? reinterpret_cast<const void *>(hgemm_mma_kernel<Cfg, true>)
                           : reinterpret_cast<const void *>(hgemm_mma_kernel<Cfg, false>);
  const int64_t tiles = int64_t(ceil_div(p.m, Cfg::BM)) * ceil_div(p.n, Cfg::BN);
  GemmParams args = p;
  void *kernel_args[] = { &args };
  return cudaLaunchKernel(
      kernel, dim3(static_cast<unsigned>(tiles)), dim3(Cfg::kThreads), kernel_args, Cfg::kSmemBytes, stream
  );
}

using Cfg128x128 = MmaConfig<128, 128, 32, 64, 64, 2, true>;
using Cfg128x256 = MmaConfig<128, 256, 32, 64, 64, 2, true>;
using Cfg256x128 = MmaConfig<256, 128, 32, 64, 64, 2, true>;
using Cfg64x64 = MmaConfig<64, 64, 32, 32, 32, 2, true>;
using Cfg128x128W8 = MmaConfig<128, 128, 32, 64, 32, 2, true>;
using Cfg128x128NoSwizzle = MmaConfig<128, 128, 32, 64, 64, 2, false>;
using Cfg128x128SingleStage = MmaConfig<128, 128, 32, 64, 64, 1, true>;

} // namespace

void tile_shape(Algo algo, int *bm, int *bn) noexcept {
  switch (algo) {
  case Algo::kMma128x256:
    *bm = 128;
    *bn = 256;
    return;
  case Algo::kMma256x128:
    *bm = 256;
    *bn = 128;
    return;
  case Algo::kMma64x64:
    *bm = 64;
    *bn = 64;
    return;
  case Algo::kNaive:
    *bm = 8;
    *bn = 32;
    return;
  default:
    *bm = 128;
    *bn = 128;
    return; // kWmma and the 128x128 variants
  }
}

cudaError_t launch_mma(const GemmParams &p, Algo algo, cudaStream_t stream) noexcept {
  switch (algo) {
  case Algo::kMma128x128: return launch_config<Cfg128x128>(p, stream);
  case Algo::kMma128x256: return launch_config<Cfg128x256>(p, stream);
  case Algo::kMma256x128: return launch_config<Cfg256x128>(p, stream);
  case Algo::kMma64x64: return launch_config<Cfg64x64>(p, stream);
  case Algo::kMma128x128W8: return launch_config<Cfg128x128W8>(p, stream);
  case Algo::kMma128x128NoSwizzle: return launch_config<Cfg128x128NoSwizzle>(p, stream);
  case Algo::kMma128x128SingleStage: return launch_config<Cfg128x128SingleStage>(p, stream);
  default: return cudaErrorInvalidValue;
  }
}

} // namespace tck::detail
