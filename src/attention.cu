// Attention forward on Turing tensor cores, in the manner of FlashAttention-2.
//
// A block owns BM rows of Q and walks the keys in tiles of BN. Per tile, every warp computes
// S = Q K^T for its rows with mma.m16n8k8, updates a running row maximum m and row sum l (online
// softmax), and adds P V into FP32 accumulators that stay in registers. The FP32 S fragment has
// the layout of the FP16 A fragment of the next mma (see ptx.cuh), so P goes from S to P V
// without touching shared memory. Neither S nor P is ever written to memory.
//
// Q is loaded once into registers. sm_75 has no cp.async, so K and V tiles travel through
// registers like in the GEMM: the V tile is loaded during Q K^T, the next K tile during softmax,
// and each is written to shared memory after the math that hides its latency. Two barriers per
// tile order the single K buffer and the single V buffer (see the main loop).
//
// With kWarpsN > 1 the warps of a block share their rows and split every key tile instead; each
// keeps its own (m, l, O) and the block merges them at the end. That keeps 4 warps busy on 16
// rows, which is what decoding has (one query row per head, or a few with grouped-query heads).
//
// With a split over the keys (kSplit), each block covers a range of key tiles and writes an
// unnormalized partial O with its (m, l); attn_combine_kernel merges the partials.

#include <algorithm>
#include <cstdint>

#include <cuda_fp16.h>

#include "common.cuh"
#include "params.h"
#include "ptx.cuh"

namespace tck::detail {
namespace {

constexpr float kLn2 = 0.693147180559945309f;

__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); // ex2(-inf) = +0
  return y;
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&h);
}

template <class T> __host__ __device__ constexpr T cmax(T a, T b) { return a > b ? a : b; }

// MIN_BLOCKS: blocks per SM the register allocation must allow (__launch_bounds__).
template <int D_, int BM_, int BN_, int WARPS_M_, int WARPS_N_, int MIN_BLOCKS_> struct AttnConfig {
  static constexpr int D = D_, BM = BM_, BN = BN_;
  static constexpr int kWarpsM = WARPS_M_, kWarpsN = WARPS_N_;
  static constexpr int kMinBlocks = MIN_BLOCKS_;
  static constexpr int kThreads = kWarpsM * kWarpsN * 32;
  static constexpr int WM = BM / kWarpsM; // rows per warp
  static constexpr int WN = BN / kWarpsN; // keys per warp in each tile
  static constexpr int kMTiles = WM / 16;
  static constexpr int kNTiles = WN / 8; // n8 tiles of S per warp
  static constexpr int kDTiles = D / 8;  // n8 tiles of O per warp
  static constexpr int kTileKV = BN * D; // halves
  static constexpr int kSmemQ = BM * D * 2;
  static constexpr int kSmemKV = 2 * kTileKV * 2;
  static constexpr int kSmemMerge = kWarpsN > 1 ? (kWarpsN - 1) * BM * (D + 2) * 4 : 0;
  static constexpr int kSmemBytes = cmax(cmax(kSmemQ, kSmemKV), kSmemMerge);

  static_assert(D == 64 || D == 128, "head_dim 64 or 128");
  static_assert(BM % kWarpsM == 0 && WM % 16 == 0, "rows per warp must be a multiple of 16");
  static_assert(BN % kWarpsN == 0 && WN % 16 == 0, "keys per warp must be a multiple of 16");
  static_assert((BM * D / 8) % kThreads == 0 && (BN * D / 8) % kThreads == 0, "tiles must split evenly");
  static_assert(kSmemBytes <= 48 * 1024, "more than 48 KiB needs an opt-in attribute");
};

template <class Cfg, bool kCausal, bool kSplit>
__global__ void __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocks) attn_fwd_kernel(const AttnParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  __trap(); // the host never launches this below sm_75
#else
  constexpr int D = Cfg::D, BM = Cfg::BM, BN = Cfg::BN, NT = Cfg::kThreads;
  constexpr int WM = Cfg::WM, WN = Cfg::WN;
  constexpr int MT = Cfg::kMTiles, NN = Cfg::kNTiles, ND = Cfg::kDTiles;
  constexpr int kChunksPerRow = D / 8;
  using Layout = SmemLayout<D, true>;

  extern __shared__ __align__(128) unsigned char smem_raw[];
  __half *const smem = reinterpret_cast<__half *>(smem_raw);
  __half *const sQ = smem; // Q is moved to registers before the first K tile is stored here
  __half *const sK = smem;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp % Cfg::kWarpsM;
  const int warp_n = warp / Cfg::kWarpsM;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int mat = lane >> 3;
  const int mat_row = lane & 7;

  // Block -> (row block, split, batch, key/value head). Row blocks of one head are adjacent, so
  // blocks running together share key/value tiles in L2. Causal: the longest row blocks first.
  int idx = blockIdx.x;
  const int m_raw = idx % p.m_blocks;
  idx /= p.m_blocks;
  const int split = idx % p.num_splits;
  idx /= p.num_splits;
  const int hk = idx % p.heads_kv;
  const int b = idx / p.heads_kv;
  const int m_block = kCausal ? p.m_blocks - 1 - m_raw : m_raw;
  const int m0 = m_block * BM;
  const int last_row = min(m0 + BM, p.rows) - 1;

  // Keys [0, n_visible) are visible to some row of this block; row r sees keys <= limit(r).
  auto row_limit = [&](int r) -> int {
    int64_t lim = int64_t(p.seq_k) - 1;
    if (kCausal) {
      const int64_t diag = int64_t(r / p.group) + p.causal_offset;
      lim = diag < lim ? diag : lim;
    }
    return lim < 0 ? -1 : int(lim);
  };
  const int n_visible = row_limit(last_row) + 1;
  const int block_min_limit = row_limit(m0);
  const int n_tiles = ceil_div(n_visible, BN);
  int tile_begin = 0, tile_end = n_tiles;
  if constexpr (kSplit) {
    tile_begin = split * p.tiles_per_split;
    tile_end = min(n_tiles, tile_begin + p.tiles_per_split);
  }

  const __half *const gK = p.k + int64_t(b) * p.k_stride[0] + int64_t(hk) * p.k_stride[1];
  const __half *const gV = p.v + int64_t(b) * p.v_stride[0] + int64_t(hk) * p.v_stride[1];

  // ---- Q: global -> registers -> shared -> fragments. Out-of-range rows are zero.
  constexpr int kQPerThread = BM * kChunksPerRow / NT;
  uint4 qreg[kQPerThread];
#pragma unroll
  for (int i = 0; i < kQPerThread; ++i) {
    const int id = tid + i * NT;
    const int r = m0 + id / kChunksPerRow;
    const int c = (id % kChunksPerRow) * 8;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < p.rows) {
      const int hq = hk * p.group + r % p.group;
      const __half *src =
          p.q + int64_t(b) * p.q_stride[0] + int64_t(hq) * p.q_stride[1] + int64_t(r / p.group) * p.q_stride[2] + c;
      val = __ldg(reinterpret_cast<const uint4 *>(src));
    }
    qreg[i] = val;
  }

  // ---- K and V tiles: thread tid copies the 16-byte chunk (tid % kChunksPerRow) of rows
  // tid / kChunksPerRow + i * kRowsPerPass. kRowsPerPass is a multiple of 8, so a thread keeps
  // the same swizzle slot in every pass and its shared addresses differ by constants.
  constexpr int kRowsPerPass = NT / kChunksPerRow;
  constexpr int kKVPerThread = BN / kRowsPerPass;
  static_assert(NT % kChunksPerRow == 0 && kRowsPerPass % 8 == 0 && BN % kRowsPerPass == 0, "K/V copy layout");
  const int cp_row = tid / kChunksPerRow;
  const int cp_chunk = tid % kChunksPerRow;
  const __half *const cpK = gK + int64_t(cp_row) * p.k_stride[2] + cp_chunk * 8;
  const __half *const cpV = gV + int64_t(cp_row) * p.v_stride[2] + cp_chunk * 8;
  const int cp_smem = Layout::offset(cp_row, cp_chunk);
  uint4 kv[kKVPerThread];
  auto load_kv = [&](const __half *src, int64_t ld, int tile) {
    const int n0 = tile * BN;
    const __half *ptr = src + int64_t(n0) * ld;
    const int64_t step = int64_t(kRowsPerPass) * ld;
#pragma unroll
    for (int i = 0; i < kKVPerThread; ++i) {
      kv[i] = make_uint4(0u, 0u, 0u, 0u);
      if (n0 + cp_row + i * kRowsPerPass < p.seq_k) kv[i] = __ldg(reinterpret_cast<const uint4 *>(ptr));
      ptr += step;
    }
  };
  auto load_k = [&](int tile) { load_kv(cpK, p.k_stride[2], tile); };
  auto load_v = [&](int tile) { load_kv(cpV, p.v_stride[2], tile); };
  auto store_kv = [&](__half *dst) {
#pragma unroll
    for (int i = 0; i < kKVPerThread; ++i)
      *reinterpret_cast<uint4 *>(dst + cp_smem + i * kRowsPerPass * D) = kv[i];
  };

  // ---- ldmatrix addresses (bytes). With the swizzle, the chunk a lane reads at k-step ks is
  // 8 * (ks / 4) + ((2 * (ks % 4) + c) ^ (row % 8)), with c its matrix's chunk bit and row % 8 the
  // lane's mat_row. As c is bit 0 and 2 * (ks % 4) has bit 0 clear, 16 bytes times the low part
  // is (16 * (c ^ mat_row)) ^ (32 * (ks % 4)), and a row starts at a multiple of 128 bytes, so the
  // offset is the lane's offset XOR 32 * (ks % 4), plus constants. One register per operand.
  const uint32_t sK_addr = smem_addr(sK);
  const uint32_t k_off = uint32_t((warp_n * WN + (mat >> 1) * 8 + mat_row) * D * 2 + (((mat & 1) ^ mat_row) * 16));
  const uint32_t v_off = uint32_t((warp_n * WN + (mat & 1) * 8 + mat_row) * D * 2 + (((mat >> 1) ^ mat_row) * 16));
  // Matrix chunk pair k (head-dim columns 16k .. 16k + 15) of this lane's row, in the K or V buffer.
  auto lane_addr = [&](uint32_t off, int k) {
    return sK_addr + (off ^ uint32_t(32 * (k % 4))) + uint32_t((k / 4) * 128);
  };

  const bool any_tile = tile_begin < tile_end; // uniform over the block
  if (any_tile) load_k(tile_begin);

#pragma unroll
  for (int i = 0; i < kQPerThread; ++i) {
    const int id = tid + i * NT;
    *reinterpret_cast<uint4 *>(sQ + Layout::offset(id / kChunksPerRow, id % kChunksPerRow)) = qreg[i];
  }
  __syncthreads();
  uint32_t qf[MT][D / 16][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      const int row = warp_m * WM + i * 16 + (mat & 1) * 8 + mat_row;
      ldmatrix_x4(qf[i][ks], sQ + Layout::offset(row, ks * 2 + (mat >> 1)));
    }
  __syncthreads(); // every warp holds its Q fragments: the buffer becomes K and V tiles

  // ---- Per-thread rows: i-th m16 tile, half h -> row warp_m * WM + i * 16 + g + 8h.
  float m_run[MT][2], l_run[MT][2];
  float acc[MT][ND][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      m_run[i][h] = -INFINITY;
      l_run[i][h] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < ND; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
  }
  const float sl2 = p.scale_log2;

  // ---- The four steps of one key tile. Buffers are byte offsets from the K/V region base.
  using STile = float[MT][NN][4];

  // S = Q K^T over this warp's WN keys.
  auto compute_s = [&](STile &sc, uint32_t kbuf) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NN; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[i][j][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
#pragma unroll
      for (int j2 = 0; j2 < NN / 2; ++j2) {
        // Matrices: keys of n8 tile 2*j2 (+1 for mat >= 2), head-dim chunks 2ks and 2ks + 1.
        uint32_t r[4];
        ldmatrix_x4(r, lane_addr(k_off, ks) + kbuf + uint32_t(j2 * 16 * D * 2));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_m16n8k8(sc[i][2 * j2], qf[i][ks][0], qf[i][ks][1], r[0]);
          mma_m16n8k8(sc[i][2 * j2], qf[i][ks][2], qf[i][ks][3], r[1]);
          mma_m16n8k8(sc[i][2 * j2 + 1], qf[i][ks][0], qf[i][ks][1], r[2]);
          mma_m16n8k8(sc[i][2 * j2 + 1], qf[i][ks][2], qf[i][ks][3], r[3]);
        }
      }
    }
  };

  // Masks: the key tail and the causal diagonal. Only tiles that reach past the most restrictive
  // row of the block need them.
  auto apply_mask = [&](STile &sc, int tile) {
    const int n0 = tile * BN;
    if (n0 + BN - 1 > block_min_limit) {
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // Recomputed here, on the few tiles that need it, to keep registers free in the loop.
          const int limit = row_limit(m0 + warp_m * WM + i * 16 + g + 8 * h);
#pragma unroll
          for (int j = 0; j < NN; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int col = n0 + warp_n * WN + j * 8 + 2 * t + e;
              if (col > limit) sc[i][j][2 * h + e] = -INFINITY;
            }
        }
    }
  };

  // Online softmax. A row's four threads (one quad) hold its columns; m stays equal across the
  // quad, l is reduced at the end. While a row has seen only masked keys, m = -inf and the
  // exponent base is 0, so every p and the rescale factor are exactly 0.
  auto softmax = [&](STile &sc) {
    float scale_by[MT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float m_old = m_run[i][h];
        float mx = m_old;
#pragma unroll
        for (int j = 0; j < NN; ++j) mx = fmaxf(mx, fmaxf(sc[i][j][2 * h], sc[i][j][2 * h + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float base = mx == -INFINITY ? 0.f : mx * sl2;
        const float rescale = fast_exp2(m_old * sl2 - base);
        m_run[i][h] = mx;
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < NN; ++j) {
          const float p0 = fast_exp2(fmaf(sc[i][j][2 * h], sl2, -base));
          const float p1 = fast_exp2(fmaf(sc[i][j][2 * h + 1], sl2, -base));
          sc[i][j][2 * h] = p0;
          sc[i][j][2 * h + 1] = p1;
          sum += p0 + p1;
        }
        l_run[i][h] = fmaf(l_run[i][h], rescale, sum);
        scale_by[i][h] = rescale;
      }
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < ND; ++j) {
          acc[i][j][2 * h] *= scale_by[i][h];
          acc[i][j][2 * h + 1] *= scale_by[i][h];
        }
  };

  // O += P V. P (FP16) for keys 16*k2 .. 16*k2 + 15 comes from S tiles 2*k2 and 2*k2 + 1.
  auto compute_pv = [&](STile &sc, uint32_t vbuf) {
#pragma unroll
    for (int k2 = 0; k2 < NN / 2; ++k2) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        pa[i][0] = pack_f16x2(sc[i][2 * k2][0], sc[i][2 * k2][1]);
        pa[i][1] = pack_f16x2(sc[i][2 * k2][2], sc[i][2 * k2][3]);
        pa[i][2] = pack_f16x2(sc[i][2 * k2 + 1][0], sc[i][2 * k2 + 1][1]);
        pa[i][3] = pack_f16x2(sc[i][2 * k2 + 1][2], sc[i][2 * k2 + 1][3]);
      }
#pragma unroll
      for (int d2 = 0; d2 < ND / 2; ++d2) {
        // Matrices: keys 16*k2 + 0..7 (and 8..15 for odd mat), head-dim chunks 2*d2 (+1 for mat >= 2).
        uint32_t r[4];
        ldmatrix_x4_trans(r, lane_addr(v_off, d2) + vbuf + uint32_t(k2 * 16 * D * 2));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_m16n8k8(acc[i][2 * d2], pa[i][0], pa[i][1], r[0]);
          mma_m16n8k8(acc[i][2 * d2], pa[i][2], pa[i][3], r[1]);
          mma_m16n8k8(acc[i][2 * d2 + 1], pa[i][0], pa[i][1], r[2]);
          mma_m16n8k8(acc[i][2 * d2 + 1], pa[i][2], pa[i][3], r[3]);
        }
      }
    }
  };

  // ---- Main loop. One K and one V buffer; per tile, V loads during Q K^T and the next K during the
  // softmax and P V, with two barriers.
  constexpr uint32_t kTileBytes = uint32_t(Cfg::kTileKV) * 2u;
  if (any_tile) store_kv(sK);
  for (int tile = tile_begin; tile < tile_end; ++tile) {
    load_v(tile);
    // K(tile) is visible, and every warp finished P V of the previous tile, so the V buffer is
    // free to be overwritten below.
    __syncthreads();
    float sc[MT][NN][4];
    compute_s(sc, 0u);
    store_kv(sK + Cfg::kTileKV); // V(tile) arrived during the math above
    const bool has_next = tile + 1 < tile_end;
    if (has_next) load_k(tile + 1);
    apply_mask(sc, tile);
    softmax(sc);
    // V(tile) is visible, and every warp finished reading K(tile).
    __syncthreads();
    if (has_next) store_kv(sK);
    compute_pv(sc, kTileBytes);
  }

  // ---- Row sums over the quad.
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float l = l_run[i][h];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      l_run[i][h] = l;
    }

  // ---- Warps that split the keys merge (m, l, O): warps 1 .. kWarpsN - 1 leave theirs in shared
  // memory, warp_n == 0 adds them to its own (in warp order) and the others are done.
  if constexpr (Cfg::kWarpsN > 1) {
    constexpr int kSlots = Cfg::kWarpsN - 1;
    float *const sAcc = reinterpret_cast<float *>(smem_raw);                // [kSlots][BM][D]
    float2 *const sML = reinterpret_cast<float2 *>(sAcc + kSlots * BM * D); // [kSlots][BM]
    __syncthreads(); // every warp is done with the K and V tiles
    if (warp_n != 0) {
      const int slot = warp_n - 1;
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = warp_m * WM + i * 16 + g + 8 * h;
          if (t == 0) sML[slot * BM + row] = make_float2(m_run[i][h], l_run[i][h]);
#pragma unroll
          for (int j = 0; j < ND; ++j)
            *reinterpret_cast<float2 *>(sAcc + (slot * BM + row) * D + j * 8 + 2 * t) =
                make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        }
    }
    __syncthreads();
    if (warp_n != 0) return; // no barrier follows
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = warp_m * WM + i * 16 + g + 8 * h;
        float mx = m_run[i][h];
#pragma unroll
        for (int w = 0; w < kSlots; ++w) mx = fmaxf(mx, sML[w * BM + row].x);
        const float base = mx == -INFINITY ? 0.f : mx * sl2;
        const float f0 = fast_exp2(m_run[i][h] * sl2 - base);
        float l = fmaf(l_run[i][h], f0, 0.f);
        float o[ND][2];
#pragma unroll
        for (int j = 0; j < ND; ++j) {
          o[j][0] = fmaf(acc[i][j][2 * h], f0, 0.f);
          o[j][1] = fmaf(acc[i][j][2 * h + 1], f0, 0.f);
        }
#pragma unroll
        for (int w = 0; w < kSlots; ++w) {
          const float2 ml = sML[w * BM + row];
          const float f = fast_exp2(ml.x * sl2 - base);
          l = fmaf(ml.y, f, l);
#pragma unroll
          for (int j = 0; j < ND; ++j) {
            const float2 a = *reinterpret_cast<const float2 *>(sAcc + (w * BM + row) * D + j * 8 + 2 * t);
            o[j][0] = fmaf(a.x, f, o[j][0]);
            o[j][1] = fmaf(a.y, f, o[j][1]);
          }
        }
        m_run[i][h] = mx;
        l_run[i][h] = l;
#pragma unroll
        for (int j = 0; j < ND; ++j) {
          acc[i][j][2 * h] = o[j][0];
          acc[i][j][2 * h + 1] = o[j][1];
        }
      }
  }

  // ---- Write O (or the partial result of this split) and the log-sum-exp.
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m0 + warp_m * WM + i * 16 + g + 8 * h;
      if (r >= p.rows) continue;
      const int qrow = r / p.group;
      const int hq = hk * p.group + r % p.group;
      const float l = l_run[i][h];
      if constexpr (kSplit) {
        const int64_t prow = ((int64_t(split) * p.batch + b) * p.heads_q + hq) * p.seq_q + qrow;
        float *const dst = p.o_part + prow * D;
#pragma unroll
        for (int j = 0; j < ND; ++j)
          *reinterpret_cast<float2 *>(dst + j * 8 + 2 * t) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        if (t == 0) p.ml_part[prow] = make_float2(l == 0.f ? -INFINITY : m_run[i][h] * sl2, l);
      } else {
        __half *const dst =
            p.o + int64_t(b) * p.o_stride[0] + int64_t(hq) * p.o_stride[1] + int64_t(qrow) * p.o_stride[2];
#pragma unroll
        for (int j = 0; j < ND; ++j) {
          const float o0 = l == 0.f ? 0.f : __fdiv_rn(acc[i][j][2 * h], l);
          const float o1 = l == 0.f ? 0.f : __fdiv_rn(acc[i][j][2 * h + 1], l);
          *reinterpret_cast<__half2 *>(dst + j * 8 + 2 * t) = __floats2half2_rn(o0, o1);
        }
        if (p.lse != nullptr && t == 0) {
          const int64_t lrow = (int64_t(b) * p.heads_q + hq) * p.seq_q + qrow;
          p.lse[lrow] = l == 0.f ? -INFINITY : (m_run[i][h] * sl2 + __log2f(l)) * kLn2;
        }
      }
    }
#endif
}

// Merges the partial results of the splits. One thread per (row, 8 columns of head_dim).
template <int D> __global__ void __launch_bounds__(256) attn_combine_kernel(const AttnParams p) {
  constexpr int kChunks = D / 8;
  const int64_t rows = int64_t(p.batch) * p.heads_q * p.seq_q;
  const int64_t split_stride = rows; // partial rows per split
  const int64_t total = rows * kChunks;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = idx / kChunks;
    const int c = int(idx % kChunks) * 8;
    float mx = -INFINITY;
    for (int s = 0; s < p.num_splits; ++s) mx = fmaxf(mx, p.ml_part[s * split_stride + row].x);
    // A NaN score leaves m at -inf and l at NaN; base 0 then still lets the NaN through.
    const float base = mx == -INFINITY ? 0.f : mx;
    float l = 0.f;
    float o[8] = {};
    {
      for (int s = 0; s < p.num_splits; ++s) {
        const float2 ml = p.ml_part[s * split_stride + row];
        if (ml.y == 0.f) continue; // a split that saw no key adds nothing
        const float f = exp2f(ml.x - base);
        l = fmaf(ml.y, f, l);
        const float4 *src = reinterpret_cast<const float4 *>(p.o_part + (s * split_stride + row) * D + c);
        const float4 a = src[0], b = src[1];
        o[0] = fmaf(a.x, f, o[0]);
        o[1] = fmaf(a.y, f, o[1]);
        o[2] = fmaf(a.z, f, o[2]);
        o[3] = fmaf(a.w, f, o[3]);
        o[4] = fmaf(b.x, f, o[4]);
        o[5] = fmaf(b.y, f, o[5]);
        o[6] = fmaf(b.z, f, o[6]);
        o[7] = fmaf(b.w, f, o[7]);
      }
    }
    const int qrow = int(row % p.seq_q);
    const int64_t bh = row / p.seq_q;
    const int hq = int(bh % p.heads_q);
    const int bb = int(bh / p.heads_q);
    __half *const dst =
        p.o + int64_t(bb) * p.o_stride[0] + int64_t(hq) * p.o_stride[1] + int64_t(qrow) * p.o_stride[2] + c;
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float o0 = l == 0.f ? 0.f : __fdiv_rn(o[2 * e], l);
      const float o1 = l == 0.f ? 0.f : __fdiv_rn(o[2 * e + 1], l);
      w[e] = pack_f16x2(o0, o1);
    }
    *reinterpret_cast<uint4 *>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
    if (c == 0 && p.lse != nullptr) p.lse[row] = l == 0.f ? -INFINITY : (base + log2f(l)) * kLn2;
  }
}

// ---------------------------------------------------------------------------------------------

// D = 64 with 128 rows: limiting registers to 128 lets two blocks share an SM, which pays for
// itself even though ptxas then keeps a few loop invariants in local memory (about three local
// loads per warp and key tile): 12% less time than one block per SM on the T4 at the fixed clock
// (docs/attention.md).
template <int D> using CfgM64N64 = AttnConfig<D, 64, 64, 4, 1, 1>;
template <int D> using CfgM128N64 = AttnConfig<D, 128, 64, 8, 1, D == 64 ? 2 : 1>;
template <int D> using CfgM16N64 = AttnConfig<D, 16, 64, 1, 4, 1>;

template <class Cfg> AttnKernelInfo info_of() { return { Cfg::BM, Cfg::BN, Cfg::kThreads, Cfg::kSmemBytes }; }

template <class Cfg> cudaError_t launch_cfg(const AttnParams &p, bool causal, cudaStream_t stream) {
  const bool split = p.num_splits > 1;
  const void *kernel = nullptr;
  if (causal)
    kernel = split ? reinterpret_cast<const void *>(attn_fwd_kernel<Cfg, true, true>)
                   : reinterpret_cast<const void *>(attn_fwd_kernel<Cfg, true, false>);
  else
    kernel = split ? reinterpret_cast<const void *>(attn_fwd_kernel<Cfg, false, true>)
                   : reinterpret_cast<const void *>(attn_fwd_kernel<Cfg, false, false>);
  const int64_t blocks = int64_t(p.m_blocks) * p.num_splits * p.batch * p.heads_kv;
  AttnParams args = p;
  void *kernel_args[] = { &args };
  cudaError_t err = cudaLaunchKernel(
      kernel, dim3(static_cast<unsigned>(blocks)), dim3(Cfg::kThreads), kernel_args, Cfg::kSmemBytes, stream
  );
  if (err != cudaSuccess || !split) return err;
  const int64_t threads = int64_t(p.batch) * p.heads_q * p.seq_q * (Cfg::D / 8);
  const int64_t grid = std::min<int64_t>((threads + 255) / 256, int64_t(1) << 20);
  attn_combine_kernel<Cfg::D><<<static_cast<unsigned>(grid), 256, 0, stream>>>(p);
  return cudaGetLastError();
}

template <int D> cudaError_t launch_d(const AttnParams &p, AttnAlgo algo, bool causal, cudaStream_t stream) {
  switch (algo) {
  case AttnAlgo::kM64N64: return launch_cfg<CfgM64N64<D>>(p, causal, stream);
  case AttnAlgo::kM128N64: return launch_cfg<CfgM128N64<D>>(p, causal, stream);
  case AttnAlgo::kM16N64: return launch_cfg<CfgM16N64<D>>(p, causal, stream);
  default: return cudaErrorInvalidValue;
  }
}

template <int D> bool info_d(AttnAlgo algo, AttnKernelInfo *info) {
  switch (algo) {
  case AttnAlgo::kM64N64: *info = info_of<CfgM64N64<D>>(); return true;
  case AttnAlgo::kM128N64: *info = info_of<CfgM128N64<D>>(); return true;
  case AttnAlgo::kM16N64: *info = info_of<CfgM16N64<D>>(); return true;
  default: return false;
  }
}

} // namespace

bool attn_kernel_info(AttnAlgo algo, int head_dim, AttnKernelInfo *info) noexcept {
  if (head_dim == 64) return info_d<64>(algo, info);
  if (head_dim == 128) return info_d<128>(algo, info);
  return false;
}

cudaError_t launch_attention(const AttnParams &p, AttnAlgo algo, int head_dim, bool causal, cudaStream_t stream) noexcept {
  if (head_dim == 64) return launch_d<64>(p, algo, causal, stream);
  if (head_dim == 128) return launch_d<128>(p, algo, causal, stream);
  return cudaErrorInvalidValue;
}

} // namespace tck::detail
