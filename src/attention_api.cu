// Attention: argument validation, kernel and split choice, dispatch. Nothing reaches a kernel
// until every check below has passed.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "params.h"
#include "tck/tck.h"

namespace tck {
namespace {

using detail::AttnKernelInfo;
using detail::AttnParams;

// Rows and keys index tiles in int on the device, with room for one tile past the end.
constexpr int64_t kMaxSeq = INT32_MAX - 256;
constexpr int kMaxSplits = 256;

bool is_valid_algo(AttnAlgo algo) {
  const int v = static_cast<int>(algo);
  return v >= static_cast<int>(AttnAlgo::kAuto) && v <= static_cast<int>(AttnAlgo::kM16N64);
}

// One operand of shape [n0, n1, n2, head_dim] with strides s[0..2] (head_dim contiguous).
struct Operand {
  int64_t n[3];
  const int64_t *s;
  int64_t head_dim;
};

// Bytes from the first element to one past the last. False on a negative stride or overflow.
bool span_bytes(const Operand &t, int64_t *bytes) {
  int64_t last = t.head_dim - 1;
  for (int i = 0; i < 3; ++i) {
    if (t.s[i] < 0) return false;
    int64_t term = 0;
    if (__builtin_mul_overflow(t.n[i] - 1, t.s[i], &term) || __builtin_add_overflow(last, term, &last)) return false;
  }
  return !__builtin_mul_overflow(last + 1, int64_t(2), bytes);
}

// No two elements of an output share an address: walking the dimensions of size > 1 from the
// smallest stride up, each stride must step over everything the smaller ones cover.
bool non_overlapping(const Operand &t) {
  int64_t dims[3][2];
  int count = 0;
  for (int i = 0; i < 3; ++i)
    if (t.n[i] > 1) {
      dims[count][0] = t.s[i];
      dims[count][1] = t.n[i];
      ++count;
    }
  // Insertion sort by stride (three entries at most).
  for (int i = 1; i < count; ++i)
    for (int j = i; j > 0 && dims[j][0] < dims[j - 1][0]; --j) {
      std::swap(dims[j][0], dims[j - 1][0]);
      std::swap(dims[j][1], dims[j - 1][1]);
    }
  int64_t extent = t.head_dim;
  for (int i = 0; i < count; ++i) {
    if (dims[i][0] < extent) return false;
    extent = dims[i][0] * (dims[i][1] - 1) + extent; // bounded by span_bytes, which passed first
  }
  return true;
}

bool overlaps(const void *a, int64_t a_bytes, const void *b, int64_t b_bytes) {
  if (a == nullptr || b == nullptr || a_bytes <= 0 || b_bytes <= 0) return false;
  const auto a0 = reinterpret_cast<uintptr_t>(a);
  const auto b0 = reinterpret_cast<uintptr_t>(b);
  return a0 < b0 + uintptr_t(b_bytes) && b0 < a0 + uintptr_t(a_bytes);
}

bool aligned(const void *p, uintptr_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; }

bool strides_ok(const int64_t *s) { return s[0] % 8 == 0 && s[1] % 8 == 0 && s[2] % 8 == 0; }

// Everything about a call that does not depend on pointers.
struct Shape {
  bool empty;    // nothing to compute
  int group;     // heads_q / heads_kv
  int64_t rows;  // seq_q * group
  AttnAlgo algo; // resolved
  AttnKernelInfo info;
  int m_blocks;
  int n_tiles;   // key tiles of the whole sequence
};

Status check_shape(const AttentionArgs &a, const AttentionOptions &opt, Shape *out) {
  if (a.batch < 0 || a.heads_q < 0 || a.heads_kv < 0 || a.seq_q < 0 || a.seq_k < 0) return Status::kInvalidValue;
  if (a.head_dim != 64 && a.head_dim != 128) return Status::kInvalidValue;
  if (!(std::isfinite(a.scale) && a.scale > 0.f)) return Status::kInvalidValue;
  if (!is_valid_algo(opt.algo) || opt.num_splits < 0) return Status::kInvalidValue;
  if (a.batch > INT32_MAX || a.heads_q > INT32_MAX || a.seq_q > kMaxSeq || a.seq_k > kMaxSeq)
    return Status::kInvalidValue;
  Shape sh{};
  sh.empty = a.batch == 0 || a.heads_q == 0 || a.seq_q == 0;
  if (sh.empty) {
    *out = sh;
    return Status::kSuccess;
  }
  if (a.heads_kv < 1 || a.heads_q % a.heads_kv != 0) return Status::kInvalidValue;
  sh.group = static_cast<int>(a.heads_q / a.heads_kv);
  if (__builtin_mul_overflow(a.seq_q, int64_t(sh.group), &sh.rows) || sh.rows > kMaxSeq) return Status::kInvalidValue;

  if (opt.algo != AttnAlgo::kAuto) {
    sh.algo = opt.algo;
  } else if (sh.rows <= 16) {
    sh.algo = AttnAlgo::kM16N64;
  } else if (sh.rows <= 64) {
    sh.algo = AttnAlgo::kM64N64;
  } else {
    sh.algo = AttnAlgo::kM128N64;
  }
  if (!detail::attn_kernel_info(sh.algo, static_cast<int>(a.head_dim), &sh.info)) return Status::kInvalidValue;
  sh.m_blocks = static_cast<int>((sh.rows + sh.info.bm - 1) / sh.info.bm);
  sh.n_tiles = static_cast<int>((a.seq_k + sh.info.bn - 1) / sh.info.bn);
  *out = sh;
  return Status::kSuccess;
}

// Removes splits that would get no key tile.
void normalize_splits(int n_tiles, int *splits, int *tiles_per_split) {
  const int tiles = std::max(n_tiles, 1);
  *splits = std::min(std::max(*splits, 1), tiles);
  *tiles_per_split = (tiles + *splits - 1) / *splits;
  *splits = (tiles + *tiles_per_split - 1) / *tiles_per_split;
}

// Splits for num_splits == 0. A call with few row blocks reads K and V once and is bound by memory
// bandwidth, which one block per SM already draws on the T4 (docs/attention.md): the keys are
// split only when the row blocks occupy less than 80% of the SMs, each split keeping at least 2
// key tiles. Among the split counts, the wave efficiency is the share of SMs busy over the waves
// the grid needs; the fewest splits within 85% of the best efficiency win (the rule of
// FlashAttention 2's split heuristic).
int auto_splits(const AttentionArgs &a, const Shape &sh, int sms) {
  const int64_t blocks = int64_t(sh.m_blocks) * a.batch * a.heads_kv;
  if (blocks * 5 >= int64_t(sms) * 4 || sh.n_tiles < 4) return 1;
  const int max_splits = static_cast<int>(std::min<int64_t>({ sh.n_tiles / 2, kMaxSplits, sms }));
  auto efficiency = [&](int s) {
    const int64_t grid = blocks * s;
    const int64_t waves = (grid + sms - 1) / sms;
    return double(grid) / double(waves * sms);
  };
  double best = 0.0;
  for (int s = 1; s <= max_splits; ++s) {
    int splits = s, tiles_per_split = 0;
    normalize_splits(sh.n_tiles, &splits, &tiles_per_split);
    best = std::max(best, efficiency(splits));
  }
  for (int s = 1; s <= max_splits; ++s) {
    int splits = s, tiles_per_split = 0;
    normalize_splits(sh.n_tiles, &splits, &tiles_per_split);
    if (efficiency(splits) >= 0.85 * best) return splits;
  }
  return 1;
}

size_t workspace_for(const AttentionArgs &a, int splits) {
  if (splits <= 1) return 0;
  const size_t rows = size_t(a.batch) * size_t(a.heads_q) * size_t(a.seq_q) * size_t(splits);
  return rows * size_t(a.head_dim) * sizeof(float) + rows * sizeof(float2);
}

struct DeviceInfo {
  int device;
  int cc;
  int sms;
};

Status device_info(DeviceInfo *d) {
  int major = 0, minor = 0;
  if (cudaGetDevice(&d->device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d->device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d->device) != cudaSuccess ||
      cudaDeviceGetAttribute(&d->sms, cudaDevAttrMultiProcessorCount, d->device) != cudaSuccess) {
    (void)cudaGetLastError();
    return Status::kCudaError;
  }
  d->cc = major * 10 + minor;
  return Status::kSuccess;
}

// Splits for the call; plan->workspace_bytes is what that split needs.
Status make_plan(const AttentionArgs &a, const AttentionOptions &opt, const Shape &sh, const DeviceInfo &dev,
                 AttentionPlan *plan, int *tiles_per_split) {
  int splits = opt.num_splits;
  if (splits == 0) {
    splits = auto_splits(a, sh, dev.sms);
  }
  splits = std::min(splits, kMaxSplits);
  normalize_splits(sh.n_tiles, &splits, tiles_per_split);
  plan->algo = sh.algo;
  plan->num_splits = splits;
  plan->workspace_bytes = workspace_for(a, splits);
  return Status::kSuccess;
}

} // namespace

const char *attn_algo_name(AttnAlgo algo) noexcept {
  switch (algo) {
  case AttnAlgo::kAuto: return "auto";
  case AttnAlgo::kM64N64: return "m64n64";
  case AttnAlgo::kM128N64: return "m128n64";
  case AttnAlgo::kM16N64: return "m16n64";
  }
  return "unknown";
}

Status attention_plan(const AttentionArgs &args, const AttentionOptions &options, AttentionPlan *plan) noexcept {
  if (plan == nullptr) return Status::kInvalidValue;
  Shape sh{};
  if (Status s = check_shape(args, options, &sh); s != Status::kSuccess) return s;
  *plan = AttentionPlan{};
  if (sh.empty) return Status::kSuccess;
  DeviceInfo dev{};
  if (Status s = device_info(&dev); s != Status::kSuccess) return s;
  int tiles_per_split = 0;
  return make_plan(args, options, sh, dev, plan, &tiles_per_split);
}

Status attention(const AttentionArgs &a, cudaStream_t stream, const AttentionOptions &opt) noexcept {
  Shape sh{};
  if (Status s = check_shape(a, opt, &sh); s != Status::kSuccess) return s;
  if (sh.empty) return Status::kSuccess;

  // Pointers, strides and extents.
  const bool reads_kv = a.seq_k > 0;
  const Operand q{ { a.batch, a.heads_q, a.seq_q }, a.q_strides, a.head_dim };
  const Operand o{ { a.batch, a.heads_q, a.seq_q }, a.o_strides, a.head_dim };
  const Operand k{ { a.batch, a.heads_kv, a.seq_k }, a.k_strides, a.head_dim };
  const Operand v{ { a.batch, a.heads_kv, a.seq_k }, a.v_strides, a.head_dim };
  int64_t q_bytes = 0, o_bytes = 0, k_bytes = 0, v_bytes = 0, lse_bytes = 0;
  if (a.q == nullptr || a.o == nullptr || !aligned(a.q, 16) || !aligned(a.o, 16)) return Status::kInvalidValue;
  if (!strides_ok(a.q_strides) || !strides_ok(a.o_strides)) return Status::kInvalidValue;
  if (!span_bytes(q, &q_bytes) || !span_bytes(o, &o_bytes) || !non_overlapping(o)) return Status::kInvalidValue;
  if (reads_kv) {
    if (a.k == nullptr || a.v == nullptr || !aligned(a.k, 16) || !aligned(a.v, 16)) return Status::kInvalidValue;
    if (!strides_ok(a.k_strides) || !strides_ok(a.v_strides)) return Status::kInvalidValue;
    if (!span_bytes(k, &k_bytes) || !span_bytes(v, &v_bytes)) return Status::kInvalidValue;
  }
  if (a.lse != nullptr) {
    if (!aligned(a.lse, 4)) return Status::kInvalidValue;
    int64_t elems = 0;
    if (__builtin_mul_overflow(a.batch, a.heads_q, &elems) || __builtin_mul_overflow(elems, a.seq_q, &elems) ||
        __builtin_mul_overflow(elems, int64_t(4), &lse_bytes))
      return Status::kInvalidValue;
  }
  const void *kp = reads_kv ? a.k : nullptr;
  const void *vp = reads_kv ? a.v : nullptr;

  // Device, memory and capability.
  DeviceInfo dev{};
  if (Status s = device_info(&dev); s != Status::kSuccess) return s;
  if (dev.cc < 75) return Status::kUnsupportedDevice;
  if (Status s = detail::check_device_memory(a.q, q_bytes, dev.device); s != Status::kSuccess) return s;
  if (Status s = detail::check_device_memory(a.o, o_bytes, dev.device); s != Status::kSuccess) return s;
  if (reads_kv) {
    if (Status s = detail::check_device_memory(a.k, k_bytes, dev.device); s != Status::kSuccess) return s;
    if (Status s = detail::check_device_memory(a.v, v_bytes, dev.device); s != Status::kSuccess) return s;
  }
  if (a.lse != nullptr) {
    if (Status s = detail::check_device_memory(a.lse, lse_bytes, dev.device); s != Status::kSuccess) return s;
  }

  // Outputs overlapping an operand. Checked after the memory checks, so that a span running past
  // its allocation is reported as such rather than as an overlap with a neighbouring buffer.
  if (overlaps(a.o, o_bytes, a.q, q_bytes) || overlaps(a.o, o_bytes, kp, k_bytes) ||
      overlaps(a.o, o_bytes, vp, v_bytes) || overlaps(a.o, o_bytes, a.lse, lse_bytes) ||
      overlaps(a.lse, lse_bytes, a.q, q_bytes) || overlaps(a.lse, lse_bytes, kp, k_bytes) ||
      overlaps(a.lse, lse_bytes, vp, v_bytes))
    return Status::kAliasing;

  // Split and workspace.
  AttentionPlan plan{};
  int tiles_per_split = 0;
  if (Status s = make_plan(a, opt, sh, dev, &plan, &tiles_per_split); s != Status::kSuccess) return s;
  if (plan.num_splits > 1) {
    const bool enough = opt.workspace != nullptr && opt.workspace_bytes >= plan.workspace_bytes;
    if (!enough) {
      if (opt.num_splits > 1) return Status::kInvalidValue; // asked for a split without room for it
      plan.num_splits = 1;
      normalize_splits(sh.n_tiles, &plan.num_splits, &tiles_per_split);
    } else {
      const auto ws_bytes = static_cast<int64_t>(plan.workspace_bytes);
      if (!aligned(opt.workspace, 16)) return Status::kInvalidValue;
      if (overlaps(opt.workspace, ws_bytes, a.q, q_bytes) || overlaps(opt.workspace, ws_bytes, kp, k_bytes) ||
          overlaps(opt.workspace, ws_bytes, vp, v_bytes) || overlaps(opt.workspace, ws_bytes, a.o, o_bytes) ||
          overlaps(opt.workspace, ws_bytes, a.lse, lse_bytes))
        return Status::kAliasing;
      if (Status s = detail::check_device_memory(opt.workspace, ws_bytes, dev.device); s != Status::kSuccess)
        return s;
    }
  }

  const int64_t blocks = int64_t(sh.m_blocks) * plan.num_splits * a.batch * a.heads_kv;
  if (blocks > INT32_MAX) return Status::kInvalidValue;

  AttnParams p{};
  p.q = a.q;
  p.k = a.k;
  p.v = a.v;
  p.o = a.o;
  p.lse = a.lse;
  for (int i = 0; i < 3; ++i) {
    p.q_stride[i] = a.q_strides[i];
    p.k_stride[i] = a.k_strides[i];
    p.v_stride[i] = a.v_strides[i];
    p.o_stride[i] = a.o_strides[i];
  }
  p.batch = static_cast<int>(a.batch);
  p.heads_q = static_cast<int>(a.heads_q);
  p.heads_kv = static_cast<int>(a.heads_kv);
  p.group = sh.group;
  p.seq_q = static_cast<int>(a.seq_q);
  p.seq_k = static_cast<int>(a.seq_k);
  p.rows = static_cast<int>(sh.rows);
  p.causal_offset = a.seq_k - a.seq_q;
  p.scale_log2 = static_cast<float>(double(a.scale) * 1.4426950408889634);
  p.m_blocks = sh.m_blocks;
  p.num_splits = plan.num_splits;
  p.tiles_per_split = tiles_per_split;
  if (plan.num_splits > 1) {
    const size_t part_rows = size_t(a.batch) * size_t(a.heads_q) * size_t(a.seq_q) * size_t(plan.num_splits);
    p.o_part = static_cast<float *>(opt.workspace);
    p.ml_part = reinterpret_cast<float2 *>(p.o_part + part_rows * size_t(a.head_dim));
  }

  const cudaError_t err = detail::launch_attention(p, sh.algo, static_cast<int>(a.head_dim), a.causal, stream);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return Status::kCudaError;
  }
  return Status::kSuccess;
}

} // namespace tck
