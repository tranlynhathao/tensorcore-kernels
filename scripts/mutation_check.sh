#!/usr/bin/env bash
# Mutation check: each mutant plants one typical kernel bug in a copy of the sources. The test
# suite (or the sanitizer named for it) must fail on every mutant; a mutant that passes means the
# tests have a blind spot.
#
#   scripts/mutation_check.sh OUT_DIR
set -uo pipefail
cd "$(dirname "$0")/.."
out=${1:?usage: mutation_check.sh OUT_DIR}
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
san="compute-sanitizer --error-exitcode 1"
survived=0

# mutant NAME FILE FROM TO CHECK [TARGET]: replace the single occurrence of FROM with TO, build
# TARGET (default tck_test), run CHECK.
mutant() {
  local name=$1 file=$2 from=$3 to=$4 check=$5 target=${6:-tck_test} dir="$work/$1"
  mkdir -p "$dir"
  cp -r CMakeLists.txt include src tests bench "$dir/"
  if ! python3 - "$dir/$file" "$from" "$to" <<'PY'
import sys
path, old, new = sys.argv[1:]
text = open(path).read()
if text.count(old) != 1:
    sys.exit(f"pattern occurs {text.count(old)} times in {path}")
open(path, "w").write(text.replace(old, new))
PY
  then
    echo "SETUP-FAILED  $name"
    survived=$((survived + 1))
    return
  fi
  if ! { cmake -S "$dir" -B "$dir/build" -DTCK_BUILD_BENCH=OFF &&
    cmake --build "$dir/build" -j"$(nproc)" --target "$target"; } >"$out/mutant-$name.build.log" 2>&1; then
    echo "BUILD-FAILED  $name"
    survived=$((survived + 1))
    return
  fi
  if (cd "$dir" && eval "$check") >"$out/mutant-$name.log" 2>&1; then
    echo "SURVIVED      $name   ($check)"
    survived=$((survived + 1))
  else
    echo "KILLED        $name   ($(grep -m1 -E 'FAIL|ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9]|failed' "$out/mutant-$name.log" | cut -c1-110))"
  fi
}

mutant b-fragment-order src/hgemm_mma.cu \
  'bf[2 * j][1] = r[1];' 'bf[2 * j][1] = r[2];' './build/tck_test --filter "square 256"'
mutant a-fragment-k-half src/hgemm_mma.cu \
  'ks * 2 + (mat >> 1)' 'ks * 2 + (mat & 1)' './build/tck_test --filter "square 256"'
mutant missing-pipeline-barrier src/hgemm_mma.cu \
  '      __syncthreads();
    }
  } else {' '    }
  } else {' "$san --tool racecheck ./build/tck_test --quick --filter 'square 256'"
mutant raster-mapping src/common.cuh \
  'tile_m = first + local % size;' 'tile_m = first + local / size % size;' './build/tck_test --filter "square 1024"'
mutant row-predicate-dropped src/common.cuh \
  'if (r < rows_left && c < cols_left) {' 'if (c < cols_left) {' \
  "$san --tool memcheck ./build/tck_test --quick --filter ragged"
mutant scalar-column-overread src/common.cuh \
  'c0 + 1 < cols_left' 'c0 + 1 <= cols_left' './build/tck_test --filter poisoned'
mutant epilogue-row-bound src/common.cuh \
  'if (row >= p.m || col >= p.n) return;' 'if (row > p.m || col >= p.n) return;' \
  './build/tck_test --filter ragged'
mutant reads-c-when-beta-zero src/common.cuh \
  '    if (p.beta != 0.f) {
      const __half2 old' '    if (true) {
      const __half2 old' './build/tck_test --filter "square 256"'
mutant int32-row-offset src/hgemm_mma.cu \
  'const __half *const gA = p.A + block_m * p.lda;' \
  'const __half *const gA = p.A + int(block_m * p.lda);' './build/tck_test --filter __none__ --big'
mutant vector-path-misaligned src/api.cu \
  'return a % 16 == 0 && b % 16 == 0 &&' 'return a % 2 == 0 && b % 2 == 0 &&' \
  './build/tck_test --filter misaligned'

# Attention.
at=./build/tck_test_attention
mutant causal-diagonal-off-by-one src/attention.cu \
  'int64_t(r / p.group) + p.causal_offset;' 'int64_t(r / p.group) + p.causal_offset + 1;' \
  "$at --filter square-128" tck_test_attention
mutant diagonal-tile-unmasked src/attention.cu \
  'if (n0 + BN - 1 > block_min_limit) {' 'if (n0 > block_min_limit) {' "$at --filter square-128" tck_test_attention
mutant rescale-dropped src/attention.cu \
  '          acc[i][j][2 * h] *= scale_by[i][h];' '          acc[i][j][2 * h] *= 1.f;' \
  "$at --filter prefill-300" tck_test_attention
mutant no-key-row-base src/attention.cu \
  'const float base = mx == -INFINITY ? 0.f : mx * sl2;
        const float rescale' 'const float base = mx * sl2;
        const float rescale' "$at --filter q-gt-k" tck_test_attention
mutant gqa-head-mapping src/attention.cu \
  'const int hq = hk * p.group + r % p.group;
      const __half *src' 'const int hq = hk * p.group + (r + 1) % p.group;
      const __half *src' "$at --filter decode-gqa" tck_test_attention
mutant missing-v-barrier src/attention.cu \
  '    // V(tile) is visible, and every warp finished reading K(tile).
    __syncthreads();' '    // V(tile) is visible, and every warp finished reading K(tile).' \
  "$san --tool racecheck $at --quick --filter square-128" tck_test_attention
mutant key-tail-overread src/attention.cu \
  'if (n0 + cp_row + i * kRowsPerPass < p.seq_k)' 'if (n0 + cp_row + i * kRowsPerPass <= p.seq_k)' \
  "$san --tool memcheck $at --quick --filter q-gt-k" tck_test_attention
mutant lse-base-2 src/attention.cu \
  '(m_run[i][h] * sl2 + __log2f(l)) * kLn2;' '(m_run[i][h] * sl2 + __log2f(l));' \
  "$at --filter square-128" tck_test_attention
mutant combine-unnormalized src/attention.cu \
  'const float o0 = l == 0.f ? 0.f : __fdiv_rn(o[2 * e], l);' 'const float o0 = l == 0.f ? 0.f : o[2 * e];' \
  "$at --filter decode-gqa" tck_test_attention
mutant workspace-too-small src/attention_api.cu \
  'return rows * size_t(a.head_dim) * sizeof(float) + rows * sizeof(float2);' \
  'return rows * size_t(a.head_dim) * sizeof(float);' \
  "$san --tool memcheck $at --quick --filter decode-gqa" tck_test_attention
mutant output-aliasing-q src/attention_api.cu \
  'if (overlaps(a.o, o_bytes, a.q, q_bytes) || overlaps(a.o, o_bytes, kp, k_bytes) ||' \
  'if (overlaps(a.o, o_bytes, kp, k_bytes) ||' "$at --filter validation" tck_test_attention

echo "mutants survived: $survived"
[ "$survived" -eq 0 ]
