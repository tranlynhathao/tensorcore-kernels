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

# mutant NAME FILE FROM TO CHECK: replace the single occurrence of FROM with TO, build, run CHECK.
mutant() {
  local name=$1 file=$2 from=$3 to=$4 check=$5 dir="$work/$1"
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
    cmake --build "$dir/build" -j"$(nproc)" --target tck_test; } >"$out/mutant-$name.build.log" 2>&1; then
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

echo "mutants survived: $survived"
[ "$survived" -eq 0 ]
