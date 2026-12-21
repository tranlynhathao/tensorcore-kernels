#!/usr/bin/env bash
# Builds FlashAttention 1.0.9, the last release that runs on Turing (sm_75), as a benchmark
# baseline for bench/bench_attention.py. FlashAttention 2 and PyTorch's flash backend need sm_80.
#
#   scripts/build_flash_attn1.sh WORK_DIR LOG
#
# Two changes to its setup.py, nothing else: only sm_75 code (the release also builds sm_80 and
# sm_90), and -std=c++20 in place of c++17, because the PyTorch 2.14 headers it compiles against
# refuse older standards. 12 minutes on a 2-core Colab runtime.
set -euo pipefail
work=${1:?usage: build_flash_attn1.sh WORK_DIR LOG}
log=${2:?usage: build_flash_attn1.sh WORK_DIR LOG}
commit=6d48e14a6c2f551db96f0badc658a6279a929df3 # tag v1.0.9

rm -rf "$work"
git clone -q https://github.com/Dao-AILab/flash-attention "$work"
cd "$work"
git -c advice.detachedHead=false checkout -q "$commit"
git submodule update --init --depth 1 csrc/flash_attn/cutlass
python3 - <<'PY'
import re

path = "setup.py"
text = open(path).read()
before = text
text = text.replace('cc_flag.append("-gencode")\ncc_flag.append("arch=compute_80,code=sm_80")', "")
text = re.sub(r'\n(\s*)cc_flag.append\("-gencode"\)\n\s*cc_flag.append\("arch=compute_90,code=sm_90"\)',
              r"\n\1pass", text)
text = text.replace("-std=c++17", "-std=c++20")
if text == before or "compute_80" in text or "c++17" in text:
    raise SystemExit("setup.py of flash-attention 1.0.9 is not as expected")
open(path, "w").write(text)
PY
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="$(nproc)" pip install --no-build-isolation -v . >"$log" 2>&1
python3 -c "import flash_attn; print('flash-attn', flash_attn.__version__)"
