# Full suite on a Colab Tesla T4, 2026-12-20

- **GPU:** Tesla T4 (sm_75, 40 SMs, 4 MiB L2) on Google Colab, driver 580.82.07.
- **Software:** CUDA 13.0, cuBLAS 13.1.1 (`env.json`, `system.txt`).
- **Sources:** commit `d9cff87`. All 21 tracked files under `include/`, `src/`, `tests/`,
  `bench/`, `python/`, `scripts/` and `demo/`, plus `CMakeLists.txt`, were checked byte for byte
  against that commit on the runtime.
- **Command:** `scripts/colab.sh run results/2026-12-20_t4_colab all`, which runs every phase of
  `scripts/t4_suite.sh`.

| Phase | Outcome | Files |
|---|---|---|
| build | warnings as errors, 0 bytes of register spills in every kernel | `configure.log`, `build.log`, `ptxas.txt` |
| test | 411 checks, 0 failed | `test.log` |
| sanitize | memcheck, racecheck, synccheck, initcheck: 0 errors, 0 hazards | `sanitizer-*.log` |
| big | operand of 2^31 + 262144 elements: 6 checks, 0 failed | `test-big.log` |
| mutation | 10 planted bugs, all 10 caught | `mutation.log`, `mutant-*.log` |
| bench | wall clock against cuBLAS: square sizes, decoder layers, ablation | `bench-*.csv`, `bench-*.log`, `clocks.csv` |
| accuracy | error against an FP64 reference | `accuracy.csv`, `accuracy.log` |
| profile | Nsight Compute at 4096³, base clock, every implementation | `ncu-profile-4096.csv` |
| fixedclock | Nsight Compute time of every implementation at every benchmark shape | `fixedclock/` |
| clocks | SM clock and power under sustained load, by requested clock lock | `clock-probe.txt` |
| python | PyTorch extension: 76 tests passed | `python-build.log`, `python-test.log` |

`summary.md` holds the tables that `python3 scripts/summarize.py results/2026-12-20_t4_colab`
prints from these files. The slowdown at 8192³ is analysed in
[`../2026-12-20_t4_8192_diagnosis/`](../2026-12-20_t4_8192_diagnosis/).
