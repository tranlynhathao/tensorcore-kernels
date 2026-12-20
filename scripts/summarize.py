#!/usr/bin/env python3
"""Turns the CSV files of one benchmark run into Markdown tables.

    python3 scripts/summarize.py results/<run>

Standard library only. Reads bench-square.csv, bench-llm.csv, bench-ablation.csv and accuracy.csv
when present and prints one table per file. Speed against cuBLAS is the benchmark's paired ratio
(median over repetitions of t_cuBLAS / t_kernel), not a ratio of two medians.

Also reads the Nsight Compute CSVs (fixedclock/*.csv and ncu-profile-4096.csv). tck_bench --once
prints "impl NAME" and launches tck_bench_marker before each implementation, so the kernels
between two markers belong to the implementation named in that position.
"""

import csv
import io
import json
import statistics
import sys
from collections import OrderedDict
from pathlib import Path


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def by_shape(rows):
    shapes = OrderedDict()
    for r in rows:
        shapes.setdefault((r["tag"], int(r["m"]), int(r["n"]), int(r["k"])), {})[r["impl"]] = r
    return shapes


def tflops(r):
    return float(r["tflops"]) if r and r["status"] == "ok" else None


def fmt(x, spec=".1f"):
    return "—" if x is None else format(x, spec)


def vs(r):
    """Median over repetitions of t_cuBLAS / t_kernel, paired within each repetition, in percent."""
    return 100.0 * float(r["vs_cublas"]) if r and r["status"] == "ok" else None


def main_table(rows, label_shape):
    print("| Shape (m x n x k) | cuBLAS TFLOPS | tck auto TFLOPS | auto vs cuBLAS | best tck kernel | best vs cuBLAS |")
    print("|---|---:|---:|---:|---|---:|")
    for (tag, m, n, k), impls in by_shape(rows).items():
        best_name, best = None, None
        for name, r in impls.items():
            if name in ("cublas", "auto"):
                continue
            v = vs(r)
            if v is not None and (best is None or v > best):
                best_name, best = name, v
        print(
            f"| {label_shape(tag, m, n, k)} | {fmt(tflops(impls.get('cublas')))} | {fmt(tflops(impls.get('auto')))} "
            f"| {fmt(vs(impls.get('auto')), '.0f')}% | {best_name} | {fmt(best, '.0f')}% |"
        )


def ablation_table(rows):
    order = ["naive", "wmma", "mma128x128-noswizzle", "mma128x128-1stage", "mma128x128", "cublas"]
    shapes = by_shape(rows)
    head = " | ".join(f"{m}x{n}x{k} TFLOPS | vs cuBLAS" for (_, m, n, k) in shapes)
    print(f"| Kernel | {head} |")
    print("|---|" + "---:|---:|" * len(shapes))
    for name in order:
        cells = []
        for impls in shapes.values():
            r = impls.get(name)
            cells += [fmt(tflops(r)), fmt(vs(r), ".0f") + "%" if r and r["status"] == "ok" else "—"]
        print(f"| {name} | " + " | ".join(cells) + " |")


# Nsight Compute writes units either short ("ns", "hz") or long ("nsecond", "cycle/second"), by version.
UNIT = {
    "ns": 1e-6,
    "nsecond": 1e-6,
    "us": 1e-3,
    "usecond": 1e-3,
    "ms": 1.0,
    "msecond": 1.0,
    "s": 1e3,
    "second": 1e3,
}  # to ms
CLOCK_UNIT = {
    "hz": 1e-6,
    "khz": 1e-3,
    "mhz": 1.0,
    "ghz": 1e3,
    "cycle/second": 1e-6,
    "cycle/usecond": 1.0,
    "cycle/nsecond": 1e3,
}  # to MHz
BYTE_UNIT = {"byte": 1e-6, "kbyte": 1e-3, "mbyte": 1.0, "gbyte": 1e3}  # to MB


def ncu_number(text):
    return float(text.replace(",", "")) if text not in ("", "n/a") else None


def read_ncu(path):
    """Returns [(impl, [kernel rows as dicts])] from one Nsight Compute raw CSV of tck_bench --once."""
    text = Path(path).read_text(errors="replace").splitlines()
    names = [line[5:].strip() for line in text if line.startswith("impl ")]
    table = list(csv.reader(io.StringIO("\n".join(line for line in text if line.startswith('"')))))
    if len(table) < 3:
        return []
    header, units = table[0], table[1]
    rows = []
    for values in table[2:]:
        row = dict(zip(header, values))
        row["_units"] = dict(zip(header, units))
        rows.append(row)
    groups, current = [], None
    for row in rows:
        if "tck_bench_marker" in row["Kernel Name"]:
            current = []
            groups.append(current)
        elif current is not None:
            current.append(row)
    groups = groups[: len(names)]  # the last marker closes the last implementation
    return list(zip(names, groups))


def ms(row):
    return ncu_number(row["gpu__time_duration.sum"]) * UNIT[row["_units"]["gpu__time_duration.sum"].lower()]


def per_call_ms(kernels, reps):
    """Median over calls of the summed kernel time of one call (a call may launch several kernels)."""
    if not kernels or len(kernels) % reps:
        return None
    per = len(kernels) // reps
    return statistics.median(sum(ms(r) for r in kernels[i * per : (i + 1) * per]) for i in range(reps))


def clock_mhz(groups):
    clocks = [ncu_number(r["sm__cycles_elapsed.avg.per_second"]) for _, ks in groups for r in ks]
    clocks = [c for c in clocks if c]
    if not clocks:
        return None
    unit = groups[0][1][0]["_units"]["sm__cycles_elapsed.avg.per_second"]
    scale = CLOCK_UNIT.get(unit.lower())
    return statistics.median(clocks) * scale if scale else None


def fixed_clock_table(run, order):
    files = sorted((run / "fixedclock").glob("*.csv"))
    if not files:
        return

    def key(f):
        suite, rest = f.stem.split("-", 1)
        tag, dims = rest.rsplit("-", 1)
        m, n, k = (int(x) for x in dims.split("x"))
        return order.get((suite, tag, m, n, k), (9, m, n, k))

    clocks = []
    print(
        "| Shape (m x n x k) | cuBLAS ms | cuBLAS TFLOPS | auto vs cuBLAS | auto SM clock MHz | best tck kernel "
        "| best vs cuBLAS | cuBLAS kernels per call |"
    )
    print("|---|---:|---:|---:|---:|---|---:|---|")
    for f in sorted(files, key=key):
        suite, rest = f.stem.split("-", 1)
        tag, dims = rest.rsplit("-", 1)
        m, n, k = (int(x) for x in dims.split("x"))
        groups = read_ncu(f)
        if not groups:
            print(f"| {tag} {m} x {n} x {k} | no profiler data | | | | | | |")
            continue
        clocks.append(clock_mhz(groups))
        t = {name: per_call_ms(ks, 3) for name, ks in groups}
        cub = t.get("cublas")
        best_name, best = None, None
        for name, v in t.items():
            if name not in ("cublas", "auto") and v and (best is None or v < best):
                best_name, best = name, v
        pct = lambda v: "—" if not v or not cub else f"{100.0 * cub / v:.0f}%"
        tf = 2.0 * m * n * k / (cub * 1e-3) / 1e12 if cub else None
        cub_kernels = dict(groups).get("cublas", [])
        names = sorted({r["Kernel Name"].split("(")[0].replace("void ", "") for r in cub_kernels})
        label = f"{m} x {n} x {k}" if suite == "square" else f"{tag} {m} x {n} x {k}"
        auto_clock = clock_mhz([g for g in groups if g[0] == "auto"])
        print(
            f"| {label} | {fmt(cub, '.3f')} | {fmt(tf)} | {pct(t.get('auto'))} | {fmt(auto_clock, '.0f')} "
            f"| {best_name} | {pct(best)} "
            f"| {len(cub_kernels) // 3}: {', '.join(f'`{x}`' for x in names)} |"
        )
    clocks = [c for c in clocks if c]
    if clocks:
        print(
            f"\nSM clock during these kernels (median over all of them): {statistics.median(clocks):.0f} MHz. "
            "An auto clock below the locked base value means the 70 W power cap lowered it during that kernel."
        )


def profile_table(run):
    path = run / "ncu-profile-4096.csv"
    if not path.exists():
        return
    groups = read_ncu(path)

    def ratio(r, num, den):
        a, b = ncu_number(r.get(num, "")), ncu_number(r.get(den, ""))
        return f"{a / b:.2f}" if a is not None and b else "—"

    print(
        "| Implementation | ms | TFLOPS | tensor pipe busy | ldmatrix wavefronts / instr | shared store wavefronts / instr "
        "| shared load wavefronts / instr | registers / thread | blocks / SM (register limit) | warps active | DRAM read MB | L2 hit |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, kernels in groups:
        for r in kernels:
            t = ms(r)
            dram = ncu_number(r.get("dram__bytes_read.sum", ""))
            dram_unit = r["_units"].get("dram__bytes_read.sum", "byte")
            dram_mb = dram * BYTE_UNIT.get(dram_unit.lower(), float("nan")) if dram is not None else None
            label = name if len(kernels) == 1 else f"{name}: `{r['Kernel Name'].split('(')[0].replace('void ', '')}`"
            print(
                f"| {label} | {t:.3f} | {2 * 4096**3 / (t * 1e-3) / 1e12:.1f} "
                f"| {fmt(ncu_number(r.get('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed', '')), '.0f')}% "
                f"| {ratio(r, 'smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ldsm.sum', 'smsp__sass_inst_executed_op_ldsm.sum')} "
                f"| {ratio(r, 'smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_st.sum', 'smsp__sass_inst_executed_op_shared_st.sum')} "
                f"| {ratio(r, 'smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum', 'smsp__sass_inst_executed_op_shared_ld.sum')} "
                f"| {r.get('launch__registers_per_thread', '—')} | {r.get('launch__occupancy_limit_registers', '—')} "
                f"| {fmt(ncu_number(r.get('sm__warps_active.avg.pct_of_peak_sustained_active', '')), '.0f')}% "
                f"| {fmt(dram_mb, '.0f')} | {fmt(ncu_number(r.get('lts__t_sector_hit_rate.pct', '')), '.0f')}% |"
            )
    print(
        f"\nSM clock: {fmt(clock_mhz(groups), '.0f')} MHz (Nsight Compute's base-clock control). "
        "Wavefronts per instruction: 4 is conflict-free for ldmatrix.x4 and for a warp's 16-byte stores; "
        "8 or more means 2-way conflicts or worse."
    )


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/latest")
    env = run / "env.json"
    if env.exists():
        e = json.loads(env.read_text())
        print(
            f"{e['device']} (sm_{e['compute_capability'].replace('.', '')}, {e['sms']} SMs), "
            f"CUDA runtime {e['cuda_runtime']}, driver {e['cuda_driver']}, cuBLAS {e['cublas']}\n"
        )
    if (run / "bench-square.csv").exists():
        print("### Square\n")
        main_table(read(run / "bench-square.csv"), lambda t, m, n, k: f"{m} x {n} x {k}")
        print()
    if (run / "bench-llm.csv").exists():
        print("### Linear layers of an 8B decoder\n")
        main_table(read(run / "bench-llm.csv"), lambda t, m, n, k: f"{t} {m} x {n} x {k}")
        print()
    if (run / "bench-ablation.csv").exists():
        print("### Ablation\n")
        ablation_table(read(run / "bench-ablation.csv"))
        print()
    order = {}
    for suite in ("square", "llm"):
        f = run / f"bench-{suite}.csv"
        if f.exists():
            for i, key in enumerate(by_shape(read(f))):
                order[(suite,) + key] = (0 if suite == "square" else 1, i)
    if (run / "fixedclock").exists():
        print("### Fixed clock (Nsight Compute, 585 MHz base clock, caches flushed, median of 3 launches)\n")
        fixed_clock_table(run, order)
        print()
    if (run / "ncu-profile-4096.csv").exists():
        print("### Profile at 4096 x 4096 x 4096\n")
        profile_table(run)
        print()
    if (run / "accuracy.csv").exists():
        print("### Accuracy against an FP64 reference\n")
        print("| m x n x k | impl | RMS relative error | max abs error | max error / bound |")
        print("|---|---|---:|---:|---:|")
        for r in read(run / "accuracy.csv"):
            print(
                f"| {r['m']} x {r['n']} x {r['k']} | {r['impl']} | {float(r['rms_rel_err']):.3e} "
                f"| {float(r['max_abs_err']):.3e} | {float(r['max_err_over_bound']):.4f} |"
            )


if __name__ == "__main__":
    main()
