#!/usr/bin/env python3
"""Markdown tables from one attention run of scripts/t4_suite.sh (attn-bench, attn-fixedclock).

    python3 scripts/summarize_attention.py results/<run>

Standard library only.

- Wall clock, bench-attention.csv: "x tck" is the benchmark's paired ratio, the median over rounds
  of t_impl / t_tck measured in the same round, so above 1 means tck is faster.
- Fixed clock, attn-fixedclock/<shape>-<impl>.csv: one call per implementation profiled by
  Nsight Compute at the 585 MHz base clock with caches flushed; the time is the sum over the
  call's kernels (tck's split-KV calls launch two), the clock the lowest any of them ran at, the
  tensor-pipe share the time-weighted mean.
"""

import csv
import re
import sys
from collections import OrderedDict
from pathlib import Path

BASELINES = [("sdpa-efficient", "SDPA mem-efficient"), ("flash-attn-1", "FlashAttention 1.0.9"), ("sdpa-math", "SDPA math")]
FIXED = ["tck", "sdpa-efficient", "flash-attn-1"]


def is_decode(tag):
    return re.search(r"-b\d+-", tag) is not None


def num(text):
    return float(text.replace(",", ""))


def wall_clock(run):
    shapes = OrderedDict()
    with open(run / "bench-attention.csv", newline="") as f:
        for r in csv.DictReader(f):
            shapes.setdefault(r["shape"], {})[r["impl"]] = r
    for decode in (False, True):
        unit = "K+V GB/s" if decode else "TFLOPS"
        print(f"\n### {'Decode' if decode else 'Prefill'} (wall clock)\n")
        cols = " | ".join(f"x tck: {label}" for _, label in BASELINES)
        print(f"| Shape | tck ms | tck {unit} | {cols} | x tck: tck 1-pass |")
        print("|---|---:|---:|" + "---:|" * (len(BASELINES) + 1))
        for tag, impls in shapes.items():
            if is_decode(tag) != decode or "tck" not in impls:
                continue
            t = impls["tck"]
            cells = []
            for name, _ in BASELINES + [("tck-1pass", "")]:
                r = impls.get(name)
                cells.append(f"{float(r['t_over_t_tck']):.2f}" if r and r["median_ms"] else "—")
            speed = t["kv_gbs"] if decode else t["tflops"]
            print(f"| {tag} | {float(t['median_ms']):.3f} | {float(speed):.1f} | " + " | ".join(cells) + " |")


def read_ncu(path):
    lines = path.read_text(errors="replace").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if start is None:
        return None
    rows = list(csv.reader(lines[start:]))
    names = rows[0]
    kernels = [dict(zip(names, r)) for r in rows[1:] if r and r[0].isdigit()]
    if not kernels:
        return None
    times = [num(k["gpu__time_duration.sum"]) for k in kernels]
    total = sum(times)
    tensor = sum(t * num(k["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"]) for t, k in zip(times, kernels))
    return {
        "ms": total / 1e6,
        "mhz": min(num(k["sm__cycles_elapsed.avg.per_second"]) for k in kernels) / 1e6,
        "tensor": tensor / total,
        "dram_gb": sum(num(k["dram__bytes_read.sum"]) for k in kernels) / 1e9,
    }


def fixed_clock(run):
    folder = run / "attn-fixedclock"
    if not folder.is_dir():
        return
    tags = OrderedDict()
    for path in sorted(folder.glob("*.csv")):
        for impl in FIXED:
            if path.stem.endswith("-" + impl):
                tags.setdefault(path.stem[: -len(impl) - 1], {})[impl] = read_ncu(path)
    order = []
    with open(run / "bench-attention.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["shape"] not in order:
                order.append(r["shape"])
    for decode in (False, True):
        print(f"\n### {'Decode' if decode else 'Prefill'} (fixed clock, 585 MHz)\n")
        extra = "tck DRAM GB/s" if decode else "tck tensor pipe"
        print(f"| Shape | tck ms | SDPA ms | FA1 ms | SDPA / tck | FA1 / tck | {extra} | SDPA tensor pipe | FA1 tensor pipe | lowest clock MHz |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag in order:
            if is_decode(tag) != decode or tag not in tags:
                continue
            m = tags[tag]
            t, s, f = m.get("tck"), m.get("sdpa-efficient"), m.get("flash-attn-1")
            if t is None:
                continue
            ms = lambda x: f"{x['ms']:.3f}" if x else "—"
            ratio = lambda x: f"{x['ms'] / t['ms']:.2f}" if x else "—"
            pipe = lambda x: f"{x['tensor']:.0f}%" if x else "—"
            mine = f"{t['dram_gb'] / t['ms'] * 1e3:.0f}" if decode else pipe(t)
            clocks = min(x["mhz"] for x in (t, s, f) if x)
            print(f"| {tag} | {ms(t)} | {ms(s)} | {ms(f)} | {ratio(s)} | {ratio(f)} | {mine} | {pipe(s)} | {pipe(f)} | {clocks:.0f} |")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    wall_clock(run)
    fixed_clock(run)


if __name__ == "__main__":
    main()
