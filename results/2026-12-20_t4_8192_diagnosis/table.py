"""Prints the Markdown tables of README.md from stride-ncu.csv and raster-ncu.csv."""
import csv
from pathlib import Path

here = Path(__file__).parent


def launches(name):
    lines = (here / name).read_text().splitlines()
    rows = list(csv.reader(line for line in lines if line.startswith('"')))
    header = rows[0]
    for row in rows[2:]:
        r = dict(zip(header, row))
        num = lambda key: float(r[key].replace(",", ""))
        yield {
            "kernel": r["Kernel Name"],
            "ms": num("gpu__time_duration.sum") / 1e6,
            "mhz": num("sm__cycles_elapsed.avg.per_second") / 1e6,
            "dram_gb": num("dram__bytes_read.sum") / 1e9,
            "l2": num("lts__t_sector_hit_rate.pct"),
            "tensor": num("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
        }


def label(kernel):
    if "hgemm_mma_kernel" not in kernel:
        return "cuBLAS"
    for cfg, name in (("<128, 128,", "mma128x128"), ("<128, 256,", "mma128x256"), ("<256, 128,", "mma256x128")):
        if cfg in kernel:
            return name
    return kernel[:40]


shapes = [(6144, 6144), (7168, 7168), (8064, 8064), (8192, 8192), (8192, 8256), (8192, 8320)]
print("| n = m = k | row stride | kernel | ms | SM clock MHz | Mcycles | DRAM read GB | L2 hit | vs cuBLAS (time) | vs cuBLAS (cycles) |")
print("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
stride = list(launches("stride-ncu.csv"))
for i, (n, ld) in enumerate(shapes):
    group = stride[4 * i:4 * i + 4]
    cub = group[0]
    for x in group:
        cyc = x["ms"] * x["mhz"] / 1e3
        cub_cyc = cub["ms"] * cub["mhz"] / 1e3
        print(f"| {n} | {ld} | {label(x['kernel'])} | {x['ms']:.1f} | {x['mhz']:.0f} | {cyc:.1f} | {x['dram_gb']:.1f} "
              f"| {x['l2']:.0f}% | {100 * cub['ms'] / x['ms']:.0f}% | {100 * cub_cyc / cyc:.0f}% |")

print()
print("| n = m = k | raster group | ms | SM clock MHz | DRAM read GB | L2 hit |")
print("|---:|---:|---:|---:|---:|---:|")
for i, x in enumerate(launches("raster-ncu.csv")):
    n, g = (4096, 6144, 8192)[i // 5], (1, 2, 4, 8, 16)[i % 5]
    print(f"| {n} | {g} | {x['ms']:.1f} | {x['mhz']:.0f} | {x['dram_gb']:.1f} | {x['l2']:.0f}% |")
