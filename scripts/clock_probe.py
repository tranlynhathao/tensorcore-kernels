#!/usr/bin/env python3
"""Runs a 4096^3 FP16 matmul (cuBLAS through PyTorch) for 6 s at the default clock and at several
locked SM clocks, and prints the achieved TFLOPS, the SM clock and the active throttle reasons.

On a Colab T4 this shows that the 70 W power cap (reason 0x4) sets the clock under tensor-core
load and overrides a locked clock, which is why tck_bench rotates the order of the kernels instead
of locking the clock. Needs root for nvidia-smi -lgc; restores the default clocks at the end.
"""

import subprocess
import time

import torch

N = 4096


def query():
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.strip()


def main():
    a = torch.randn(N, N, device="cuda", dtype=torch.half)
    b = torch.randn(N, N, device="cuda", dtype=torch.half)
    try:
        for lock in [None, 1590, 1200, 900, 600, 495]:
            if lock is None:
                subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)
            else:
                r = subprocess.run(["nvidia-smi", "-lgc", f"{lock},{lock}"], capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"lock {lock}: nvidia-smi -lgc refused: {r.stdout.strip()} {r.stderr.strip()}")
                    continue
            for _ in range(20):
                a @ b
            torch.cuda.synchronize()
            start, runs, samples = time.time(), 0, []
            while time.time() - start < 6:
                for _ in range(10):
                    a @ b
                runs += 10
                samples.append(query())
            torch.cuda.synchronize()
            elapsed = time.time() - start
            clocks = sorted(int(s.split(",")[0]) for s in samples)
            power = sorted(float(s.split(",")[1]) for s in samples)
            temps = sorted(int(s.split(",")[2]) for s in samples)
            reasons = sorted({s.split(",")[3].strip() for s in samples})
            print(f"lock {lock or 'none':>5}: {2 * N**3 * runs / elapsed / 1e12:5.1f} TFLOPS, "
                  f"SM clock min/median/max {clocks[0]}/{clocks[len(clocks) // 2]}/{clocks[-1]} MHz, "
                  f"power median {power[len(power) // 2]:.1f} W, temperature {temps[0]}-{temps[-1]} C, "
                  f"throttle reasons {reasons}", flush=True)
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
