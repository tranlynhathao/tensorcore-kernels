# Why the 128 x 128 kernel is slow at 8192 x 8192 x 8192 (T4, 2026-12-20)

In the main run (`../2026-12-20_t4_colab`), `auto` (the `mma128x128` kernel) reaches 84% of
cuBLAS at 6144³ but 47% at 8192³, at Nsight Compute's locked base clock as well as on the wall
clock. This folder holds the measurements that explain it. Same Colab T4 and build as the main
run; Nsight Compute locks the SM clock at its 585 MHz base value and flushes the caches before
every launch.

## Finding

The 128 x 128 kernel reads far more from DRAM than cuBLAS at the largest sizes: 16.8 GB at 8192³
against cuBLAS's 3.8 GB, with an L2 hit rate of 45%. That traffic costs power, the T4 reaches its
70 W cap, and the board lowers the SM clock to about 320 MHz even though Nsight Compute asked for
585 MHz. Per clock cycle the kernel still does 85% of cuBLAS's work; the loss is all in the clock.

- Padding the row stride from 8192 to 8256 or 8320 elements cuts the DRAM traffic to 6.6–7.2 GB
  (L2 hit 77–79%) and brings the kernel to 81–83% of cuBLAS. The power-of-two stride (16 KiB)
  makes it worst, but 8064³ (not a power of two) also reads 8.8 GB and loses clock.
- The 128 x 256 and 256 x 128 tiles read 3.5–4.6 GB and keep the 585 MHz clock, but do only
  63–66% of cuBLAS's work per cycle, so they are no fix as they stand.
- Raster group (how many tile rows are launched side by side; zero inputs, so the clock holds):
  at 8192³ a group of 2 reads 8.9 GB and the default of 8 reads 16.5 GB, at the same 62 ms. At
  4096³ and 6144³ a group of 4 reads the least. The order changes DRAM traffic, so power, not the
  work per cycle.

Not fixed in this version. Ways to cut the traffic: bring a 256 x 128 tile to the per-cycle
efficiency of the 128 x 128 one (cuBLAS uses 256 x 128), or choose the raster group by size.

## Launches at fixed clock, random inputs (`stride.py`, `stride-ncu.csv`)

"vs cuBLAS (cycles)" compares SM cycles, which removes the clock drop.

| n = m = k | row stride | kernel | ms | SM clock MHz | Mcycles | DRAM read GB | L2 hit | vs cuBLAS (time) | vs cuBLAS (cycles) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6144 | 6144 | cuBLAS | 21.1 | 585 | 12.3 | 4.7 | 36% | 100% | 100% |
| 6144 | 6144 | mma128x128 | 25.1 | 585 | 14.7 | 2.8 | 78% | 84% | 84% |
| 6144 | 6144 | mma128x256 | 33.5 | 585 | 19.6 | 1.5 | 83% | 63% | 63% |
| 6144 | 6144 | mma256x128 | 35.6 | 585 | 20.8 | 2.0 | 81% | 59% | 59% |
| 7168 | 7168 | cuBLAS | 34.3 | 585 | 20.1 | 4.4 | 66% | 100% | 100% |
| 7168 | 7168 | mma128x128 | 40.6 | 580 | 23.5 | 6.5 | 70% | 84% | 85% |
| 7168 | 7168 | mma128x256 | 52.9 | 585 | 30.9 | 2.4 | 83% | 65% | 65% |
| 7168 | 7168 | mma256x128 | 56.5 | 585 | 33.0 | 3.1 | 81% | 61% | 61% |
| 8064 | 8064 | cuBLAS | 52.2 | 568 | 29.6 | 7.1 | 63% | 100% | 100% |
| 8064 | 8064 | mma128x128 | 68.5 | 485 | 33.2 | 8.8 | 70% | 76% | 89% |
| 8064 | 8064 | mma128x256 | 78.0 | 581 | 45.3 | 7.3 | 64% | 67% | 65% |
| 8064 | 8064 | mma256x128 | 81.7 | 585 | 47.8 | 5.7 | 76% | 64% | 62% |
| 8192 | 8192 | cuBLAS | 52.5 | 580 | 30.5 | 3.8 | 84% | 100% | 100% |
| 8192 | 8192 | mma128x128 | 111.9 | 321 | 35.9 | 16.8 | 45% | 47% | 85% |
| 8192 | 8192 | mma128x256 | 79.2 | 585 | 46.4 | 3.5 | 83% | 66% | 66% |
| 8192 | 8192 | mma256x128 | 83.1 | 585 | 48.6 | 4.6 | 81% | 63% | 63% |
| 8192 | 8256 | cuBLAS | 56.1 | 531 | 29.8 | 8.7 | 67% | 100% | 100% |
| 8192 | 8256 | mma128x128 | 67.6 | 508 | 34.3 | 7.2 | 77% | 83% | 87% |
| 8192 | 8256 | mma128x256 | 80.0 | 578 | 46.2 | 7.7 | 64% | 70% | 64% |
| 8192 | 8256 | mma256x128 | 83.9 | 585 | 49.1 | 4.7 | 81% | 67% | 61% |
| 8192 | 8320 | cuBLAS | 53.8 | 557 | 30.0 | 6.3 | 76% | 100% | 100% |
| 8192 | 8320 | mma128x128 | 66.5 | 527 | 35.1 | 6.6 | 79% | 81% | 85% |
| 8192 | 8320 | mma128x256 | 79.8 | 585 | 46.7 | 3.7 | 83% | 67% | 64% |
| 8192 | 8320 | mma256x128 | 84.9 | 585 | 49.7 | 4.7 | 81% | 63% | 60% |

## The 128 x 128 kernel by raster group, zero inputs (`raster.cu`, `raster-ncu.csv`)

| n = m = k | raster group | ms | SM clock MHz | DRAM read GB | L2 hit |
|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 7.8 | 585 | 1.2 | 60% |
| 4096 | 2 | 7.8 | 585 | 0.9 | 71% |
| 4096 | 4 | 7.8 | 585 | 0.6 | 81% |
| 4096 | 8 | 7.8 | 585 | 0.7 | 83% |
| 4096 | 16 | 7.6 | 585 | 0.9 | 79% |
| 6144 | 1 | 26.6 | 585 | 5.6 | 43% |
| 6144 | 2 | 26.1 | 585 | 4.0 | 62% |
| 6144 | 4 | 25.2 | 585 | 2.6 | 78% |
| 6144 | 8 | 25.6 | 585 | 4.0 | 69% |
| 6144 | 16 | 25.7 | 585 | 4.2 | 68% |
| 8192 | 1 | 62.1 | 585 | 11.6 | 48% |
| 8192 | 2 | 62.2 | 585 | 8.9 | 64% |
| 8192 | 4 | 61.8 | 585 | 12.2 | 57% |
| 8192 | 8 | 63.4 | 580 | 16.5 | 45% |
| 8192 | 16 | 63.2 | 577 | 16.4 | 49% |

## Reproduce

On the T4, from the repository root, after `scripts/t4_suite.sh OUT build python`:

```bash
bash results/2026-12-20_t4_8192_diagnosis/run.sh
python3 results/2026-12-20_t4_8192_diagnosis/table.py
```
