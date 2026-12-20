Tesla T4 (sm_75, 40 SMs), CUDA runtime 13000, driver 13000, cuBLAS 130101

### Square

| Shape (m x n x k) | cuBLAS TFLOPS | tck auto TFLOPS | auto vs cuBLAS | best tck kernel | best vs cuBLAS |
|---|---:|---:|---:|---|---:|
| 256 x 256 x 256 | 2.1 | 2.0 | 98% | mma64x64 | 97% |
| 512 x 512 x 512 | 12.8 | 11.4 | 91% | mma64x64 | 88% |
| 1024 x 1024 x 1024 | 26.7 | 21.4 | 80% | mma128x128 | 80% |
| 2048 x 2048 x 2048 | 23.4 | 18.0 | 77% | mma128x128 | 76% |
| 3072 x 3072 x 3072 | 22.8 | 18.8 | 84% | mma128x128 | 84% |
| 4096 x 4096 x 4096 | 22.9 | 19.0 | 84% | mma128x128 | 84% |
| 6144 x 6144 x 6144 | 18.6 | 16.7 | 84% | mma128x128 | 83% |
| 8192 x 8192 x 8192 | 18.6 | 7.8 | 47% | mma128x256 | 74% |

### Linear layers of an 8B decoder

| Shape (m x n x k) | cuBLAS TFLOPS | tck auto TFLOPS | auto vs cuBLAS | best tck kernel | best vs cuBLAS |
|---|---:|---:|---:|---|---:|
| qkv_proj 16 x 6144 x 4096 | 3.6 | 3.5 | 99% | mma64x64 | 98% |
| o_proj 16 x 4096 x 4096 | 3.0 | 3.3 | 109% | mma64x64 | 109% |
| gate_up_proj 16 x 28672 x 4096 | 4.1 | 3.2 | 79% | mma64x64 | 78% |
| down_proj 16 x 4096 x 14336 | 3.6 | 3.3 | 92% | mma64x64 | 92% |
| qkv_proj 256 x 6144 x 4096 | 17.3 | 12.1 | 70% | mma128x128 | 70% |
| o_proj 256 x 4096 x 4096 | 18.0 | 14.8 | 82% | mma128x128 | 82% |
| gate_up_proj 256 x 28672 x 4096 | 20.1 | 16.7 | 83% | mma128x128 | 83% |
| down_proj 256 x 4096 x 14336 | 20.6 | 17.0 | 82% | mma128x128 | 82% |
| qkv_proj 2048 x 6144 x 4096 | 19.8 | 16.7 | 83% | mma128x128 | 83% |
| o_proj 2048 x 4096 x 4096 | 19.8 | 16.1 | 82% | mma128x128 | 81% |
| gate_up_proj 2048 x 28672 x 4096 | 15.7 | 14.1 | 91% | mma128x128 | 79% |
| down_proj 2048 x 4096 x 14336 | 19.2 | 16.3 | 81% | mma128x128 | 81% |

### Ablation

| Kernel | 2048x2048x2048 TFLOPS | vs cuBLAS | 4096x4096x4096 TFLOPS | vs cuBLAS |
|---|---:|---:|---:|---:|
| naive | 0.3 | 2% | — | — |
| wmma | 8.4 | 45% | 10.6 | 44% |
| mma128x128-noswizzle | 5.9 | 32% | 6.5 | 28% |
| mma128x128-1stage | 14.6 | 79% | 20.3 | 83% |
| mma128x128 | 14.4 | 78% | 22.2 | 86% |
| cublas | 18.5 | 100% | 25.1 | 100% |

### Fixed clock (Nsight Compute, 585 MHz base clock, caches flushed, median of 3 launches)

| Shape (m x n x k) | cuBLAS ms | cuBLAS TFLOPS | auto vs cuBLAS | auto SM clock MHz | best tck kernel | best vs cuBLAS | cuBLAS kernels per call |
|---|---:|---:|---:|---:|---|---:|---|
| 256 x 256 x 256 | 0.021 | 1.6 | 100% | 583 | mma64x64 | 100% | 1: `turing_fp16_s1688gemm_fp16_64x64_sliced1x4_ldg8_f2f_nn` |
| 512 x 512 x 512 | 0.037 | 7.3 | 81% | 585 | mma64x64 | 82% | 1: `turing_fp16_s1688gemm_fp16_64x128_sliced1x2_ldg8_f2f_nn` |
| 1024 x 1024 x 1024 | 0.144 | 15.0 | 78% | 585 | mma128x128-1stage | 82% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| 2048 x 2048 x 2048 | 0.946 | 18.2 | 76% | 585 | mma128x128-1stage | 78% | 1: `turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_nn` |
| 3072 x 3072 x 3072 | 3.001 | 19.3 | 84% | 585 | mma128x128-1stage | 85% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| 4096 x 4096 x 4096 | 6.539 | 21.0 | 84% | 585 | mma128x128-1stage | 85% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| 6144 x 6144 x 6144 | 21.110 | 22.0 | 84% | 585 | mma128x128 | 84% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| 8192 x 8192 x 8192 | 52.212 | 21.1 | 47% | 318 | mma128x256 | 66% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| qkv_proj 16 x 6144 x 4096 | 0.235 | 3.4 | 70% | 585 | mma64x64 | 70% | 2: `cublasLt::splitKreduce_kernel<32, 16, int, __half, __half, float, __half, 0, __half, __half, __half, 1, 0, 0, 0>`, `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_nn` |
| o_proj 16 x 4096 x 4096 | 0.202 | 2.7 | 83% | 585 | mma64x64 | 84% | 2: `cublasLt::splitKreduce_kernel<32, 16, int, __half, __half, float, __half, 0, __half, __half, __half, 1, 0, 0, 0>`, `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_nn` |
| gate_up_proj 16 x 28672 x 4096 | 0.933 | 4.0 | 66% | 585 | mma64x64 | 67% | 1: `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_nn` |
| down_proj 16 x 4096 x 14336 | 0.571 | 3.3 | 70% | 585 | mma64x64 | 70% | 2: `cublasLt::splitKreduce_kernel<32, 16, int, __half, __half, float, __half, 0, __half, __half, __half, 1, 0, 0, 0>`, `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_nn` |
| qkv_proj 256 x 6144 x 4096 | 0.777 | 16.6 | 70% | 585 | mma128x128 | 69% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| o_proj 256 x 4096 x 4096 | 0.509 | 16.9 | 82% | 585 | mma128x128-1stage | 85% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| gate_up_proj 256 x 28672 x 4096 | 2.975 | 20.2 | 83% | 585 | mma128x128-1stage | 86% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| down_proj 256 x 4096 x 14336 | 1.721 | 17.5 | 83% | 585 | mma128x128-1stage | 87% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| qkv_proj 2048 x 6144 x 4096 | 4.995 | 20.6 | 83% | 585 | mma128x128-1stage | 83% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| o_proj 2048 x 4096 x 4096 | 3.410 | 20.2 | 82% | 585 | mma128x128-1stage | 85% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| gate_up_proj 2048 x 28672 x 4096 | 22.483 | 21.4 | 84% | 585 | mma128x128 | 84% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |
| down_proj 2048 x 4096 x 14336 | 11.272 | 21.3 | 82% | 585 | mma128x128 | 82% | 1: `turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_stages_32x1_nn` |

SM clock during these kernels (median over all of them): 585 MHz. An auto clock below the locked base value means the 70 W power cap lowered it during that kernel.

### Profile at 4096 x 4096 x 4096

| Implementation | ms | TFLOPS | tensor pipe busy | ldmatrix wavefronts / instr | shared store wavefronts / instr | shared load wavefronts / instr | registers / thread | blocks / SM (register limit) | warps active | DRAM read MB | L2 hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cublas | 6.541 | 21.0 | 88% | 4.00 | 3.57 | 3.33 | 234 | 1 | 25% | 646 | 72% |
| auto | 7.758 | 17.7 | 78% | 4.00 | 4.00 | — | 252 | 2 | 25% | 758 | 81% |
| wmma | 14.615 | 9.4 | 39% | 2.00 | 5.88 | 8.00 | 130 | 1 | 25% | 893 | 78% |
| mma128x128-noswizzle | 21.684 | 6.3 | 27% | 24.00 | 4.00 | — | 252 | 2 | 25% | 746 | 81% |
| mma128x128-1stage | 7.675 | 17.9 | 75% | 4.00 | 4.00 | — | 254 | 2 | 24% | 521 | 86% |
| mma128x128 | 7.758 | 17.7 | 78% | 4.00 | 4.00 | — | 252 | 2 | 25% | 684 | 82% |
| mma128x256 | 10.077 | 13.6 | 57% | 4.00 | 4.00 | — | 242 | 1 | 25% | 498 | 82% |
| mma256x128 | 10.590 | 13.0 | 55% | 4.00 | 4.00 | — | 246 | 1 | 25% | 620 | 80% |
| mma64x64 | 14.067 | 9.8 | 43% | 4.00 | 4.00 | — | 96 | 5 | 50% | 1344 | 83% |
| mma128x128w8 | 11.177 | 12.3 | 52% | 4.00 | 4.00 | — | 158 | 1 | 25% | 1613 | 61% |

SM clock: 585 MHz (Nsight Compute's base-clock control). Wavefronts per instruction: 4 is conflict-free for ldmatrix.x4 and for a warp's 16-byte stores; 8 or more means 2-way conflicts or worse.

### Accuracy against an FP64 reference

| m x n x k | impl | RMS relative error | max abs error | max error / bound |
|---|---|---:|---:|---:|
| 1024 x 1024 x 1024 | cublas | 2.079e-04 | 6.269e-02 | 0.2756 |
| 1024 x 1024 x 1024 | tck-auto | 2.079e-04 | 6.269e-02 | 0.2756 |
| 2048 x 2048 x 8192 | cublas | 2.934e-04 | 2.839e-01 | 0.0272 |
| 2048 x 2048 x 8192 | tck-auto | 2.076e-04 | 1.305e-01 | 0.0127 |
| 4096 x 4096 x 4096 | cublas | 2.078e-04 | 1.265e-01 | 0.0483 |
| 4096 x 4096 x 4096 | tck-auto | 2.078e-04 | 1.265e-01 | 0.0483 |
