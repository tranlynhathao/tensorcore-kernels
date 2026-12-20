// One launch of the 128x128 kernel per (size, raster group), for Nsight Compute. Inputs are zero:
// DRAM bytes do not depend on the data, and zeros keep the board below its power cap, so the
// clock stays at the locked value and times compare per cycle.
#include <cstdio>
#include <cuda_fp16.h>
#include "tck/tck.h"

int main() {
  const int sizes[] = {4096, 6144, 8192};
  const int groups[] = {1, 2, 4, 8, 16};
  for (int s : sizes) {
    __half *a, *b, *c;
    const size_t bytes = size_t(s) * s * sizeof(__half);
    cudaMalloc(&a, bytes);
    cudaMalloc(&b, bytes);
    cudaMalloc(&c, bytes);
    cudaMemset(a, 0, bytes);
    cudaMemset(b, 0, bytes);
    for (int g : groups) {
      tck::HgemmOptions o;
      o.algo = tck::Algo::kMma128x128;
      o.raster_group = g;
      const tck::Status st = tck::hgemm(s, s, s, 1.f, a, s, b, s, 0.f, c, s, nullptr, o);
      cudaDeviceSynchronize();
      std::printf("size %d group %d: %s\n", s, g, tck::status_string(st));
    }
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
  }
}
