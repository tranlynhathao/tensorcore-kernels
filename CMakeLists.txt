cmake_minimum_required(VERSION 3.20)
project(tensorcore_kernels LANGUAGES CXX CUDA)

# T4 (Turing) by default. The kernels need sm_75 for ldmatrix and mma.m16n8k8 and run unchanged
# on newer GPUs, e.g. -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89".
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(TCK_PTXAS_VERBOSE "Print register, spill and shared-memory use of every kernel" OFF)
option(TCK_WERROR "Treat warnings as errors" OFF)
option(TCK_BUILD_BENCH "Build the cuBLAS benchmark" ON)

find_package(CUDAToolkit REQUIRED)

set(TCK_CUDA_FLAGS -lineinfo -Xcompiler=-Wall,-Wextra)
if(TCK_PTXAS_VERBOSE)
  list(APPEND TCK_CUDA_FLAGS -Xptxas=-v)
endif()
if(TCK_WERROR)
  list(APPEND TCK_CUDA_FLAGS -Werror=all-warnings -Xcompiler=-Werror)
endif()

add_library(tck STATIC
  src/api.cu
  src/hgemm_simple.cu
  src/hgemm_wmma.cu
  src/hgemm_mma.cu
  src/attention.cu
  src/attention_api.cu)
target_include_directories(tck PUBLIC include PRIVATE src)
target_compile_options(tck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${TCK_CUDA_FLAGS}>)
target_link_libraries(tck PUBLIC CUDA::cudart)
set_target_properties(tck PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(tck_test tests/test_hgemm.cu)
target_include_directories(tck_test PRIVATE src tests)
target_compile_options(tck_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${TCK_CUDA_FLAGS}>)
target_link_libraries(tck_test PRIVATE tck)

add_executable(tck_test_attention tests/test_attention.cu)
target_include_directories(tck_test_attention PRIVATE src tests)
target_compile_options(tck_test_attention PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${TCK_CUDA_FLAGS}>)
target_link_libraries(tck_test_attention PRIVATE tck)

if(TCK_BUILD_BENCH)
  add_executable(tck_bench bench/bench_hgemm.cu)
  target_include_directories(tck_bench PRIVATE src tests)
  target_compile_options(tck_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${TCK_CUDA_FLAGS}>)
  target_link_libraries(tck_bench PRIVATE tck CUDA::cublas)
endif()

enable_testing()
add_test(NAME hgemm COMMAND tck_test)
add_test(NAME attention COMMAND tck_test_attention)
