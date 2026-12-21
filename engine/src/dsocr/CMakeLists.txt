# engine/src/dsocr/CMakeLists.txt - Standalone & integrated native Strata CUDA engine for DeepseekOCRForCausalLM
# (serves BOTH baidu/Unlimited-SVG and deepseek-ai/DeepSeek-OCR with zero Python / PyTorch / vLLM dependency).
#
# Quick standalone build on Colab L4 (sm_89):
#   cmake -S engine/src/dsocr -B build-dsocr -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
#   cmake --build build-dsocr -j
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_dsocr_standalone ON)
  project(strata_dsocr LANGUAGES CXX CUDA)
else()
  set(_dsocr_standalone OFF)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(_dsocr_standalone AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "CUDA SM architectures")
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

get_filename_component(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_library(dsocr_core STATIC
  dsocr_kernels.cu
  dsocr_vision.cu
  dsocr_decoder.cu
  ${_engine_root}/src/spec/suffix_drafter.cpp
)

target_include_directories(dsocr_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
)

target_link_libraries(dsocr_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)

target_compile_options(dsocr_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(strata-dsocr dsocr_main.cpp)
target_link_libraries(strata-dsocr PRIVATE dsocr_core)

add_executable(dsocr_cpu_test tests/dsocr_cpu_test.cpp ${_engine_root}/src/spec/suffix_drafter.cpp)
target_include_directories(dsocr_cpu_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
)
target_compile_options(dsocr_cpu_test PRIVATE -O3)
