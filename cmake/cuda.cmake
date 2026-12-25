# ------------------------------------------------------------------------------
# cmake/cuda.cmake: CUDA language setup & ferminet_cuda_core
# ------------------------------------------------------------------------------

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

option(FERMINET_CUDA_FAST_MATH "Enable nvcc --use_fast_math (OFF preserves strict IEEE-754 FP32/FP64)" OFF)
option(FERMINET_CUDA_LAUNCH_CHECK "Enable synchronous CUDA kernel launch checks" OFF)

message(STATUS "CUDA toolkit:       ${CUDAToolkit_INCLUDE_DIRS} (v${CUDAToolkit_VERSION})")
message(STATUS "CUDA compiler:      ${CMAKE_CUDA_COMPILER} (host: ${CMAKE_CUDA_HOST_COMPILER})")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

add_library(ferminet_cuda_options INTERFACE)
target_include_directories(ferminet_cuda_options SYSTEM INTERFACE ${CUDAToolkit_INCLUDE_DIRS})
target_compile_definitions(ferminet_cuda_options INTERFACE FERMINET_HAS_CUDA=1)

target_compile_options(ferminet_cuda_options INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3 -DNDEBUG>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-O3 -lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-O0 -g -G>
)
if(FERMINET_CUDA_FAST_MATH)
  target_compile_options(ferminet_cuda_options INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
endif()
if(FERMINET_CUDA_LAUNCH_CHECK)
  target_compile_definitions(ferminet_cuda_options INTERFACE FERMINET_CUDA_LAUNCH_CHECK_SYNC=1)
endif()

target_link_libraries(ferminet_cuda_options INTERFACE
  CUDA::cudart
  CUDA::cublas
  CUDA::cusolver
  CUDA::curand
)

add_library(ferminet_cuda_core STATIC
  src/cuda/runtime.cu
  src/cuda/blas.cu
  src/cuda/kernels.cu
  src/cuda/slater_lu.cu
)

target_include_directories(ferminet_cuda_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(ferminet_cuda_core PUBLIC
  ferminet_core
  ferminet_cuda_options
)

set_target_properties(ferminet_cuda_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_core.cpp")
  add_executable(test_cuda_core tests/test_cuda_core.cpp)
  target_link_libraries(test_cuda_core PRIVATE ferminet_cuda_core)
  add_test(NAME test_cuda_core COMMAND test_cuda_core)
endif()
