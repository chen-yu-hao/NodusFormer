# ------------------------------------------------------------------------------
# cmake/cuda.cmake: CUDA 11.8 (`sm_89` RTX 4090) language setup & ferminet_cuda_core
# ------------------------------------------------------------------------------

enable_language(CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

option(FERMINET_CUDA_FAST_MATH "Enable nvcc --use_fast_math (OFF preserves strict IEEE-754 FP32/FP64)" OFF)

get_filename_component(_cuda_bin_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
get_filename_component(FERMINET_CUDA_ROOT "${_cuda_bin_dir}" DIRECTORY)
set(FERMINET_CUDA_INCLUDE_DIR "${FERMINET_CUDA_ROOT}/include")
set(FERMINET_CUDA_LIB_DIR "${FERMINET_CUDA_ROOT}/lib64")

message(STATUS "CUDA root:          ${FERMINET_CUDA_ROOT}")
message(STATUS "CUDA compiler:      ${CMAKE_CUDA_COMPILER} (host: ${CMAKE_CUDA_HOST_COMPILER})")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

add_library(ferminet_cuda_options INTERFACE)
target_include_directories(ferminet_cuda_options SYSTEM INTERFACE "${FERMINET_CUDA_INCLUDE_DIR}")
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

if(EXISTS "${FERMINET_CUDA_LIB_DIR}/libcudart_static.a")
  set(_ferminet_cudart_lib "${FERMINET_CUDA_LIB_DIR}/libcudart_static.a")
else()
  set(_ferminet_cudart_lib "-lcudart")
endif()

target_link_libraries(ferminet_cuda_options INTERFACE
  "-L${FERMINET_CUDA_LIB_DIR}"
  "-Wl,-rpath,${FERMINET_CUDA_LIB_DIR}"
  "${_ferminet_cudart_lib}"
  "-lcublas"
  "-lcusolver"
  "-lcurand"
  "-ldl"
  "-lpthread"
  "-lrt"
)

add_library(ferminet_cuda_core STATIC
  src/cuda/runtime.cu
  src/cuda/blas.cu
  src/cuda/kernels.cu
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
