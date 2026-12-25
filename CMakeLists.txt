cmake_minimum_required(VERSION 3.20)

option(FERMINET_ENABLE_CUDA "Enable CUDA GPU backend" OFF)

# CUDA compiler discovery and architecture defaults before project():
if(FERMINET_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDACXX} AND EXISTS "$ENV{CUDACXX}")
      set(CMAKE_CUDA_COMPILER "$ENV{CUDACXX}" CACHE FILEPATH "CUDA nvcc compiler")
    elseif(DEFINED ENV{CUDA_HOME} AND EXISTS "$ENV{CUDA_HOME}/bin/nvcc")
      set(CMAKE_CUDA_COMPILER "$ENV{CUDA_HOME}/bin/nvcc" CACHE FILEPATH "CUDA nvcc compiler")
    elseif(DEFINED ENV{CUDA_PATH} AND EXISTS "$ENV{CUDA_PATH}/bin/nvcc")
      set(CMAKE_CUDA_COMPILER "$ENV{CUDA_PATH}/bin/nvcc" CACHE FILEPATH "CUDA nvcc compiler")
    else()
      find_program(_ferminet_nvcc NAMES nvcc PATHS "$ENV{CONDA_PREFIX}/bin" "/usr/local/cuda/bin")
      if(_ferminet_nvcc)
        set(CMAKE_CUDA_COMPILER "${_ferminet_nvcc}" CACHE FILEPATH "CUDA nvcc compiler")
      endif()
    endif()
  endif()
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "CUDA host compiler")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_ferminet_has_local_gpu FALSE)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      find_program(_ferminet_nvidia_smi NAMES nvidia-smi)
      if(_ferminet_nvidia_smi)
        execute_process(
          COMMAND "${_ferminet_nvidia_smi}" -L
          RESULT_VARIABLE _ferminet_smi_rc
          OUTPUT_VARIABLE _ferminet_smi_out
          ERROR_QUIET
          TIMEOUT 5
        )
        if(_ferminet_smi_rc EQUAL 0 AND _ferminet_smi_out MATCHES "GPU ")
          set(_ferminet_has_local_gpu TRUE)
        endif()
      endif()
    endif()
    if(_ferminet_has_local_gpu)
      set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "Target NVIDIA GPU architectures")
    else()
      set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "Target NVIDIA GPU architectures")
    endif()
  endif()
endif()

project(ferminet_cpp VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(FERMINET_ENABLE_OPENMP "Enable OpenMP multi-threading" ON)
option(FERMINET_ENABLE_NATIVE_ARCH "Enable -march=native (AVX-512 on Xeon 8176)" ON)
option(FERMINET_MKL_SEQUENTIAL "Link sequential MKL (default: GNU-OpenMP MKL; auto-serializes inside walker loops)" OFF)
option(FERMINET_BUILD_TESTS "Build ferminet_cpp unit tests" ON)

# ------------------------------------------------------------------------------
# Compiler flags: full AVX-512 + FMA optimization while preserving IEEE NaN/Inf
# (critical for VMC nodal surfaces, logsumexp, and NaN recovery).
# ------------------------------------------------------------------------------
add_library(ferminet_compile_options INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
  target_compile_options(ferminet_compile_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wno-unused-parameter>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3 -DNDEBUG -fno-math-errno -fno-trapping-math -funroll-loops>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:-O3 -g -fno-math-errno -fno-trapping-math>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-O0 -g>
  )
  if(FERMINET_ENABLE_NATIVE_ARCH)
    target_compile_options(ferminet_compile_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  endif()
endif()

# ------------------------------------------------------------------------------
# OpenMP
# ------------------------------------------------------------------------------
if(FERMINET_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
endif()

# ------------------------------------------------------------------------------
# Intel MKL (preferred) or OpenBLAS / reference BLAS+LAPACK fallback
# ------------------------------------------------------------------------------
set(MKL_SEARCH_LIB_DIRS)
set(MKL_SEARCH_INC_DIRS)
foreach(_env_prefix MKLROOT VIRTUAL_ENV CONDA_PREFIX)
  if(DEFINED ENV{${_env_prefix}} AND NOT "$ENV{${_env_prefix}}" STREQUAL "")
    list(APPEND MKL_SEARCH_LIB_DIRS "$ENV{${_env_prefix}}/lib/intel64" "$ENV{${_env_prefix}}/lib")
    list(APPEND MKL_SEARCH_INC_DIRS "$ENV{${_env_prefix}}/include")
  endif()
endforeach()

find_library(MKL_LP64_LIB NAMES mkl_intel_lp64 PATHS ${MKL_SEARCH_LIB_DIRS} NO_DEFAULT_PATH)
find_library(MKL_CORE_LIB NAMES mkl_core PATHS ${MKL_SEARCH_LIB_DIRS} NO_DEFAULT_PATH)
unset(MKL_THREAD_LIB CACHE)  # re-resolve whenever FERMINET_MKL_SEQUENTIAL changes
if(FERMINET_MKL_SEQUENTIAL)
  find_library(MKL_THREAD_LIB NAMES mkl_sequential PATHS ${MKL_SEARCH_LIB_DIRS} NO_DEFAULT_PATH)
else()
  find_library(MKL_THREAD_LIB NAMES mkl_gnu_thread mkl_sequential PATHS ${MKL_SEARCH_LIB_DIRS} NO_DEFAULT_PATH)
endif()
find_path(MKL_INCLUDE_DIR NAMES mkl.h mkl_cblas.h PATHS ${MKL_SEARCH_INC_DIRS} NO_DEFAULT_PATH)

add_library(ferminet_blas_lapack INTERFACE)

if(MKL_LP64_LIB AND MKL_CORE_LIB AND MKL_THREAD_LIB)
  get_filename_component(MKL_LIB_DIR "${MKL_LP64_LIB}" DIRECTORY)
  message(STATUS "Found Intel MKL libs in: ${MKL_LIB_DIR}")
  message(STATUS "  LP64:   ${MKL_LP64_LIB}")
  message(STATUS "  Thread: ${MKL_THREAD_LIB}")
  message(STATUS "  Core:   ${MKL_CORE_LIB}")

  target_compile_definitions(ferminet_blas_lapack INTERFACE FERMINET_USE_MKL=1)
  if(MKL_INCLUDE_DIR)
    message(STATUS "Found Intel MKL headers in: ${MKL_INCLUDE_DIR}")
    target_include_directories(ferminet_blas_lapack SYSTEM INTERFACE "${MKL_INCLUDE_DIR}")
    target_compile_definitions(ferminet_blas_lapack INTERFACE FERMINET_HAS_MKL_H=1)
  endif()

  target_link_libraries(ferminet_blas_lapack INTERFACE
    "-Wl,--no-as-needed"
    "${MKL_LP64_LIB}"
    "${MKL_THREAD_LIB}"
    "${MKL_CORE_LIB}"
    pthread
    m
    dl
  )
else()
  message(STATUS "Intel MKL not found; falling back to system/env BLAS/LAPACK")
  foreach(_env_prefix VIRTUAL_ENV CONDA_PREFIX)
    if(DEFINED ENV{${_env_prefix}} AND EXISTS "$ENV{${_env_prefix}}")
      list(APPEND CMAKE_PREFIX_PATH "$ENV{${_env_prefix}}")
    endif()
  endforeach()
  find_package(BLAS REQUIRED)
  find_package(LAPACK REQUIRED)
  target_link_libraries(ferminet_blas_lapack INTERFACE ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} m pthread dl)
endif()

# ------------------------------------------------------------------------------
# ferminet_core library
# ------------------------------------------------------------------------------
add_library(ferminet_core STATIC
  src/core/linalg.cpp
  src/core/jet.cpp
  src/core/vjp.cpp
)

target_include_directories(ferminet_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(ferminet_core PUBLIC
  ferminet_compile_options
  ferminet_blas_lapack
)

if(FERMINET_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
  target_compile_options(ferminet_core PUBLIC
    $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>
  )
  target_link_libraries(ferminet_core PUBLIC ${OpenMP_CXX_LIBRARIES})
  target_compile_definitions(ferminet_core PUBLIC FERMINET_HAS_OPENMP=1)
endif()

set_target_properties(ferminet_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------
if(FERMINET_BUILD_TESTS)
  enable_testing()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_core.cpp")
    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE ferminet_core)
    add_test(NAME test_core COMMAND test_core)
  endif()
endif()

# ------------------------------------------------------------------------------
# Modular Subsystem CMake Hooks (allows parallel development without editing CMakeLists.txt)
# ------------------------------------------------------------------------------
if(FERMINET_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cuda.cmake")
  message(STATUS "Including CUDA core module: cmake/cuda.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/cuda.cmake")
endif()

foreach(_mod net ham vmc opt bindings)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/${_mod}.cmake")
    message(STATUS "Including ferminet module: cmake/${_mod}.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/${_mod}.cmake")
  endif()
endforeach()

if(FERMINET_ENABLE_CUDA)
  foreach(_cmod cuda_net cuda_ham cuda_opt cuda_train)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/${_cmod}.cmake")
      message(STATUS "Including CUDA module: cmake/${_cmod}.cmake")
      include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/${_cmod}.cmake")
    endif()
  endforeach()
endif()
