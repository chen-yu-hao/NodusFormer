# ------------------------------------------------------------------------------
# cmake/cuda_ham.cmake: CUDA GPU Hamiltonians, Ewald, ECP, PH/GenECP, SCF Targets,
# VRAM-Resident MCMC Samplers & Loss Clipper (`sm_89` RTX 4090)
# ------------------------------------------------------------------------------

set_source_files_properties(src/cuda/ham_bridge.cu PROPERTIES
  LANGUAGE CXX
  COMPILE_OPTIONS "-x;c++"
)

add_library(ferminet_cuda_ham STATIC
  src/cuda/ham_bridge.cu
  src/cuda/ham.cu
  src/cuda/core_hole.cu
  src/cuda/sampler.cu
  src/cuda/relativistic_ham.cu
)

target_include_directories(ferminet_cuda_ham PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(ferminet_cuda_ham PUBLIC
  ferminet_cuda_core
  ferminet_cuda_net
  ferminet_ham
  ferminet_vmc
)

set_target_properties(ferminet_cuda_ham PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_ham.cpp")
  add_executable(test_cuda_ham tests/test_cuda_ham.cpp)
  target_link_libraries(test_cuda_ham PRIVATE ferminet_cuda_ham)
  target_compile_definitions(test_cuda_ham PRIVATE
    FERMINET_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
  )
  add_test(NAME test_cuda_ham COMMAND test_cuda_ham)
endif()
