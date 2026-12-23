# ------------------------------------------------------------------------------
# ferminet_cuda_opt: VRAM-Resident GPU Optimizers (Adam, LAMB, KFAC, P-SPRING)
# ------------------------------------------------------------------------------
add_library(ferminet_cuda_opt STATIC
  src/cuda/opt.cu
  src/cuda/opt_first_order.cu
  src/cuda/opt_kfac.cu
  src/cuda/opt_spring.cu
  src/cuda/opt_ekspring.cu
  src/cuda/opt_second_order.cu
)

target_link_libraries(ferminet_cuda_opt PUBLIC
  ferminet_cuda_core
  ferminet_opt
)

set_target_properties(ferminet_cuda_opt PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_opt.cpp")
  add_executable(test_cuda_opt tests/test_cuda_opt.cpp)
  target_link_libraries(test_cuda_opt PRIVATE ferminet_cuda_opt)
  target_compile_definitions(test_cuda_opt PRIVATE
    FERMINET_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
  )
  add_test(NAME test_cuda_opt COMMAND test_cuda_opt)
endif()
