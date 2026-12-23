# ------------------------------------------------------------------------------
# cmake/cuda_net.cmake: CUDA GPU Wavefunctions (ferminet_cuda_net & test_cuda_net)
# ------------------------------------------------------------------------------
add_library(ferminet_cuda_net STATIC
  src/cuda/net_features_jastrow.cu
  src/cuda/net_envelopes_orbitals.cu
  src/cuda/net_ferminet.cu
  src/cuda/net_nodusformer.cu
  src/cuda/net_nodusformer_eval.cu
  src/cuda/net_nodusformer_jet.cu
  src/cuda/net_nodusformer_vjp.cu
  src/cuda/net_nodusformer_mse.cu
  src/cuda/net_fir_nodusformer.cu
  src/cuda/net_fir_nodusformer_eval.cu
  src/cuda/net_fir_nodusformer_jet.cu
  src/cuda/net_fir_nodusformer_vjp.cu
  src/cuda/net_lapnet.cu
  src/cuda/net_psiformer.cu
  src/cuda/spinor.cu
  src/cuda/symmetry.cu
)

target_include_directories(ferminet_cuda_net
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(ferminet_cuda_net PUBLIC
  ferminet_cuda_core
  ferminet_net
)

set_target_properties(ferminet_cuda_net PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_net.cpp")
  add_executable(test_cuda_net tests/test_cuda_net.cpp)
  target_link_libraries(test_cuda_net PRIVATE ferminet_cuda_net)
  add_test(NAME test_cuda_net COMMAND test_cuda_net)
endif()
if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_nodusformer.cpp")
  add_executable(test_cuda_nodusformer tests/test_cuda_nodusformer.cpp)
  target_link_libraries(test_cuda_nodusformer PRIVATE ferminet_cuda_net)
  target_compile_definitions(test_cuda_nodusformer PRIVATE
    FERMINET_GOLDEN_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
  )
  add_test(NAME test_cuda_nodusformer COMMAND test_cuda_nodusformer)
  add_executable(test_cuda_nodusformer_dispatch tests/test_cuda_nodusformer_dispatch.cu)
  target_include_directories(test_cuda_nodusformer_dispatch PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(test_cuda_nodusformer_dispatch PRIVATE ferminet_cuda_core)
  add_test(NAME test_cuda_nodusformer_dispatch COMMAND test_cuda_nodusformer_dispatch)
endif()
if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_fir_nodusformer.cpp")
  add_executable(test_cuda_fir_nodusformer tests/test_cuda_fir_nodusformer.cpp)
  target_link_libraries(test_cuda_fir_nodusformer PRIVATE ferminet_cuda_net)
  target_compile_definitions(test_cuda_fir_nodusformer PRIVATE
    FERMINET_GOLDEN_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
  )
  add_test(NAME test_cuda_fir_nodusformer COMMAND test_cuda_fir_nodusformer)
endif()
