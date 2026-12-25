# ------------------------------------------------------------------------------
# ferminet_vmc library (Samplers, VMC/WQMC/Overlap Losses, Pretrainer & Anchors)
# Decoupled from ferminet_net and ferminet_ham via Wavefunction & energy/orbital
# callbacks — links ONLY ferminet_core!
# ------------------------------------------------------------------------------

add_library(ferminet_vmc STATIC
  src/vmc/samplers.cpp
  src/vmc/loss.cpp
  src/vmc/pretrain.cpp
  src/vmc/anchors.cpp
  src/vmc/anchors_dpp.cpp
)

target_include_directories(ferminet_vmc PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(ferminet_vmc PUBLIC
  ferminet_core
)

set_target_properties(ferminet_vmc PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vmc.cpp")
  add_executable(test_vmc tests/test_vmc.cpp)
  target_link_libraries(test_vmc PRIVATE ferminet_vmc)
  add_test(NAME test_vmc COMMAND test_vmc)
endif()
