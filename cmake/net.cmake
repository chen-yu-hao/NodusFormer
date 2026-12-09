# ------------------------------------------------------------------------------
# ferminet_net library (FermiNet, Psiformer, Envelopes, Jastrow, PBC, Symmetry)
# ------------------------------------------------------------------------------
add_library(ferminet_net STATIC
  src/net/features.cpp
  src/net/jastrow.cpp
  src/net/envelopes.cpp
  src/net/orbital_det.cpp
  src/net/ferminet.cpp
  src/net/nodusformer.cpp
  src/net/fir_nodusformer.cpp
  src/net/lapnet.cpp
  src/net/psiformer.cpp
  src/net/spinor.cpp
  src/net/symmetry.cpp
)

target_link_libraries(ferminet_net PUBLIC
  ferminet_core
)

set_target_properties(ferminet_net PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(FERMINET_BUILD_TESTS)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_net.cpp")
    add_executable(test_net tests/test_net.cpp)
    target_link_libraries(test_net PRIVATE ferminet_net)
    target_compile_definitions(test_net PRIVATE
      FERMINET_GOLDEN_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
    )
    add_test(NAME test_net COMMAND test_net)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nodusformer.cpp")
    add_executable(test_nodusformer tests/test_nodusformer.cpp)
    target_link_libraries(test_nodusformer PRIVATE ferminet_net ferminet_ham)
    target_compile_definitions(test_nodusformer PRIVATE
      FERMINET_GOLDEN_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
    )
    add_test(NAME test_nodusformer COMMAND test_nodusformer)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fir_nodusformer.cpp")
    add_executable(test_fir_nodusformer tests/test_fir_nodusformer.cpp)
    target_link_libraries(test_fir_nodusformer PRIVATE ferminet_net)
    target_compile_definitions(test_fir_nodusformer PRIVATE
      FERMINET_GOLDEN_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
    )
    add_test(NAME test_fir_nodusformer COMMAND test_fir_nodusformer)
  endif()
endif()
