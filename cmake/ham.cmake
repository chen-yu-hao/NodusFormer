# ferminet_ham: Hamiltonian, PBC Ewald, ECP, Pseudo-Hamiltonian, GenECP, GTO/SCF, Observables & 1-RDM
add_library(ferminet_ham STATIC
  src/ham/elements.cpp
  src/ham/gto.cpp
  src/ham/scf.cpp
  src/ham/hf.cpp
  src/ham/ewald.cpp
  src/ham/ecp.cpp
  src/ham/pseudo_hamiltonian.cpp
  src/ham/gen_ecp.cpp
  src/ham/fde.cpp
  src/ham/core_hole.cpp
  src/ham/relativistic.cpp
  src/ham/hamiltonian.cpp
  src/ham/observables.cpp
  src/ham/density.cpp
  src/ham/ph_tables_data.cpp
  src/ham/ecp_tables_data.cpp
)

target_include_directories(ferminet_ham PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(ferminet_ham PUBLIC ferminet_core)
set_target_properties(ferminet_ham PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ham.cpp")
  add_executable(test_ham tests/test_ham.cpp)
  target_link_libraries(test_ham PRIVATE ferminet_ham)
  target_compile_definitions(test_ham PRIVATE
    FERMINET_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
  )
  add_test(NAME test_ham COMMAND test_ham)
endif()
