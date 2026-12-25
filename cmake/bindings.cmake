# ------------------------------------------------------------------------------
# Phase 3 integration: ferminet_train (Trainer), ferminet_cli, test_train_e2e,
# and the `ferminet_cpp` pybind11 Python extension.
# Included last by CMakeLists.txt, after ferminet_{net,ham,vmc,opt} are defined.
# ------------------------------------------------------------------------------

add_library(ferminet_train STATIC src/train/trainer.cpp)
target_include_directories(ferminet_train PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ferminet_train PUBLIC ferminet_net ferminet_ham ferminet_vmc ferminet_opt)
set_target_properties(ferminet_train PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(ferminet_cli src/cli/main.cpp)
target_link_libraries(ferminet_cli PRIVATE ferminet_train)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_train_e2e.cpp")
  add_executable(test_train_e2e tests/test_train_e2e.cpp)
  target_link_libraries(test_train_e2e PRIVATE ferminet_train)
  add_test(NAME test_train_e2e COMMAND test_train_e2e)
  set_tests_properties(test_train_e2e PROPERTIES TIMEOUT 3600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_symmetry.cpp")
  add_executable(test_symmetry tests/test_symmetry.cpp)
  target_link_libraries(test_symmetry PRIVATE ferminet_train)
  add_test(NAME test_symmetry COMMAND test_symmetry)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_relativistic.cpp")
  add_executable(test_relativistic tests/test_relativistic.cpp)
  target_link_libraries(test_relativistic PRIVATE ferminet_train)
  add_test(NAME test_relativistic COMMAND test_relativistic)
  set_tests_properties(test_relativistic PROPERTIES TIMEOUT 1800)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_core_hole.cpp")
  add_executable(test_core_hole tests/test_core_hole.cpp)
  target_link_libraries(test_core_hole PRIVATE ferminet_train)
  add_test(NAME test_core_hole COMMAND test_core_hole)
  set_tests_properties(test_core_hole PROPERTIES TIMEOUT 600)
endif()

# ------------------------------------------------------------------------------
# pybind11 extension (Python3 + pybind11 CONFIG)
# ------------------------------------------------------------------------------
option(FERMINET_BUILD_PYTHON "Build the ferminet_cpp pybind11 Python extension" ON)

if(FERMINET_BUILD_PYTHON)
  if(DEFINED FERMINET_PYTHON_EXECUTABLE AND NOT DEFINED Python3_EXECUTABLE)
    set(Python3_EXECUTABLE "${FERMINET_PYTHON_EXECUTABLE}" CACHE FILEPATH "Python3 executable")
  endif()
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  set(FERMINET_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")

  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
      OUTPUT_VARIABLE _pybind11_cmakedir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _pybind11_rc
      ERROR_QUIET
    )
    if(_pybind11_rc EQUAL 0 AND EXISTS "${_pybind11_cmakedir}")
      list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmakedir}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)
  endif()

  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import numpy as np; print(int(str(np.__version__).split('.')[0]))"
    OUTPUT_VARIABLE _np_major OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_np_major GREATER_EQUAL 2 AND pybind11_VERSION VERSION_LESS 2.12)
    message(FATAL_ERROR
      "NumPy ${_np_major}.x requires pybind11 >= 2.12 (found ${pybind11_VERSION}). "
      "Install a compatible pybind11 (`${Python3_EXECUTABLE} -m pip install 'pybind11>=2.12'`) "
      "or pass -Dpybind11_DIR=/path/to/pybind11/cmake.")
  endif()

  message(STATUS "pybind11 extension: python=${Python3_EXECUTABLE} pybind11=${pybind11_VERSION} (${pybind11_DIR})")
  pybind11_add_module(ferminet_cpp_py MODULE
    src/bindings/pybind_module.cpp
    src/bindings/bind_system_config.cpp
    src/bindings/bind_wavefunctions.cpp
    src/bindings/bind_hamiltonian_fde.cpp
    src/bindings/bind_excited_relativistic.cpp
    src/bindings/bind_opt_train_cpu.cpp
    src/bindings/bind_cuda_wf.cpp
    src/bindings/bind_cuda_ham_opt.cpp
    src/bindings/bind_cuda_trainer.cpp
  )
  target_link_libraries(ferminet_cpp_py PRIVATE ferminet_train)
  set_target_properties(ferminet_cpp_py PROPERTIES
    OUTPUT_NAME "ferminet_cpp"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
    INSTALL_RPATH_USE_LINK_PATH ON)
  install(TARGETS ferminet_cpp_py LIBRARY DESTINATION .)

  if(FERMINET_BUILD_TESTS)
    add_test(NAME test_lapnet_jaqmc COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lapnet.py")
    set_tests_properties(test_lapnet_jaqmc PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
    add_test(NAME test_python_import
      COMMAND "${Python3_EXECUTABLE}" -c
              "import ferminet_cpp as f; c=f.FermiNetConfig.preset('he'); print('ferminet_cpp OK', f.max_threads(), c.batch_size)")
    set_tests_properties(test_python_import PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
  endif()
endif()
