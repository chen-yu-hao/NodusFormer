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
# pybind11 extension (header-only pybind11 + target Python's headers)
# ------------------------------------------------------------------------------
option(FERMINET_BUILD_PYTHON "Build the ferminet_cpp pybind11 Python extension" ON)
if(NOT DEFINED FERMINET_PYTHON_EXECUTABLE)
  if(EXISTS "/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3")
    set(_default_py3 "/home/lyl/anaconda3/envs/ferminet-gpu/bin/python3")
  else()
    find_program(_default_py3 NAMES python3 python PATHS "$ENV{CONDA_PREFIX}/bin")
  endif()
  set(FERMINET_PYTHON_EXECUTABLE "${_default_py3}"
      CACHE FILEPATH "Python interpreter whose ABI the extension targets")
endif()

if(FERMINET_BUILD_PYTHON AND FERMINET_PYTHON_EXECUTABLE AND EXISTS "${FERMINET_PYTHON_EXECUTABLE}")
  execute_process(
    COMMAND "${FERMINET_PYTHON_EXECUTABLE}" -c
            "import sysconfig;print(sysconfig.get_paths()['include']);print(sysconfig.get_config_var('EXT_SUFFIX'))"
    OUTPUT_VARIABLE _py_info OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _py_rc)
  execute_process(
    COMMAND "${FERMINET_PYTHON_EXECUTABLE}" -c "import pybind11;print(pybind11.get_include())"
    OUTPUT_VARIABLE _py_pb11_inc OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  find_path(FERMINET_PYBIND11_DIR NAMES pybind11/pybind11.h
    PATHS "${_py_pb11_inc}"
          "$ENV{CONDA_PREFIX}/include"
          "/home/lyl/anaconda3/pkgs/pybind11-global-2.13.6-pyh217bc35_3/include"
          "${FERMINET_PYBIND11_INCLUDE_DIR}"
          "/usr/include"
          "/usr/local/include"
    NO_DEFAULT_PATH)
  if(_py_rc EQUAL 0 AND FERMINET_PYBIND11_DIR)
    string(REPLACE "\n" ";" _py_info "${_py_info}")
    list(GET _py_info 0 _py_inc)
    list(GET _py_info 1 _py_suffix)
    execute_process(
      COMMAND "${FERMINET_PYTHON_EXECUTABLE}" -c
              "import numpy as np; print(int(str(np.__version__).split('.')[0]))"
      OUTPUT_VARIABLE _np_major OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_np_major GREATER_EQUAL 2 AND EXISTS "${FERMINET_PYBIND11_DIR}/pybind11/detail/common.h")
      file(READ "${FERMINET_PYBIND11_DIR}/pybind11/detail/common.h" _pb11_common)
      string(REGEX MATCH "#define PYBIND11_VERSION_MAJOR ([0-9]+)" _ "${_pb11_common}")
      set(_pb_maj "${CMAKE_MATCH_1}")
      string(REGEX MATCH "#define PYBIND11_VERSION_MINOR ([0-9]+)" _ "${_pb11_common}")
      set(_pb_min "${CMAKE_MATCH_1}")
      if(_pb_maj EQUAL 2 AND _pb_min LESS 12)
        message(FATAL_ERROR
          "NumPy ${_np_major}.x requires pybind11 >= 2.12 (found ${_pb_maj}.${_pb_min} in ${FERMINET_PYBIND11_DIR}). "
          "Install a compatible pybind11 in Python (`${FERMINET_PYTHON_EXECUTABLE} -m pip install 'pybind11>=2.12'`) "
          "or pass -DFERMINET_PYBIND11_DIR=/path/to/pybind11/include.")
      endif()
    endif()
    message(STATUS "pybind11 extension: python=${FERMINET_PYTHON_EXECUTABLE} include=${_py_inc} pybind11=${FERMINET_PYBIND11_DIR} suffix=${_py_suffix}")
    add_library(ferminet_cpp_py MODULE src/bindings/pybind_module.cpp)
    target_include_directories(ferminet_cpp_py SYSTEM PRIVATE "${FERMINET_PYBIND11_DIR}" "${_py_inc}")
    target_link_libraries(ferminet_cpp_py PRIVATE ferminet_train)
    target_compile_options(ferminet_cpp_py PRIVATE -fvisibility=hidden)
    set_target_properties(ferminet_cpp_py PROPERTIES
      OUTPUT_NAME "ferminet_cpp" PREFIX "" SUFFIX "${_py_suffix}"
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
    if(FERMINET_BUILD_TESTS)
      add_test(NAME test_lapnet_jaqmc COMMAND "${FERMINET_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lapnet.py")
      set_tests_properties(test_lapnet_jaqmc PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
      add_test(NAME test_python_import
        COMMAND "${FERMINET_PYTHON_EXECUTABLE}" -c
                "import ferminet_cpp as f; c=f.FermiNetConfig.preset('he'); print('ferminet_cpp OK', f.max_threads(), c.batch_size)")
      set_tests_properties(test_python_import PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
    endif()
  else()
    message(WARNING "pybind11 headers or Python not found; skipping ferminet_cpp Python extension")
  endif()
endif()
