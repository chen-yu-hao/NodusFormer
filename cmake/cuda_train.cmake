# ------------------------------------------------------------------------------
# cmake/cuda_train.cmake: Phase 4C Unified GPU Trainer, CLI & Python Integration
# ------------------------------------------------------------------------------

add_library(ferminet_cuda_train STATIC
  src/cuda/comm.cu
  src/cuda/excited.cu
  src/cuda/trainer.cu
  src/cuda/trainer.cpp
)

target_include_directories(ferminet_cuda_train PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(ferminet_cuda_train PUBLIC
  ferminet_cuda_core
  ferminet_cuda_net
  ferminet_cuda_ham
  ferminet_cuda_opt
  ferminet_train
)

set_target_properties(ferminet_cuda_train PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)

if(TARGET ferminet_cli)
  target_link_libraries(ferminet_cli PRIVATE ferminet_cuda_train)
  target_compile_definitions(ferminet_cli PRIVATE FERMINET_HAS_CUDA_TRAIN=1)
endif()

if(TARGET ferminet_cpp_py)
  target_link_libraries(ferminet_cpp_py PRIVATE ferminet_cuda_train)
  target_compile_definitions(ferminet_cpp_py PRIVATE FERMINET_HAS_CUDA_TRAIN=1)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_train_e2e.cpp")
  add_executable(test_cuda_train_e2e tests/test_cuda_train_e2e.cpp)
  target_link_libraries(test_cuda_train_e2e PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_train_e2e COMMAND test_cuda_train_e2e)
  set_tests_properties(test_cuda_train_e2e PROPERTIES TIMEOUT 3600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_symmetry.cpp")
  add_executable(test_cuda_symmetry tests/test_cuda_symmetry.cpp)
  target_link_libraries(test_cuda_symmetry PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_symmetry COMMAND test_cuda_symmetry)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fde_cuda.cpp")
  add_executable(test_fde_cuda tests/test_fde_cuda.cpp)
  target_link_libraries(test_fde_cuda PRIVATE ferminet_cuda_train)
  add_test(NAME test_fde_cuda COMMAND test_fde_cuda)
  set_tests_properties(test_fde_cuda PROPERTIES TIMEOUT 900)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_excited.cpp")
  add_executable(test_cuda_excited tests/test_cuda_excited.cpp)
  target_link_libraries(test_cuda_excited PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_excited COMMAND test_cuda_excited)
  set_tests_properties(test_cuda_excited PROPERTIES TIMEOUT 1200)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_relativistic.cpp")
  add_executable(test_cuda_relativistic tests/test_cuda_relativistic.cpp)
  target_link_libraries(test_cuda_relativistic PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_relativistic COMMAND test_cuda_relativistic)
  set_tests_properties(test_cuda_relativistic PROPERTIES TIMEOUT 3600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_core_hole.cpp")
  add_executable(test_cuda_core_hole tests/test_cuda_core_hole.cpp)
  target_link_libraries(test_cuda_core_hole PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_core_hole COMMAND test_cuda_core_hole)
  set_tests_properties(test_cuda_core_hole PROPERTIES TIMEOUT 900)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_robust_spring.cpp")
  add_executable(test_cuda_robust_spring tests/test_cuda_robust_spring.cpp)
  target_link_libraries(test_cuda_robust_spring PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_robust_spring COMMAND test_cuda_robust_spring)
  set_tests_properties(test_cuda_robust_spring PROPERTIES TIMEOUT 600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_landscape_sampling.cpp")
  add_executable(test_cuda_landscape_sampling tests/test_cuda_landscape_sampling.cpp)
  target_link_libraries(test_cuda_landscape_sampling PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_landscape_sampling COMMAND test_cuda_landscape_sampling)
  set_tests_properties(test_cuda_landscape_sampling PROPERTIES TIMEOUT 300)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_second_order.cpp")
  add_executable(test_cuda_second_order tests/test_cuda_second_order.cpp)
  target_link_libraries(test_cuda_second_order PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_second_order COMMAND test_cuda_second_order)
  set_tests_properties(test_cuda_second_order PROPERTIES TIMEOUT 900)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_cross_track_optimizers.cpp")
  add_executable(test_cuda_cross_track_optimizers tests/test_cuda_cross_track_optimizers.cpp)
  target_link_libraries(test_cuda_cross_track_optimizers PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_cross_track_optimizers COMMAND test_cuda_cross_track_optimizers)
  set_tests_properties(test_cuda_cross_track_optimizers PROPERTIES TIMEOUT 600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_round2_optimizers.cpp")
  add_executable(test_cuda_round2_optimizers tests/test_cuda_round2_optimizers.cpp)
  target_link_libraries(test_cuda_round2_optimizers PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_round2_optimizers COMMAND test_cuda_round2_optimizers)
  set_tests_properties(test_cuda_round2_optimizers PROPERTIES TIMEOUT 600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_lifecycle_controller.cpp")
  add_executable(test_cuda_lifecycle_controller tests/test_cuda_lifecycle_controller.cpp)
  target_link_libraries(test_cuda_lifecycle_controller PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_lifecycle_controller COMMAND test_cuda_lifecycle_controller)
  set_tests_properties(test_cuda_lifecycle_controller PROPERTIES TIMEOUT 600)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_multi_gpu.cpp")
  add_executable(test_cuda_multi_gpu tests/test_cuda_multi_gpu.cpp)
  target_link_libraries(test_cuda_multi_gpu PRIVATE ferminet_cuda_train)
  add_test(NAME test_cuda_multi_gpu COMMAND test_cuda_multi_gpu)
  set_tests_properties(test_cuda_multi_gpu PROPERTIES TIMEOUT 600)
endif()

if(FERMINET_BUILD_TESTS AND TARGET ferminet_cpp_py)
  add_test(NAME test_cuda_lapnet_jaqmc COMMAND "${FERMINET_PYTHON_EXECUTABLE}"
           "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lapnet.py" F32 F64)
  set_tests_properties(test_cuda_lapnet_jaqmc PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")

  add_test(NAME test_cuda_walker_chunks COMMAND "${FERMINET_PYTHON_EXECUTABLE}"
           "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cuda_walker_chunks.py")
  set_tests_properties(test_cuda_walker_chunks PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python;OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_multi_gpu.py")
    add_test(NAME test_python_multi_gpu COMMAND "${FERMINET_PYTHON_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_multi_gpu.py")
    set_tests_properties(test_python_multi_gpu PROPERTIES
      ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python;OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1"
      TIMEOUT 300)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_core_hole_pyscf.py")
    execute_process(
      COMMAND "${FERMINET_PYTHON_EXECUTABLE}" -c "import pyscf"
      RESULT_VARIABLE _ferminet_has_pyscf
      OUTPUT_QUIET ERROR_QUIET
    )
    if(_ferminet_has_pyscf EQUAL 0)
      add_test(NAME test_core_hole_pyscf COMMAND "${FERMINET_PYTHON_EXECUTABLE}"
               "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_core_hole_pyscf.py")
      set_tests_properties(test_core_hole_pyscf PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python:${CMAKE_CURRENT_SOURCE_DIR}/python;OMP_NUM_THREADS=2;MKL_NUM_THREADS=1"
        TIMEOUT 600)
    endif()
  endif()
endif()
