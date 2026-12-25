# ------------------------------------------------------------------------------
# ferminet_opt: Optimizers, Training Config, Checkpointing & Statistics Module
# ------------------------------------------------------------------------------
add_library(ferminet_opt STATIC
  src/opt/schedules.cpp
  src/opt/preconditioners.cpp
  src/opt/gram.cpp
  src/opt/rnc.cpp
  src/opt/kfac.cpp
  src/opt/optimizers.cpp
  src/opt/config.cpp
  src/opt/lifecycle_controller.cpp
  src/opt/stats.cpp
  src/opt/checkpoint.cpp
)

target_link_libraries(ferminet_opt PUBLIC ferminet_core)
set_target_properties(ferminet_opt PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_opt.cpp")
  add_executable(test_opt tests/test_opt.cpp)
  target_link_libraries(test_opt PRIVATE ferminet_opt)
  target_compile_definitions(test_opt PRIVATE
    FERMINET_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/data"
  )
  add_test(NAME test_opt COMMAND test_opt)
endif()

if(FERMINET_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lifecycle_controller.cpp")
  add_executable(test_lifecycle_controller tests/test_lifecycle_controller.cpp)
  target_link_libraries(test_lifecycle_controller PRIVATE ferminet_opt)
  add_test(NAME test_lifecycle_controller COMMAND test_lifecycle_controller)
endif()
