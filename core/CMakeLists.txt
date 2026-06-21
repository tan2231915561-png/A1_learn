cmake_minimum_required(VERSION 3.10)

project(a1_base_core LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(A1_BASE_IS_TOP_LEVEL ON)
else()
  set(A1_BASE_IS_TOP_LEVEL OFF)
endif()

option(A1_BASE_BUILD_TESTS "Build A1_Base core tests" ${A1_BASE_IS_TOP_LEVEL})
option(A1_BASE_BUILD_EXAMPLES "Build A1_Base core examples" ${A1_BASE_IS_TOP_LEVEL})

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(a1_base_core
  src/command.cpp
  src/kinematics.cpp
  src/trajectory.cpp
  src/safety.cpp
)

target_include_directories(a1_base_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(A1_BASE_BUILD_TESTS)
  add_executable(a1_base_core_tests
    tests/core_tests.cpp
  )

  target_link_libraries(a1_base_core_tests
    PRIVATE
      a1_base_core
  )

  enable_testing()
  add_test(NAME a1_base_core_tests COMMAND a1_base_core_tests)
endif()

if(A1_BASE_BUILD_EXAMPLES)
  add_executable(offline_fk_ik
    examples/offline_fk_ik.cpp
  )

  target_link_libraries(offline_fk_ik
    PRIVATE
      a1_base_core
  )

  add_executable(offline_ik_stand_plan
    examples/offline_ik_stand_plan.cpp
  )

  target_link_libraries(offline_ik_stand_plan
    PRIVATE
      a1_base_core
  )

  add_executable(offline_height_sine_damping_plan
    examples/offline_height_sine_damping_plan.cpp
  )

  target_link_libraries(offline_height_sine_damping_plan
    PRIVATE
      a1_base_core
  )
endif()
