cmake_minimum_required(VERSION 3.10)

project(a1_base_sdk LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(A1_BASE_SDK_IS_TOP_LEVEL ON)
else()
  set(A1_BASE_SDK_IS_TOP_LEVEL OFF)
endif()

option(A1_BASE_SDK_BUILD_TESTS "Build A1_Base SDK tests" ${A1_BASE_SDK_IS_TOP_LEVEL})
option(A1_BASE_SDK_BUILD_EXAMPLES "Build A1_Base SDK examples" ${A1_BASE_SDK_IS_TOP_LEVEL})
option(A1_BASE_SDK_BUILD_REALSENSE "Build optional RealSense examples" OFF)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../core ${CMAKE_CURRENT_BINARY_DIR}/a1_base_core)

add_library(a1_base_sdk
  src/sensor_snapshot.cpp
)

target_include_directories(a1_base_sdk
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(a1_base_sdk
  PUBLIC
    a1_base_core
)

if(A1_BASE_SDK_BUILD_TESTS)
  add_executable(a1_base_sdk_tests
    tests/sdk_tests.cpp
  )
  target_link_libraries(a1_base_sdk_tests PRIVATE a1_base_sdk)
  enable_testing()
  add_test(NAME a1_base_sdk_tests COMMAND a1_base_sdk_tests)
endif()

if(A1_BASE_SDK_BUILD_EXAMPLES)
  add_executable(sensor_snapshot_mock_demo
    examples/sensor_snapshot_mock_demo.cpp
  )
  target_link_libraries(sensor_snapshot_mock_demo PRIVATE a1_base_sdk)
endif()

if(A1_BASE_SDK_BUILD_REALSENSE)
  find_package(realsense2 REQUIRED)

  set(A1_BASE_REALSENSE_LIB realsense2)
  if(TARGET realsense2::realsense2)
    set(A1_BASE_REALSENSE_LIB realsense2::realsense2)
  elseif(TARGET realsense2)
    set(A1_BASE_REALSENSE_LIB realsense2)
  endif()

  add_executable(d435_depth_demo
    examples/d435_depth_demo.cpp
  )
  target_link_libraries(d435_depth_demo PRIVATE ${A1_BASE_REALSENSE_LIB})
  if(DEFINED realsense2_INCLUDE_DIR)
    target_include_directories(d435_depth_demo PRIVATE ${realsense2_INCLUDE_DIR})
  endif()

  add_executable(d435i_imu_demo
    examples/d435i_imu_demo.cpp
  )
  target_link_libraries(d435i_imu_demo PRIVATE ${A1_BASE_REALSENSE_LIB})
  if(DEFINED realsense2_INCLUDE_DIR)
    target_include_directories(d435i_imu_demo PRIVATE ${realsense2_INCLUDE_DIR})
  endif()
endif()
