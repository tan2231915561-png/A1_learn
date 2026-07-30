cmake_minimum_required(VERSION 3.5)

project(a1_base_unitree_sdk_rl LANGUAGES C CXX)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(JSONC QUIET json-c)
endif()
if(NOT TARGET PkgConfig::JSONC)
  message(STATUS "json-c not found; targets that include json-c must not be built")
  add_library(PkgConfig::JSONC INTERFACE IMPORTED)
  if(JSONC_FOUND)
    set_target_properties(PkgConfig::JSONC PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${JSONC_INCLUDE_DIRS}"
      INTERFACE_LINK_LIBRARIES "${JSONC_LIBRARIES}"
    )
  endif()
endif()

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(A1_BASE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "A1_Base root")
set(UNITREE_LEGGED_SDK_ROOT "/home/cb/A1/third_party/unitree_legged_sdk" CACHE PATH "Unitree legged SDK root")
set(UNITREE_LCM_ROOT "/home/cb/A1/third_party/lcm-local" CACHE PATH "LCM runtime used by the Unitree SDK")
set(GOGO_A1_POLICY_MODEL_DIR "${A1_BASE_ROOT}/src_manifest/gogo_a1_policy_model_5625" CACHE PATH "Exported Gogo A1 policy model")
set(DREAMWAQ_A1_POLICY_MODEL_DIR "" CACHE PATH "Generated DreamWaQ A1 C model directory")
set(DREAMWAQ_A1_POLICY_SOURCE_DIR "" CACHE PATH "DreamWaQ deployment source directory")

find_library(UNITREE_LCM_LIBRARY
  NAMES lcm
  PATHS
    "${UNITREE_LCM_ROOT}"
    "${UNITREE_LCM_ROOT}/build"
    "${UNITREE_LCM_ROOT}/build/lcm"
  PATH_SUFFIXES lib lcm
  NO_DEFAULT_PATH
)
if(NOT UNITREE_LCM_LIBRARY)
  message(FATAL_ERROR
    "liblcm is required; set UNITREE_LCM_ROOT to the LCM install or build root")
endif()

find_library(UNITREE_LEGGED_SDK_LIBRARY
  NAMES unitree_legged_sdk_amd64 unitree_legged_sdk
  PATHS "${UNITREE_LEGGED_SDK_ROOT}"
  PATH_SUFFIXES lib
  NO_DEFAULT_PATH
)
if(NOT UNITREE_LEGGED_SDK_LIBRARY)
  message(FATAL_ERROR
    "Unitree legged SDK library is required; set UNITREE_LEGGED_SDK_ROOT")
endif()

get_filename_component(UNITREE_LEGGED_SDK_LIBRARY_DIR
  "${UNITREE_LEGGED_SDK_LIBRARY}" DIRECTORY)
get_filename_component(UNITREE_LCM_LIBRARY_DIR
  "${UNITREE_LCM_LIBRARY}" DIRECTORY)

if(NOT TARGET a1_base_core)
  add_subdirectory(
    "${A1_BASE_ROOT}/core"
    "${CMAKE_CURRENT_BINARY_DIR}/a1_base_core"
  )
endif()

add_library(a1_pace_collection_io
  a1_pace_collection_io.cpp
)

add_library(a1_pace_collect_support
  a1_pace_collect_support.cpp
)

target_include_directories(a1_pace_collect_support
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(a1_pace_collect_support
  PUBLIC
    a1_base_core
)

target_include_directories(a1_pace_collection_io
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(a1_pace_collection_io
  PUBLIC
    a1_base_core
  PRIVATE
    PkgConfig::JSONC
)

add_executable(a1_pace_collect_real
  a1_pace_collect_real.cpp
)

add_executable(a1_joint_chirp_collect_real
  a1_joint_chirp_collect_real.cpp
)

target_include_directories(a1_pace_collect_real
  PRIVATE
    "${UNITREE_LEGGED_SDK_ROOT}/include"
)

target_include_directories(a1_joint_chirp_collect_real
  PRIVATE
    "${UNITREE_LEGGED_SDK_ROOT}/include"
)

target_link_libraries(a1_pace_collect_real
  PRIVATE
    a1_pace_collection_io
    a1_pace_collect_support
    a1_unitree_lowlevel_common
    "${UNITREE_LEGGED_SDK_LIBRARY}"
    "${UNITREE_LCM_LIBRARY}"
    pthread
)

target_link_libraries(a1_joint_chirp_collect_real
  PRIVATE
    a1_unitree_lowlevel_common
    "${UNITREE_LEGGED_SDK_LIBRARY}"
    "${UNITREE_LCM_LIBRARY}"
    pthread
)

set_target_properties(a1_pace_collect_real PROPERTIES
  BUILD_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
  INSTALL_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
)

set_target_properties(a1_joint_chirp_collect_real PROPERTIES
  BUILD_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
  INSTALL_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
)

add_library(gogo_a1_policy_fp32
  gogo_policy_fp32.c
  "${GOGO_A1_POLICY_MODEL_DIR}/a1_policy_model_fp32.c"
)

add_library(a1_unitree_lowstate_wire
  a1_unitree_lowstate_wire.cpp
)

target_include_directories(a1_unitree_lowstate_wire
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_library(a1_unitree_lowstate
  a1_unitree_lowstate.cpp
)

target_include_directories(a1_unitree_lowstate
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${UNITREE_LEGGED_SDK_ROOT}/include"
)

target_link_libraries(a1_unitree_lowstate
  PUBLIC
    a1_base_core
)

add_library(a1_unitree_lowlevel_common
  a1_unitree_lowlevel_common.cpp
)

target_include_directories(a1_unitree_lowlevel_common
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${UNITREE_LEGGED_SDK_ROOT}/include"
)

target_link_libraries(a1_unitree_lowlevel_common
  PUBLIC
    a1_unitree_lowstate
)

target_include_directories(gogo_a1_policy_fp32
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${GOGO_A1_POLICY_MODEL_DIR}"
)

add_executable(a1_rl_policy_real
  a1_rl_policy_real.cpp
)

add_executable(a1_pace_observe
  a1_pace_observe.cpp
)

target_link_libraries(a1_pace_observe
  PRIVATE
    a1_unitree_lowstate_wire
    pthread
    PkgConfig::JSONC
)

target_include_directories(a1_rl_policy_real
  PRIVATE
    "${UNITREE_LEGGED_SDK_ROOT}/include"
)

target_link_libraries(a1_rl_policy_real
  PRIVATE
    a1_unitree_lowlevel_common
    gogo_a1_policy_fp32
    "${UNITREE_LEGGED_SDK_LIBRARY}"
    "${UNITREE_LCM_LIBRARY}"
    pthread
)

set_target_properties(a1_rl_policy_real PROPERTIES
  BUILD_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
  INSTALL_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
)

if(DREAMWAQ_A1_POLICY_MODEL_DIR AND DREAMWAQ_A1_POLICY_SOURCE_DIR)
  add_executable(a1_dreamwaq_policy_real
    a1_rl_policy_real.cpp
    a1_dreamwaq_unitree_support.cpp
    "${DREAMWAQ_A1_POLICY_SOURCE_DIR}/dreamwaq_policy_fp32.c"
    "${DREAMWAQ_A1_POLICY_MODEL_DIR}/dreamwaq_policy_weights.c"
  )
  target_compile_definitions(a1_dreamwaq_policy_real PRIVATE A1_DREAMWAQ_POLICY=1)
  if(EXISTS "${UNITREE_LEGGED_SDK_ROOT}/include/unitree_legged_sdk/control.h")
    target_compile_definitions(a1_dreamwaq_policy_real PRIVATE A1_UNITREE_HAS_CONTROL=1)
  endif()
  target_include_directories(a1_dreamwaq_policy_real PRIVATE
    "${UNITREE_LEGGED_SDK_ROOT}/include"
    "${DREAMWAQ_A1_POLICY_MODEL_DIR}"
  )
  target_link_libraries(a1_dreamwaq_policy_real PRIVATE
    "${UNITREE_LEGGED_SDK_LIBRARY}"
    "${UNITREE_LCM_LIBRARY}"
    pthread m
  )
  set_target_properties(a1_dreamwaq_policy_real PROPERTIES
    BUILD_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
    INSTALL_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
  )
endif()

add_executable(policy_offline_check
  policy_offline_check.cpp
)

target_link_libraries(policy_offline_check
  PRIVATE
    gogo_a1_policy_fp32
)

add_executable(pace_collector_offline_check
  pace_collector_offline_check.cpp
)

target_link_libraries(pace_collector_offline_check
  PRIVATE
    a1_base_core
)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_a1_pace_collect_support
    test_a1_pace_collect_support.cpp
  )
  target_link_libraries(test_a1_pace_collect_support
    PRIVATE
      a1_pace_collect_support
  )
  add_test(
    NAME a1_pace_collect_support
    COMMAND test_a1_pace_collect_support
  )
  set_tests_properties(
    a1_pace_collect_support
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_pace_collect_support"
  )

  add_executable(test_a1_pace_collection_io
    test_a1_pace_collection_io.cpp
  )
  target_link_libraries(test_a1_pace_collection_io
    PRIVATE
      a1_pace_collection_io
      PkgConfig::JSONC
  )
  add_test(
    NAME a1_pace_collection_io
    COMMAND test_a1_pace_collection_io
  )
  set_tests_properties(
    a1_pace_collection_io
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_pace_collection_io"
  )

  add_executable(a1_pace_observer_loopback_sender
    a1_pace_observer_loopback_sender.cpp
  )
  target_include_directories(a1_pace_observer_loopback_sender
    PRIVATE
      "${UNITREE_LEGGED_SDK_ROOT}/include"
  )
  target_link_libraries(a1_pace_observer_loopback_sender
    PRIVATE
      a1_unitree_lowstate_wire
      "${UNITREE_LEGGED_SDK_LIBRARY}"
      "${UNITREE_LCM_LIBRARY}"
      pthread
  )
  set_target_properties(a1_pace_observer_loopback_sender PROPERTIES
    BUILD_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
  )

  add_executable(test_a1_unitree_lowstate_wire
    test_a1_unitree_lowstate_wire.cpp
  )
  target_include_directories(test_a1_unitree_lowstate_wire
    PRIVATE
      "${UNITREE_LEGGED_SDK_ROOT}/include"
  )
  target_link_libraries(test_a1_unitree_lowstate_wire
    PRIVATE
      a1_unitree_lowstate_wire
      "${UNITREE_LEGGED_SDK_LIBRARY}"
      "${UNITREE_LCM_LIBRARY}"
  )
  set_target_properties(test_a1_unitree_lowstate_wire PROPERTIES
    BUILD_RPATH "${UNITREE_LEGGED_SDK_LIBRARY_DIR};${UNITREE_LCM_LIBRARY_DIR}"
  )

  add_executable(test_a1_unitree_lowlevel_common
    test_a1_unitree_lowlevel_common.cpp
  )
  target_link_libraries(test_a1_unitree_lowlevel_common
    PRIVATE
      a1_unitree_lowlevel_common
  )
  add_test(
    NAME a1_unitree_lowlevel_common
    COMMAND test_a1_unitree_lowlevel_common
  )
  set_tests_properties(
    a1_unitree_lowlevel_common
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_unitree_lowlevel_common"
  )
  add_test(
    NAME a1_unitree_lowstate_wire
    COMMAND test_a1_unitree_lowstate_wire
  )
  set_tests_properties(
    a1_unitree_lowstate_wire
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_unitree_lowstate_wire"
  )

  find_program(A1_BASE_PYTHON3_EXECUTABLE python3)
  if(NOT A1_BASE_PYTHON3_EXECUTABLE)
    message(FATAL_ERROR "python3 is required for policy CLI tests")
  endif()
  add_test(
    NAME a1_pace_collect_cli
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_a1_pace_collect_cli.py
            $<TARGET_FILE:a1_pace_collect_real>
            ${CMAKE_CURRENT_SOURCE_DIR}/a1_pace_collect_real.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/verify_a1_pace_collect_simulation.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/28_a1_pace_collector_dryrun.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/29_a1_pace_collector_execute.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/30_a1_pace_finalize_trial.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/21_build_unitree_sdk_rl.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/03_check_real_ownership.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/a1_pace_ownership_watchdog.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/build_a1_pace_real_provenance.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../docs/superpowers/plans/2026-07-19-a1-pace-motor-collection.md
  )
  set_tests_properties(
    a1_pace_collect_cli
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_pace_collect_cli"
  )
  add_test(
    NAME a1_joint_chirp_collect_cli
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_a1_joint_chirp_collect_cli.py
            $<TARGET_FILE:a1_joint_chirp_collect_real>
            ${CMAKE_CURRENT_SOURCE_DIR}/a1_joint_chirp_collect_real.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/21_build_unitree_sdk_rl.sh
  )
  set_tests_properties(
    a1_joint_chirp_collect_cli
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_joint_chirp_collect_cli"
  )
  add_test(
    NAME a1_pace_ownership_watchdog
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/test_a1_pace_ownership_watchdog.py
  )
  set_tests_properties(
    a1_pace_ownership_watchdog
    PROPERTIES
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
  )
  add_test(
    NAME a1_pace_real_provenance
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            -m unittest
            tools.test_build_a1_pace_real_provenance
            -v
  )
  set_tests_properties(
    a1_pace_real_provenance
    PROPERTIES
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
      ENVIRONMENT "A1_PACE_COLLECT_BINARY=$<TARGET_FILE:a1_pace_collect_real>;A1_PACE_PROVENANCE_REQUIRED=1"
  )
  add_test(
    NAME a1_rl_policy_cli
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_a1_rl_policy_cli.py
            $<TARGET_FILE:a1_rl_policy_real>
            $<TARGET_FILE:policy_offline_check>
  )
  set_tests_properties(
    a1_rl_policy_cli
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_rl_policy_cli"
  )

  add_test(
    NAME a1_pace_observer_contract
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_a1_pace_observer_contract.py
            ${CMAKE_CURRENT_SOURCE_DIR}/a1_pace_observe.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt
            $<TARGET_FILE:a1_pace_observe>
  )
  set_tests_properties(
    a1_pace_observer_contract
    PROPERTIES PASS_REGULAR_EXPRESSION "PASS a1_pace_observer_contract"
  )

  add_test(
    NAME pace_collector_offline_check
    COMMAND pace_collector_offline_check --stress-seconds 30
  )
  set_tests_properties(
    pace_collector_offline_check
    PROPERTIES
      PASS_REGULAR_EXPRESSION
        "\"status\":\"PASS\".*\"virtual_cycles\":15000.*\"fit_rows\":10000.*\"collector_complete\":true.*\"trial_valid\":true.*\"fault_scenarios\":17.*\"full_telemetry_rows\":15000.*\"post_arm_allocations\":0.*\"fake_sink_transactions\":15052.*\"fake_sink_send_calls\":14035.*\"fake_sink_safety_send_calls\":1.*\"external_io_calls\":0"
  )

  find_program(A1_BASE_BASH_EXECUTABLE bash)
  find_program(A1_BASE_LDD_EXECUTABLE ldd)
  find_program(A1_BASE_READELF_EXECUTABLE readelf)
  find_program(A1_BASE_NM_EXECUTABLE nm)
  find_program(A1_BASE_STRACE_EXECUTABLE strace)
  if(NOT A1_BASE_PYTHON3_EXECUTABLE OR NOT A1_BASE_BASH_EXECUTABLE OR
     NOT A1_BASE_LDD_EXECUTABLE OR NOT A1_BASE_READELF_EXECUTABLE OR
     NOT A1_BASE_NM_EXECUTABLE OR NOT A1_BASE_STRACE_EXECUTABLE)
    message(FATAL_ERROR
      "python3, bash, ldd, readelf, nm, and strace are required for offline isolation tests")
  endif()
  add_test(
    NAME a1_pace_collect_simulation_isolation
    COMMAND ${A1_BASE_BASH_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/verify_a1_pace_collect_simulation.sh
            $<TARGET_FILE:a1_pace_collect_real>
  )
  set_tests_properties(
    a1_pace_collect_simulation_isolation
    PROPERTIES PASS_REGULAR_EXPRESSION
      "PASS a1_pace_collect_simulation_isolation"
  )
  add_test(
    NAME a1_pace_observer_loopback
    COMMAND ${A1_BASE_BASH_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/verify_a1_pace_observer_loopback.sh
            $<TARGET_FILE:a1_pace_observe>
            $<TARGET_FILE:a1_pace_observer_loopback_sender>
  )
  add_test(
    NAME pace_collector_offline_contract
    COMMAND ${A1_BASE_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_pace_collector_offline_check_contract.py
  )
  add_test(
    NAME pace_collector_offline_isolation
    COMMAND ${A1_BASE_BASH_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/verify_pace_collector_offline_isolation.sh
            $<TARGET_FILE:pace_collector_offline_check>
  )
  set_tests_properties(
    pace_collector_offline_isolation
    PROPERTIES PASS_REGULAR_EXPRESSION
      "pace_collector_offline_isolation passed"
  )
endif()
