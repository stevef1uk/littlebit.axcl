cmake_minimum_required(VERSION 3.20)
project(littlebit_moe_four_worker LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "This standalone experiment supports Linux only")
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
  message(FATAL_ERROR "This experiment requires GCC or Clang")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(REPOSITORY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(Threads REQUIRED)

add_library(moe_experiment STATIC
  experiment.cpp
  "${REPOSITORY_ROOT}/common/distributed/moe_routing.cpp"
  "${REPOSITORY_ROOT}/common/distributed/socket.cpp"
)
target_include_directories(moe_experiment PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${REPOSITORY_ROOT}"
)
target_link_libraries(moe_experiment PUBLIC Threads::Threads)
target_compile_options(moe_experiment PRIVATE -fno-fast-math -ffp-contract=off)
set_target_properties(moe_experiment PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(moe_persistent_math SHARED persistent_math.cpp)
target_link_libraries(moe_persistent_math PRIVATE moe_experiment)
target_compile_options(moe_persistent_math PRIVATE -fno-fast-math -ffp-contract=off)

add_executable(moe_four_worker main.cpp)
target_link_libraries(moe_four_worker PRIVATE moe_experiment)

add_executable(moe_four_worker_tests tests.cpp)
target_link_libraries(moe_four_worker_tests PRIVATE moe_experiment)
target_compile_options(moe_four_worker_tests PRIVATE -fno-fast-math -ffp-contract=off)

add_executable(moe_persistent_math_tests persistent_math_tests.cpp)
target_link_libraries(moe_persistent_math_tests PRIVATE moe_persistent_math)
target_compile_options(moe_persistent_math_tests PRIVATE -fno-fast-math -ffp-contract=off)

add_executable(moe_tensor_demo tensor_demo.cpp)
target_link_libraries(moe_tensor_demo PRIVATE moe_experiment)

add_executable(moe_checkpoint_demo checkpoint_demo.cpp)
target_link_libraries(moe_checkpoint_demo PRIVATE moe_experiment)

enable_testing()
add_test(NAME moe_four_worker_tests COMMAND moe_four_worker_tests)
set_tests_properties(moe_four_worker_tests PROPERTIES TIMEOUT 30)
add_test(NAME moe_persistent_math_tests COMMAND moe_persistent_math_tests)
set_tests_properties(moe_persistent_math_tests PROPERTIES TIMEOUT 30)
