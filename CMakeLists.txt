cmake_minimum_required(VERSION 3.20)
project(littlebit_axcl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

option(LITTLEBIT_BUILD_AXCL "Build the existing AXCL worker (requires AXCL SDK)" OFF)
option(LITTLEBIT_FORCE_SCALAR "Force scalar CPU kernels (disable SIMD paths)" OFF)
option(LITTLEBIT_EXPERIMENTAL_BATCH "Use isolated CPU batch prototype" OFF)
option(LITTLEBIT_HYBRID_INT4 "Use exact-parity Hybrid INT4 NEON multi-token kernel (-ffp-contract=off)" OFF)
set(LITTLEBIT_CPU_TUNE "cortex-a76" CACHE STRING "aarch64 -mcpu value (cortex-a72 for Pi 4)")

set(LITTLEBIT_SHARD_SOURCE backends/arm_cpu/shard.cpp)
set(LITTLEBIT_NEON_SOURCE backends/arm_cpu/neon_matmul.cpp)
if(LITTLEBIT_EXPERIMENTAL_BATCH)
  set(LITTLEBIT_SHARD_SOURCE backends/arm_cpu/shard_batch_proto_20261211.cpp)
  set(LITTLEBIT_NEON_SOURCE backends/arm_cpu/neon_matmul_batch_proto_20261211.cpp)
endif()
if(LITTLEBIT_HYBRID_INT4)
  set_source_files_properties(
    backends/arm_cpu/multiseq_step_hybrid_int4.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
  )
endif()

# --- hardware-independent common library ---------------------------------
add_library(littlebit_common STATIC
  common/version.cpp
  common/quantization/mixed_bit.cpp
  common/quantization/quant_block.cpp
)
target_include_directories(littlebit_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# --- distributed transport (CPU cluster) ----------------------------------
add_library(littlebit_distributed STATIC
  common/distributed/moe_routing.cpp
  common/distributed/socket.cpp
  common/distributed/protocol.cpp
)
target_include_directories(littlebit_distributed PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(littlebit_distributed PUBLIC Threads::Threads)

# --- ARM CPU backend (must never depend on AXCL) -------------------------
add_library(littlebit_cpu STATIC
  backends/arm_cpu/backend.cpp
  backends/arm_cpu/ops.cpp
  backends/arm_cpu/transformer.cpp
  backends/arm_cpu/layer_weights.cpp
  ${LITTLEBIT_SHARD_SOURCE}
  backends/arm_cpu/model.cpp
  backends/arm_cpu/scalar_matmul.cpp
  ${LITTLEBIT_NEON_SOURCE}
  backends/arm_cpu/avx2_matmul.cpp
  backends/arm_cpu/quantized_matmul.cpp
)
target_link_libraries(littlebit_cpu PUBLIC littlebit_common)
target_include_directories(littlebit_cpu PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/backends/arm_cpu
)

if(LITTLEBIT_FORCE_SCALAR)
  target_compile_definitions(littlebit_cpu PUBLIC LITTLEBIT_FORCE_SCALAR=1)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
  target_compile_options(littlebit_cpu PRIVATE -mcpu=${LITTLEBIT_CPU_TUNE})
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(littlebit_cpu PUBLIC OpenMP::OpenMP_CXX)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)")
  target_compile_options(littlebit_cpu PRIVATE -mavx2)
endif()

# --- existing AXCL backend (unchanged source, opt-in only) ----------------
if(LITTLEBIT_BUILD_AXCL)
  find_path(AXCL_INCLUDE_DIR NAMES axcl.h PATH_SUFFIXES axcl HINTS /usr/include)
  find_library(AXCL_LIBRARY NAMES axcl_rt axcl HINTS /usr/lib/axcl)

  add_executable(littlebit_axcl_worker benchmarks/m62/m62_worker.cpp)
  target_compile_options(littlebit_axcl_worker PRIVATE -O3 -fopenmp)
  target_link_options(littlebit_axcl_worker PRIVATE -fopenmp -Wl,-rpath,/usr/lib/axcl)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    target_compile_options(littlebit_axcl_worker PRIVATE -mcpu=${LITTLEBIT_CPU_TUNE})
  endif()
  if(AXCL_INCLUDE_DIR)
    target_include_directories(littlebit_axcl_worker PRIVATE ${AXCL_INCLUDE_DIR})
  endif()
  if(AXCL_LIBRARY)
    target_link_libraries(littlebit_axcl_worker PRIVATE ${AXCL_LIBRARY})
  else()
    message(WARNING "LITTLEBIT_BUILD_AXCL=ON but libaxcl_rt not found; link may fail")
  endif()

  # Experimental DraftEngine <-> CpuModel parity harness (AXCL host only).
  add_executable(littlebit_draft_parity tools/draft_parity.cpp)
  target_link_libraries(littlebit_draft_parity PRIVATE littlebit_cpu)
  target_compile_options(littlebit_draft_parity PRIVATE -O2 -fopenmp)
  target_link_options(littlebit_draft_parity PRIVATE -fopenmp -Wl,-rpath,/usr/lib/axcl)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    target_compile_options(littlebit_draft_parity PRIVATE -mcpu=${LITTLEBIT_CPU_TUNE})
  endif()
  if(AXCL_INCLUDE_DIR)
    target_include_directories(littlebit_draft_parity PRIVATE ${AXCL_INCLUDE_DIR})
  endif()
  if(AXCL_LIBRARY)
    target_link_libraries(littlebit_draft_parity PRIVATE ${AXCL_LIBRARY})
  endif()
endif()

# --- standalone CPU tools -------------------------------------------------
add_executable(littlebit-cpu tools/cpu_cli.cpp)
target_link_libraries(littlebit-cpu PRIVATE littlebit_cpu)

add_executable(littlebit-worker distributed/worker/worker_main.cpp)
target_link_libraries(littlebit-worker PRIVATE littlebit_cpu littlebit_distributed)

add_executable(littlebit-coordinator distributed/coordinator/coordinator_main.cpp)
target_link_libraries(littlebit-coordinator PRIVATE
  littlebit_cpu
  littlebit_common
  littlebit_distributed
)

# --- tests ----------------------------------------------------------------
enable_testing()
add_subdirectory(tests)
