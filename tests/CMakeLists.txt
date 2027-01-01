add_executable(test_backend unit/test_backend.cpp)
target_link_libraries(test_backend PRIVATE littlebit_cpu)
add_test(NAME backend COMMAND test_backend)

add_executable(test_quant unit/test_quant.cpp)
target_link_libraries(test_quant PRIVATE littlebit_cpu)
add_test(NAME quant COMMAND test_quant)

add_executable(test_mixed_bit unit/test_mixed_bit.cpp)
target_link_libraries(test_mixed_bit PRIVATE littlebit_common)
target_compile_options(test_mixed_bit PRIVATE -UNDEBUG)
add_test(NAME mixed_bit COMMAND test_mixed_bit)

add_executable(test_adaptive_draft unit/test_adaptive_draft.cpp)
target_include_directories(test_adaptive_draft PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_options(test_adaptive_draft PRIVATE -UNDEBUG)
add_test(NAME adaptive_draft COMMAND test_adaptive_draft)

add_executable(test_moe_routing unit/test_moe_routing.cpp)
target_link_libraries(test_moe_routing PRIVATE littlebit_distributed)
target_compile_options(test_moe_routing PRIVATE -UNDEBUG)
add_test(NAME moe_routing COMMAND test_moe_routing)

add_executable(test_ops unit/test_ops.cpp)
target_link_libraries(test_ops PRIVATE littlebit_cpu)
add_test(NAME ops COMMAND test_ops)

add_executable(test_protocol unit/test_protocol.cpp)
target_link_libraries(test_protocol PRIVATE littlebit_distributed)
add_test(NAME protocol COMMAND test_protocol)

add_executable(test_transformer unit/test_transformer.cpp)
target_link_libraries(test_transformer PRIVATE littlebit_cpu)
add_test(NAME transformer COMMAND test_transformer)

if(LITTLEBIT_EXPERIMENTAL_BATCH)
  target_compile_options(test_quant PRIVATE -UNDEBUG)
  target_compile_options(test_transformer PRIVATE -UNDEBUG)
  add_executable(test_batch_prototype unit/test_batch_prototype_20261211.cpp)
  target_link_libraries(test_batch_prototype PRIVATE littlebit_cpu)
  add_test(NAME batch_prototype COMMAND test_batch_prototype)
endif()

add_test(
  NAME no_axcl_in_cpu_backend
  COMMAND ${CMAKE_COMMAND}
          -DSCAN_DIRS=${CMAKE_SOURCE_DIR}/common\\;${CMAKE_SOURCE_DIR}/backends/arm_cpu
          -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_axcl.cmake
)

find_package(Python3 COMPONENTS Interpreter QUIET)
set(LITTLEBIT_MODEL_DIR ${CMAKE_SOURCE_DIR}/models/cpu_draft_05b_int4)
if(Python3_Interpreter_FOUND AND EXISTS ${LITTLEBIT_MODEL_DIR})
  add_test(
    NAME line_protocol
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/integration/test_line_protocol.py
            --worker $<TARGET_FILE:littlebit-cpu>
            --model-dir ${LITTLEBIT_MODEL_DIR}
            --threads 1
            --max-pos 256
  )
  set_tests_properties(line_protocol PROPERTIES TIMEOUT 120)

  add_test(
    NAME distributed_line_protocol
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/integration/test_distributed.py
            --worker $<TARGET_FILE:littlebit-worker>
            --coordinator $<TARGET_FILE:littlebit-coordinator>
            --cpu $<TARGET_FILE:littlebit-cpu>
            --model-dir ${LITTLEBIT_MODEL_DIR}
            --threads 1
            --max-pos 256
  )
  set_tests_properties(distributed_line_protocol PROPERTIES TIMEOUT 240)

  add_test(
    NAME distributed_pipelined_prefill
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/integration/test_distributed.py
            --worker $<TARGET_FILE:littlebit-worker>
            --coordinator $<TARGET_FILE:littlebit-coordinator>
            --cpu $<TARGET_FILE:littlebit-cpu>
            --model-dir ${LITTLEBIT_MODEL_DIR}
            --draft-model-dir ${LITTLEBIT_MODEL_DIR}
            --threads 1
            --max-pos 256
            --prefill-chunk 32
  )
  set_tests_properties(distributed_pipelined_prefill PROPERTIES TIMEOUT 240)
endif()
