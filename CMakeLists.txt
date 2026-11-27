cmake_minimum_required(VERSION 3.12)

project(graphAlgorithms LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

find_package(OpenMP REQUIRED)

option(WITH_RVV "Enable RISC-V Vector intrinsics" OFF)
set(MCA_LMUL "1" CACHE STRING "RVV MCA LMUL value (1, 2, 4)")
set(HEAP_LMUL "1" CACHE STRING "RVV HEAP LMUL value (1, 2, 4)")

if(WITH_RVV AND NOT MCA_LMUL MATCHES "^(1|2|4)$")
    message(FATAL_ERROR "MCA_LMUL must be 1, 2, or 4")
endif()

if(WITH_RVV AND NOT HEAP_LMUL MATCHES "^(1|2|4)$")
    message(FATAL_ERROR "HEAP_LMUL must be 1, 2, or 4")
endif()

add_library(grAlgoLib STATIC
    include/matrix.h
    include/matrix_la_scalar.h
    include/matrix_la.h
    include/graph_algorithms.h
    include/matrix_utils.h
    include/mmio.h
    src/mmio.cpp
    src/graph_algorithms.cpp
)

target_include_directories(grAlgoLib PUBLIC include)

target_link_libraries(grAlgoLib PUBLIC OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(grAlgoLib PUBLIC /openmp:llvm)
    target_compile_options(grAlgoLib PUBLIC /openmp:experimental)
endif()

#-DMCA_LMUL=1,2,4
if(WITH_RVV)
    target_compile_definitions(grAlgoLib PUBLIC USE_RVV)
    if(MCA_LMUL EQUAL 1)
        target_compile_definitions(grAlgoLib PUBLIC MCA_LMUL1)
    elseif(MCA_LMUL EQUAL 2)
        target_compile_definitions(grAlgoLib PUBLIC MCA_LMUL2)
    elseif(MCA_LMUL EQUAL 4)
        target_compile_definitions(grAlgoLib PUBLIC MCA_LMUL4)
    endif()
endif()

#-DHEAP_LMUL=1,2,4
if(WITH_RVV)
    target_compile_definitions(grAlgoLib PUBLIC USE_RVV)
    if(HEAP_LMUL EQUAL 1)
        target_compile_definitions(grAlgoLib PUBLIC HEAP_LMUL1)
    elseif(HEAP_LMUL EQUAL 2)
        target_compile_definitions(grAlgoLib PUBLIC HEAP_LMUL2)
    elseif(HEAP_LMUL EQUAL 4)
        target_compile_definitions(grAlgoLib PUBLIC HEAP_LMUL4)
    endif()
endif()

add_executable(k_truss_test
    src/k_truss_test.cpp
)

add_executable(triangle_test
    src/triangle_test.cpp
)

add_executable(mxm_test
    src/mxm_test.cpp
)

add_executable(convert_to_bin
    src/convert_to_bin.cpp
)

add_executable(algorithm_tests
    src/algorithm_tests.cpp
)

add_executable(graph_benchmark src/graph_benchmark.cpp)

target_link_libraries(k_truss_test PRIVATE grAlgoLib)
target_link_libraries(triangle_test PRIVATE grAlgoLib)
target_link_libraries(mxm_test PRIVATE grAlgoLib)
target_link_libraries(convert_to_bin PRIVATE grAlgoLib)
target_link_libraries(algorithm_tests PRIVATE grAlgoLib)
target_link_libraries(graph_benchmark PRIVATE grAlgoLib)

add_test(NAME algorithm_correctness COMMAND algorithm_tests)
set_tests_properties(algorithm_correctness PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
set(BENCHMARK_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/two_triangles.mtx")
add_test(NAME benchmark_mxm COMMAND graph_benchmark mxm "${BENCHMARK_FIXTURE}" 2 3)
add_test(NAME benchmark_triangles COMMAND graph_benchmark triangles "${BENCHMARK_FIXTURE}" 2 3)
add_test(NAME benchmark_k_truss COMMAND graph_benchmark k-truss "${BENCHMARK_FIXTURE}" 2 3 4)
set(BENCHMARK_BINARY "${CMAKE_CURRENT_BINARY_DIR}/two_triangles.bin")
add_test(NAME benchmark_convert COMMAND convert_to_bin "${BENCHMARK_FIXTURE}" "${BENCHMARK_BINARY}")
set_tests_properties(benchmark_convert PROPERTIES FIXTURES_SETUP binary_graph)
add_test(NAME benchmark_binary COMMAND graph_benchmark mxm "${BENCHMARK_BINARY}" 2 3)
set_tests_properties(benchmark_binary PROPERTIES FIXTURES_REQUIRED binary_graph)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "Compiler flags: ${CMAKE_CXX_FLAGS}")
message(STATUS "RVV: ${WITH_RVV}, MCA_LMUL = ${MCA_LMUL}, HEAP_LMUL = ${HEAP_LMUL}")
