cmake_minimum_required(VERSION 3.16)
project(edge_course LANGUAGES C CXX)

set(LLAMA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp" CACHE PATH "Path to a local llama.cpp checkout")
if(NOT EXISTS "${LLAMA_SOURCE}/include/llama.h")
    message(FATAL_ERROR "Run git submodule update --init, or set LLAMA_SOURCE to an existing llama.cpp checkout")
endif()

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_SOURCE}" llama-upstream)

add_executable(edge-cli infer.cpp)
target_compile_features(edge-cli PRIVATE cxx_std_17)
target_link_libraries(edge-cli PRIVATE llama)

add_executable(q8-kernel-check q8_kernel_check.cpp)
target_compile_features(q8-kernel-check PRIVATE cxx_std_17)
target_link_libraries(q8-kernel-check PRIVATE ggml ggml-cpu)
enable_testing()
add_test(NAME q8-kernel-correctness COMMAND q8-kernel-check)
