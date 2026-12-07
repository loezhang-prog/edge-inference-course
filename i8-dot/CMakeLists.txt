cmake_minimum_required(VERSION 3.16)
project(i8_dot_lab LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    message(FATAL_ERROR "This lab targets x86-64.")
endif()

add_executable(i8-dot benchmark.cpp reference.cpp avx2.cpp)
target_compile_features(i8-dot PRIVATE cxx_std_17)
set_target_properties(i8-dot PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
if(MSVC)
    set_source_files_properties(avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties(avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
endif()

enable_testing()
add_test(NAME i8-dot-correctness COMMAND i8-dot --verify)
