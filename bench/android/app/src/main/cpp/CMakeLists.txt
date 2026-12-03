# SPDX-License-Identifier: MPL-2.0
cmake_minimum_required(VERSION 3.22.1)
project(screenai_bench_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(screenai_bench_jni SHARED screenai_jni.cpp)

find_library(log-lib log)

target_link_libraries(screenai_bench_jni
    ${log-lib}
    dl
)
