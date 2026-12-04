# SPDX-License-Identifier: MPL-2.0
cmake_minimum_required(VERSION 3.22.1)
project(screenai_bench_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED NCNN_DIR OR "${NCNN_DIR}" STREQUAL "")
    message(FATAL_ERROR "NCNN_DIR must point to Tencent ncnn Android prebuilt arm64-v8a/lib/cmake/ncnn")
endif()
set(ncnn_DIR "${NCNN_DIR}")
find_package(ncnn REQUIRED)

add_library(screenai_bench_jni SHARED
    screenai_jni.cpp
    ppocr_common.cpp
    paddle_ncnn_jni.cpp
)

find_library(log-lib log)

target_link_libraries(screenai_bench_jni
    ncnn
    ${log-lib}
    dl
)
