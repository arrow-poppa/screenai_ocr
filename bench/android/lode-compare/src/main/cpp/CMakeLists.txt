# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from Chimahon chimahon-local-ocr/src/main/cpp/CMakeLists.txt (GPL-3.0)
cmake_minimum_required(VERSION 3.22.1)
project("lode_compare_native")

add_library(lens_asset_init SHARED lens_asset_init.cpp)

find_library(log-lib log)
find_library(android-lib android)

target_link_libraries(lens_asset_init
    ${log-lib}
    ${android-lib}
    dl
)
