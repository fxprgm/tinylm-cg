# fxSDK add-in project (fx-CG50). First generate the model data, then build:
#   python convert.py
#   docker run --rm -v "<this folder>:/work" fxsdk:latest fxsdk build-cg   (fxprgm/cg-toolchain)
cmake_minimum_required(VERSION 3.15)
project(tinylm)

include(GenerateG3A)
include(Fxconv)
find_package(Gint 2.1 REQUIRED)

if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/model_data.c)
  message(FATAL_ERROR "src/model_data.c is missing: run python convert.py first")
endif()

set(SOURCES src/main.c src/tinylm.c src/model_data.c)

add_executable(tinylm ${SOURCES})
target_compile_options(tinylm PRIVATE -Wall -Wextra -O2)
target_link_libraries(tinylm Gint::Gint)

generate_g3a(TARGET tinylm OUTPUT "TinyLM.g3a"
  NAME "TinyLM" ICONS assets-cg/icon-uns.png assets-cg/icon-sel.png)
