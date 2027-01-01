cmake_minimum_required(VERSION 3.20)
project(pico LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Find the MLIR installed by the libmlir-20-dev package.
find_package(MLIR 20.1 REQUIRED CONFIG HINTS /usr/lib/llvm-20/lib/cmake/mlir)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(src ${CMAKE_CURRENT_BINARY_DIR})

# Step 1: mlir-tblgen turns PicoOps.td into C++ declarations and definitions.
set(LLVM_TARGET_DEFINITIONS src/PicoOps.td)
mlir_tablegen(PicoOps.h.inc -gen-op-decls)
mlir_tablegen(PicoOps.cpp.inc -gen-op-defs)
mlir_tablegen(PicoDialect.h.inc -gen-dialect-decls)
mlir_tablegen(PicoDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(PicoTableGen)

# Step 2: the compiler as a library, shared by both tools.
add_library(pico STATIC
  src/Parser.cpp
  src/IRGen.cpp
  src/PicoDialect.cpp
  src/LowerToLinalg.cpp
  src/Pipeline.cpp)
add_dependencies(pico PicoTableGen)
target_link_libraries(pico PUBLIC MLIR LLVM)

# Step 3: the tools.
add_executable(picoc src/picoc.cpp src/Runtime.cpp)
target_link_libraries(picoc PRIVATE pico MLIRExecutionEngineShared)

add_executable(pico-opt src/pico-opt.cpp)
target_link_libraries(pico-opt PRIVATE pico MLIRMlirOptMain)

# `ninja check` runs the test suite with lit.
add_custom_target(check
  COMMAND ${CMAKE_COMMAND} -E env PICO_BIN=${CMAKE_CURRENT_BINARY_DIR}
          LLVM_BIN=${LLVM_TOOLS_BINARY_DIR}
          python3 ${LLVM_TOOLS_BINARY_DIR}/../build/utils/lit/lit.py
          -v ${CMAKE_CURRENT_SOURCE_DIR}/test
  DEPENDS picoc pico-opt
  USES_TERMINAL)
