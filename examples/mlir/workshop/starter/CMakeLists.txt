cmake_minimum_required(VERSION 3.20)
project(workshop LANGUAGES C CXX)
find_package(MLIR REQUIRED CONFIG)
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL "20.1.8")
  message(FATAL_ERROR "Expected LLVM/MLIR 20.1.8, found ${LLVM_PACKAGE_VERSION}")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(${LLVM_DEFINITIONS})
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options(-fno-rtti)
endif()

add_executable(ws-opt driver.cpp)
target_link_libraries(ws-opt PRIVATE MLIROptLib MLIRPass MLIRIR MLIRRewrite
  MLIRFuncDialect MLIRArithDialect MLIRControlFlowDialect MLIRSCFDialect
  MLIRMemRefDialect MLIRBufferizationDialect MLIRLinalgDialect MLIRTensorDialect MLIRVectorDialect)
