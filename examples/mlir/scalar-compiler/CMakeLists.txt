cmake_minimum_required(VERSION 3.20)
project(course_scalar LANGUAGES C CXX)
find_package(MLIR REQUIRED CONFIG)
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL "20.1.8")
  message(FATAL_ERROR "These examples target LLVM/MLIR 20.1.8; found ${LLVM_PACKAGE_VERSION}")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(${LLVM_DEFINITIONS})
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options(-fno-rtti)
endif()

# Reuse the generator from chapter 8. It does not need our optimizer.
add_executable(from_tree ../ir-construction/src/from_tree.cpp)
add_executable(course-opt src/driver.cpp src/replace.cpp src/pattern.cpp src/cache.cpp)
add_executable(objects src/objects.cpp)
add_executable(rules src/rules.cpp)
foreach(target IN ITEMS from_tree course-opt objects rules)
  target_link_libraries(${target} PRIVATE MLIRFuncDialect MLIRArithDialect
    MLIRControlFlowDialect MLIRSCFDialect)
endforeach()
target_link_libraries(course-opt PRIVATE MLIROptLib MLIRTransforms MLIRPass
  MLIRRewrite MLIRIR MLIRSupport)
target_link_libraries(objects PRIVATE MLIRParser MLIRMemRefDialect
  MLIRSideEffectInterfaces MLIRRewrite MLIRIR)
target_link_libraries(rules PRIVATE MLIRTransforms MLIRParser)

option(COURSE_WITH_MY "Build the dialect and pattern experiments" OFF)
if(COURSE_WITH_MY)
  add_subdirectory(dialect)
endif()
