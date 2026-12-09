cmake_minimum_required(VERSION 3.24)
project(wvdw_gpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA is optional: the header-only library and its host tests build with any
# C++17 compiler (e.g. on macOS). GPU targets are added only when nvcc exists.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)  # T4 (Colab/Kaggle); override with -D
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(WVDW_HAVE_CUDA ON)
else()
  message(STATUS "No CUDA compiler found: building host-only targets")
  set(WVDW_HAVE_CUDA OFF)
endif()

if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/external/random123/include/Random123/philox.h)
  message(FATAL_ERROR "Random123 missing: run 'git submodule update --init'")
endif()

add_library(wvdw INTERFACE)
target_include_directories(wvdw INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(mcps INTERFACE)
target_include_directories(mcps INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(mcps SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/external/random123/include)
target_link_libraries(mcps INTERFACE wvdw)

add_library(proc INTERFACE)
target_include_directories(proc INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(proc INTERFACE wvdw)

if(MSVC)
  set(WVDW_WARNINGS /W4)
else()
  set(WVDW_WARNINGS -Wall -Wextra -Wpedantic)
endif()

enable_testing()

# Step 1: host unit tests (float and double), one program per file.
foreach(test IN ITEMS
    complex_tests
    spinor_tests
    tensor_tests
    momentum_tests
    wavefunctions_tests
    twobody_tests
    montecarlo_tests
    aa_ffbar_tests)
  add_executable(${test} tests/${test}.cpp)
  target_link_libraries(${test} PRIVATE wvdw)
  target_compile_options(${test} PRIVATE ${WVDW_WARNINGS})
  add_test(NAME ${test} COMMAND ${test})
endforeach()
target_link_libraries(twobody_tests PRIVATE mcps)
target_link_libraries(montecarlo_tests PRIVATE mcps)
target_link_libraries(aa_ffbar_tests PRIVATE mcps proc)

# Step 2: GPU targets (added once the sources exist).
if(WVDW_HAVE_CUDA)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cu)
    add_executable(aa_ffbar src/main.cu)
    target_link_libraries(aa_ffbar PRIVATE wvdw)
    target_link_libraries(aa_ffbar PRIVATE mcps)
    target_link_libraries(aa_ffbar PRIVATE proc)
    set_target_properties(aa_ffbar PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  endif()
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/aa_ffbar_checks.cu)
    add_executable(aa_ffbar_checks tests/aa_ffbar_checks.cu)
    target_link_libraries(aa_ffbar_checks PRIVATE wvdw)
    target_link_libraries(aa_ffbar_checks PRIVATE mcps)
    target_link_libraries(aa_ffbar_checks PRIVATE proc)
    add_test(NAME aa_ffbar_checks COMMAND aa_ffbar_checks)
  endif()
endif()
