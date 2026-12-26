cmake_minimum_required(VERSION 3.20)

project(
  MiniFEM-CPP
  VERSION 0.1.0
  DESCRIPTION "Standalone modular 2D nonlinear finite element solver library"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MINIFEM_BUILD_TESTS "Build MiniFEM-CPP unit tests" ON)
option(MINIFEM_ENABLE_OPENMP "Enable OpenMP parallelism" ON)
option(MINIFEM_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

include(FetchContent)

# Eigen 3.4.0 — skip Eigen's own docs, pkg-config, and tests.
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(eigen)

add_library(minifem_core STATIC src/core/Types.cpp src/core/Mesh.cpp src/io/VtkWriter.cpp src/elements/Quad4Element.cpp src/physics/LinearDiffusion.cpp src/solver/Assembler.cpp src/physics/NonlinearDiffusion.cpp src/solver/NewtonSolver.cpp src/physics/LinearElasticity.cpp)
add_library(minifem::core ALIAS minifem_core)

target_compile_features(minifem_core PUBLIC cxx_std_20)

target_include_directories(
  minifem_core
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>)

target_link_libraries(minifem_core PUBLIC Eigen3::Eigen)

if(MINIFEM_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(minifem_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Warnings apply only to MiniFEM targets, never to third-party libraries.
target_compile_options(minifem_core PRIVATE -Wall -Wextra -Wpedantic)

if(MINIFEM_ENABLE_ASAN)
  target_compile_options(minifem_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(minifem_core PUBLIC -fsanitize=address,undefined)
endif()

if(MINIFEM_BUILD_TESTS)
  # Restore BUILD_TESTING so GoogleTest and CTest can register tests.
  set(BUILD_TESTING ON CACHE BOOL "" FORCE)

  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()

  add_executable(test_smoke tests/test_smoke.cpp tests/test_mesh.cpp tests/test_element.cpp tests/test_diffusion.cpp tests/test_nonlinear.cpp tests/test_elasticity.cpp)
  target_link_libraries(test_smoke PRIVATE minifem_core GTest::gtest_main)
  target_compile_options(test_smoke PRIVATE -Wall -Wextra -Wpedantic)

  include(GoogleTest)
  gtest_discover_tests(test_smoke)
endif()

add_executable(export_mesh examples/export_mesh.cpp)   # 生成独立小工具程序 export_mesh
target_link_libraries(export_mesh PRIVATE minifem_core) # 链接我们的核心库

add_executable(solve_diffusion examples/solve_diffusion.cpp)
target_link_libraries(solve_diffusion PRIVATE minifem_core)

add_executable(solve_nonlinear examples/solve_nonlinear.cpp)
target_link_libraries(solve_nonlinear PRIVATE minifem_core)

add_executable(solve_cantilever examples/solve_cantilever.cpp)
target_link_libraries(solve_cantilever PRIVATE minifem_core)
