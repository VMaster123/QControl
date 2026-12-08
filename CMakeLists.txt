cmake_minimum_required(VERSION 3.20)
project(qcontrol-hpc
  VERSION 0.1.0
  DESCRIPTION "Research framework for robust optimal control of coupled quantum-classical systems"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Eigen 3.4.x still declares a very old cmake_minimum_required; CMake 4 needs this.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

option(QCONTROL_BUILD_TESTS "Build unit tests" ON)

include(cmake/Dependencies.cmake)

add_library(qcontrol
  src/classical/pendulum.cpp
  src/classical/dynamics.cpp
  src/classical/two_link_arm.cpp
  src/classical/stability.cpp
  src/coupled/coupled_system.cpp
  src/quantum/hamiltonian.cpp
  src/quantum/lindblad.cpp
  src/quantum/measurement.cpp
  src/quantum/fidelity.cpp
  src/quantum/propagator.cpp
)
add_library(qcontrol::qcontrol ALIAS qcontrol)

add_library(qcontrol_c SHARED
  src/c_api/qcontrol_c.cpp
)
target_link_libraries(qcontrol_c PRIVATE qcontrol::qcontrol)
if(MSVC)
  target_compile_options(qcontrol_c PRIVATE /W4)
else()
  target_compile_options(qcontrol_c PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_include_directories(qcontrol
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(qcontrol PUBLIC Eigen3::Eigen)
target_compile_features(qcontrol PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(qcontrol PRIVATE /W4)
else()
  target_compile_options(qcontrol PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(QCONTROL_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
