# Modifications (c) 2018-2022 Advanced Micro Devices, Inc.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
# IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
# INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
# OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

option(HPLMXP_VERBOSE_PRINT   "Enable printing to terminal during run" OFF)
option(HPLMXP_PROGRESS_REPORT "Enable printing progess report to terminal during run" OFF)
option(HPLMXP_DETAILED_TIMING "Enable detailed timers during run" OFF)
option(HPLMXP_TRACING         "Annotate profiler traces with rocTX markers" OFF)

option(ROCM_PATH "Path to ROCm install" /opt/rocm)
option(HPLMXP_MPI_DIR  "Path to MPI library" ${CMAKE_CURRENT_SOURCE_DIR}/tpl/openmpi)

set(CMAKE_INSTALL_PREFIX "rocHPL-MxP" CACHE PATH "Install path prefix, prepended onto install directories")

# CMake modules
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Set a default build type if none was specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "" "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# Honor per-config flags in try_compile() source-file signature. cmake v3.7 and up
if(POLICY CMP0066)
  cmake_policy(SET CMP0066 NEW)
endif()

# rocHPL-MxP project
project(rochplmxp LANGUAGES CXX)

# Build flags
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

# Build options
option(HPLMXP_DEBUG "Compile with modest debugging turned on" OFF)
option(HPLMXP_DETAILED_DEBUG "Compile with voluminous debugging information turned on" OFF)
option(HPLMXP_DETAILED_TIMING "Enable detail timers" OFF)

# Dependencies
include(cmake/Dependencies.cmake)

# Setup version
rocm_setup_version(VERSION 2.1.0)

# GPU arch targets
set(TARGETS "gfx900;gfx906")
if(hip_VERSION VERSION_GREATER_EQUAL "3.7")
  set(TARGETS "${TARGETS};gfx908")
endif()
if(hip_VERSION VERSION_GREATER_EQUAL "4.3")
  set(TARGETS "${TARGETS};gfx90a")
endif()
if (hip_VERSION VERSION_GREATER_EQUAL "5.7")
  set(TARGETS "${TARGETS};gfx942")
endif()
if (hip_VERSION VERSION_GREATER_EQUAL "6.5")
  set(TARGETS "${TARGETS};gfx950")
endif()

# Must be set before enable_language(HIP), which otherwise defaults it to the GPUs of the build machine
set(CMAKE_HIP_ARCHITECTURES "${TARGETS}" CACHE STRING "GPU architectures to compile device code for")

# Naming the compiler keeps CMake from running hipconfig to search for one
if(NOT DEFINED CMAKE_HIP_COMPILER AND NOT DEFINED ENV{HIPCXX})
  find_program(AMDCLANGXX amdclang++
               HINTS ${ROCM_PATH}/bin ${ROCM_PATH}/llvm/bin ${ROCM_PATH}/lib/llvm/bin
               REQUIRED)
  set(CMAKE_HIP_COMPILER ${AMDCLANGXX})
endif()
enable_language(HIP)

# This option only works for make/nmake and the ninja generators, but no reason it shouldn't be on all the time
# This tells cmake to create a compile_commands.json file that can be used with clang tooling or vim
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# HPL sources
file(GLOB_RECURSE rochplmxp_source RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "src/*.cpp")

# HPL device sources
file(GLOB_RECURSE rochplmxp_device_source RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "src/*_device.cpp")
list(REMOVE_ITEM rochplmxp_source ${rochplmxp_device_source})

# Flag source files as hip source files
set_source_files_properties(${rochplmxp_device_source} PROPERTIES LANGUAGE HIP)

set(DEVICE_FLAGS -Wno-unused-command-line-argument -fPIE)

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
  list(APPEND DEVICE_FLAGS -g -ggdb)
  set(HOST_FLAGS -O0 -g)
else()
  list(APPEND DEVICE_FLAGS -O3 -march=native -ffp-contract=fast -ffast-math -funsafe-math-optimizations)
  set(HOST_FLAGS -O3 -march=native -Wno-deprecated-declarations)
endif()

# Target executable
add_executable(rochplmxp ${rochplmxp_source} ${rochplmxp_device_source})

target_compile_options(rochplmxp PRIVATE
                       "$<$<COMPILE_LANGUAGE:CXX>:${HOST_FLAGS}>"
                       "$<$<COMPILE_LANGUAGE:HIP>:${DEVICE_FLAGS}>")

if(HPLMXP_DEBUG)
  target_compile_definitions(rochplmxp PRIVATE HPLMXP_DEBUG)
endif()

if(HPLMXP_VERBOSE_PRINT)
  target_compile_definitions(rochplmxp PRIVATE HPLMXP_VERBOSE_PRINT)
endif()

if(HPLMXP_DETAILED_TIMING)
  target_compile_definitions(rochplmxp PRIVATE HPLMXP_DETAILED_TIMING)
endif()

if(HPLMXP_PROGRESS_REPORT)
  target_compile_definitions(rochplmxp PRIVATE HPLMXP_PROGRESS_REPORT)
endif()

if(HPLMXP_TRACING)
  target_compile_definitions(rochplmxp PRIVATE HPLMXP_TRACING)
endif()

# Target include directories
target_include_directories(rochplmxp
                           PRIVATE
                           $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                           $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
                           $<BUILD_INTERFACE:${ROCM_PATH}/include>
                           $<BUILD_INTERFACE:${HPLMXP_MPI_DIR}/include>
                           $<BUILD_INTERFACE:${ROCM_PATH}/include/roctracer>)

#HIP
target_link_libraries(rochplmxp PRIVATE hip::host)

# MPI
target_link_libraries(rochplmxp PRIVATE MPI::MPI_CXX)

# Target link libraries
target_link_libraries(rochplmxp PRIVATE roc::rocblas)
target_link_libraries(rochplmxp PRIVATE roc::rocsolver)

if(HPLMXP_TRACING)
  target_link_libraries(rochplmxp PRIVATE roc::roctracer)
  target_link_libraries(rochplmxp PRIVATE roc::roctx)
endif()

# Target properties
set_target_properties(rochplmxp PROPERTIES VERSION ${rochplmxp_VERSION})
set_target_properties(rochplmxp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set_target_properties(rochplmxp PROPERTIES LINKER_LANGUAGE CXX)

# # Configure a header file to pass the rocHPL-MxP version
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/include/hplmxp_version.hpp.in"
               "${PROJECT_BINARY_DIR}/include/hplmxp_version.hpp")

# Configure run scripts
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_rochplmxp.in"
               "${CMAKE_BINARY_DIR}/run_rochplmxp"
               @ONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/scripts/mpirun_rochplmxp.in"
               "${CMAKE_BINARY_DIR}/mpirun_rochplmxp"
               @ONLY)

#move input file
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/scripts/HPL-MxP.dat
     DESTINATION ${CMAKE_BINARY_DIR})

# Install targets
rocm_install_targets(TARGETS rochplmxp)

install(PROGRAMS ${CMAKE_BINARY_DIR}/run_rochplmxp ${CMAKE_BINARY_DIR}/mpirun_rochplmxp
        DESTINATION ${CMAKE_INSTALL_PREFIX})
install(FILES ${CMAKE_BINARY_DIR}/HPL-MxP.dat
        DESTINATION ${CMAKE_INSTALL_PREFIX})

# Package specific CPACK vars
set(CPACK_DEBIAN_PACKAGE_DEPENDS "rocm-dev (>= 3.5.0)")
set(CPACK_RPM_PACKAGE_REQUIRES "rocm-dev >= 3.5.0")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")

if(NOT CPACK_PACKAGING_INSTALL_PREFIX)
  set(CPACK_PACKAGING_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
endif()

set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION "\${CPACK_PACKAGING_INSTALL_PREFIX}" "\${CPACK_PACKAGING_INSTALL_PREFIX}/include")

# Package name
set(package_name rochplmxp)

rocm_create_package(
  NAME ${package_name}
  DESCRIPTION "Radeon Open Compute HPL-MxP application"
  MAINTAINER "Noel Chalmers")
