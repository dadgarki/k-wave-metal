# CMake build for kspaceFirstOrder-Metal - the k-Wave pseudospectral solver on Apple GPUs.
#
# Requires: macOS 13+, Xcode command line tools (metal toolchain), Homebrew hdf5 and zlib,
# optionally Homebrew libomp for parallel host-side preprocessing.

cmake_minimum_required(VERSION 3.24)
project(kspaceFirstOrderMetal LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ------------------------------------------------ Homebrew dependencies ---------------------------------------------

execute_process(COMMAND brew --prefix OUTPUT_VARIABLE HOMEBREW_PREFIX
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT HOMEBREW_PREFIX)
  if(EXISTS /opt/homebrew)
    set(HOMEBREW_PREFIX /opt/homebrew)
  else()
    set(HOMEBREW_PREFIX /usr/local)
  endif()
endif()

set(HDF5_ROOT ${HOMEBREW_PREFIX}/opt/hdf5)
set(ZLIB_ROOT ${HOMEBREW_PREFIX}/opt/zlib)
set(OMP_ROOT  ${HOMEBREW_PREFIX}/opt/libomp)

# ------------------------------------------------ Metal shader library ----------------------------------------------

set(METAL_SOURCES
    ${CMAKE_SOURCE_DIR}/KSpaceSolver/Kernels/SolverKernels.metal
    ${CMAKE_SOURCE_DIR}/KSpaceSolver/Kernels/OutputStreamKernels.metal)

set(METAL_SHARED_HEADERS
    ${CMAKE_SOURCE_DIR}/KSpaceSolver/Kernels/KernelContext.h
    ${CMAKE_SOURCE_DIR}/KSpaceSolver/Kernels/MetalComplex.h)

# Shader fast-math is deliberately OFF: the darwin CPU port showed -ffast-math producing NaNs
# in the power-law absorption terms on arm64, and Metal enables fast-math by default.
set(METAL_FLAGS -fno-fast-math -I ${CMAKE_SOURCE_DIR})

set(AIR_FILES "")
foreach(metalSource ${METAL_SOURCES})
  get_filename_component(metalName ${metalSource} NAME_WE)
  set(airFile ${CMAKE_BINARY_DIR}/${metalName}.air)
  add_custom_command(
    OUTPUT  ${airFile}
    COMMAND xcrun -sdk macosx metal ${METAL_FLAGS} -c ${metalSource} -o ${airFile}
    DEPENDS ${metalSource} ${METAL_SHARED_HEADERS}
    COMMENT "Compiling Metal shader ${metalName}.metal")
  list(APPEND AIR_FILES ${airFile})
endforeach()

set(METALLIB ${CMAKE_BINARY_DIR}/kspaceKernels.metallib)
add_custom_command(
  OUTPUT  ${METALLIB}
  COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o ${METALLIB}
  DEPENDS ${AIR_FILES}
  COMMENT "Linking kspaceKernels.metallib")

# Embed the metallib as a C array so the executable is fully self-contained.
set(METALLIB_C ${CMAKE_BINARY_DIR}/kspaceKernels_metallib.c)
add_custom_command(
  OUTPUT  ${METALLIB_C}
  COMMAND ${CMAKE_COMMAND}
          -DINPUT=${METALLIB}
          -DOUTPUT=${METALLIB_C}
          -DSYMBOL=kspaceKernelsMetallib
          -P ${CMAKE_SOURCE_DIR}/cmake/EmbedMetallib.cmake
  DEPENDS ${METALLIB} ${CMAKE_SOURCE_DIR}/cmake/EmbedMetallib.cmake
  COMMENT "Embedding kspaceKernels.metallib")
set_source_files_properties(${METALLIB_C} PROPERTIES LANGUAGE CXX)

# --------------------------------------------------- Executable -----------------------------------------------------

add_executable(kspaceFirstOrder-Metal
    main.cpp
    Containers/MatrixContainer.cpp
    Containers/MetalMatrixContainer.cpp
    Containers/OutputStreamContainer.cpp
    Hdf5/Hdf5File.cpp
    Hdf5/Hdf5FileHeader.cpp
    KSpaceSolver/KSpaceFirstOrderSolver.cpp
    KSpaceSolver/SolverMetalKernels.cpp
    Logger/Logger.cpp
    MatrixClasses/BaseFloatMatrix.cpp
    MatrixClasses/BaseIndexMatrix.cpp
    MatrixClasses/ComplexMatrix.cpp
    MatrixClasses/FftComplexMatrix.cpp
    MatrixClasses/IndexMatrix.cpp
    MatrixClasses/RealMatrix.cpp
    OutputStreams/BaseOutputStream.cpp
    OutputStreams/CuboidOutputStream.cpp
    OutputStreams/IndexOutputStream.cpp
    OutputStreams/OutputStreamsMetalKernels.cpp
    OutputStreams/WholeDomainOutputStream.cpp
    Parameters/CommandLineParameters.cpp
    Parameters/MetalParameters.cpp
    Parameters/Parameters.cpp
    Utils/MetalCppImpl.cpp
    ${METALLIB_C})

target_include_directories(kspaceFirstOrder-Metal PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party/metal-cpp
    ${HDF5_ROOT}/include
    ${ZLIB_ROOT}/include)

# Float semantics proven by the darwin CPU port: no fast-math, but allow FMA contraction.
target_compile_options(kspaceFirstOrder-Metal PRIVATE
    -O3 -fno-fast-math -ffp-contract=fast -fno-strict-aliasing -Wall)

target_link_directories(kspaceFirstOrder-Metal PRIVATE
    ${HDF5_ROOT}/lib
    ${ZLIB_ROOT}/lib)

target_link_libraries(kspaceFirstOrder-Metal PRIVATE
    "-framework Metal"
    "-framework Foundation"
    "-framework QuartzCore"
    hdf5 hdf5_hl z m)

set_target_properties(kspaceFirstOrder-Metal PROPERTIES
    BUILD_RPATH   "${HDF5_ROOT}/lib;${ZLIB_ROOT}/lib"
    INSTALL_RPATH "${HDF5_ROOT}/lib;${ZLIB_ROOT}/lib")

# Optional OpenMP (host-side preprocessing loops only).
if(EXISTS ${OMP_ROOT}/lib/libomp.dylib)
  target_compile_options(kspaceFirstOrder-Metal PRIVATE -Xpreprocessor -fopenmp)
  target_include_directories(kspaceFirstOrder-Metal PRIVATE ${OMP_ROOT}/include)
  target_link_directories(kspaceFirstOrder-Metal PRIVATE ${OMP_ROOT}/lib)
  target_link_libraries(kspaceFirstOrder-Metal PRIVATE omp)
endif()
