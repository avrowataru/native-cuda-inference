cmake_minimum_required(VERSION 3.25 FATAL_ERROR)
project(nvfp4_llm LANGUAGES CUDA CXX C)

# ============================================================================
# CUDA & C++ Standards
# ============================================================================
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================================
# GPU Architecture Targets
# ============================================================================
# Default: build for all supported architectures (fat binary)
#   sm_89  = Ada Lovelace  (RTX 4070/4080/4090, RTX 6000 Ada)
#   sm_120 = Blackwell     (RTX 5070/5080/5090)
#   sm_121 = GB10          (Grace Blackwell Superchip)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "89-real;120-real;121-real")
endif()

# Architecture-specific options
option(ADA_ONLY      "Build only for Ada Lovelace (sm_89)"  OFF)
option(BLACKWELL_ONLY "Build only for Blackwell (sm_120)"   OFF)
option(GB10_ONLY     "Build only for GB10 (sm_121)"         OFF)

if(ADA_ONLY)
    set(CMAKE_CUDA_ARCHITECTURES "89-real")
    add_definitions(-DADA_ONLY=1)
elseif(BLACKWELL_ONLY)
    set(CMAKE_CUDA_ARCHITECTURES "120-real")
    add_definitions(-DBLACKWELL_ONLY=1)
elseif(GB10_ONLY)
    set(CMAKE_CUDA_ARCHITECTURES "121-real")
    add_definitions(-DGB10_ONLY=1)
endif()

message(STATUS "🎯 Target CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

# ============================================================================
# Find Required Packages
# ============================================================================
find_package(CUDAToolkit 13.0 REQUIRED)

message(STATUS "🔧 CUDA Toolkit version: ${CUDAToolkit_VERSION}")
message(STATUS "🔧 CUDA Toolkit root: ${CUDAToolkit_LIBRARY_ROOT}")

# Optional: Transformer Engine (for NVFP4 GEMM)
find_library(TRANSFORMER_ENGINE_LIB
    NAMES transformer_engine
    HINTS ${TRANSFORMER_ENGINE_DIR} ENV TRANSFORMER_ENGINE_DIR
    PATH_SUFFIXES lib lib64
)
if(TRANSFORMER_ENGINE_LIB)
    message(STATUS "✅ Transformer Engine found: ${TRANSFORMER_ENGINE_LIB}")
    add_definitions(-DHAS_TRANSFORMER_ENGINE=1)
else()
    message(WARNING "⚠️  Transformer Engine not found — NVFP4 GEMM will use cuBLAS fallback")
endif()

# Optional: cuTENSOR
find_library(CUTENSOR_LIB
    NAMES cutensor
    HINTS ENV CUTENSOR_DIR
    PATH_SUFFIXES lib lib64
)
if(CUTENSOR_LIB)
    message(STATUS "✅ cuTENSOR found: ${CUTENSOR_LIB}")
    add_definitions(-DHAS_CUTENSOR=1)
else()
    message(STATUS "ℹ️  cuTENSOR not found — tensor fusion disabled")
endif()

# ============================================================================
# Compiler Flags
# ============================================================================
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
        -O3 \
        --use_fast_math \
        -Xptxas -v \
        -Xptxas -O3 \
        --maxrregcount=128 \
        -lineinfo \
        -DNDEBUG")

    # Link-time optimization for host code
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
        -G \
        -g \
        -Xcompiler -O0 \
        -DDEBUG")
endif()

# Enable separable compilation for device-side linking
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# ============================================================================
# Source Files
# ============================================================================
set(LLM_SOURCES
    src/main.cu
    src/llm_engine.cu
    src/memory_manager.cu
    src/weight_loader.cu
    src/library_init.cu
)

set(LLM_HEADERS
    include/types.h
    include/gpu_targets.h
    include/model_config.h
    include/te_wrapper.h
    include/cublas_wrapper.h
    include/cudnn_wrapper.h
    src/kernels/embedding.cuh
    src/kernels/rmsnorm.cuh
    src/kernels/rope.cuh
    src/kernels/attention.cuh
    src/kernels/mlp.cuh
    src/kernels/sampling.cuh
)

# ============================================================================
# Main Executable
# ============================================================================
add_executable(llm_nvfp4 ${LLM_SOURCES} ${LLM_HEADERS})

target_include_directories(llm_nvfp4 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Core CUDA libraries (all bundled with CUDA 13)
target_link_libraries(llm_nvfp4 PRIVATE
    CUDA::cublas          # GPU-accelerated BLAS (GEMM)
    CUDA::cublasLt        # cuBLAS Light (advanced GEMM)
    CUDA::cudnn           # Deep Neural Network library
    CUDA::curand          # Random number generation
    CUDA::cusolver        # Dense/sparse solvers
    CUDA::cusparse        # Sparse matrix operations
    CUDA::nppig           # NPP image geometry
    CUDA::nppif           # NPP image filtering
    CUDA::nppist          # NPP image statistics
    CUDA::cudart          # CUDA Runtime
)

# Optional libraries
if(TRANSFORMER_ENGINE_LIB)
    target_link_libraries(llm_nvfp4 PRIVATE ${TRANSFORMER_ENGINE_LIB})
endif()

if(CUTENSOR_LIB)
    target_link_libraries(llm_nvfp4 PRIVATE ${CUTENSOR_LIB})
endif()

# ============================================================================
# Test Executables
# ============================================================================
option(BUILD_TESTS "Build test executables" ON)

if(BUILD_TESTS)
    enable_testing()

    # Kernel unit tests
    add_executable(test_kernels
        tests/test_kernels.cu
    )
    target_include_directories(test_kernels PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(test_kernels PRIVATE
        CUDA::cublas CUDA::cudart CUDA::curand
    )
    add_test(NAME KernelTests COMMAND test_kernels)

    # Memory tests
    add_executable(test_memory
        tests/test_memory.cu
    )
    target_include_directories(test_memory PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(test_memory PRIVATE CUDA::cudart)
    add_test(NAME MemoryTests COMMAND test_memory)

    # Integration tests
    add_executable(test_integration
        tests/test_integration.cu
    )
    target_include_directories(test_integration PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(test_integration PRIVATE
        CUDA::cublas CUDA::cublasLt CUDA::cudnn
        CUDA::curand CUDA::cudart
    )
    if(TRANSFORMER_ENGINE_LIB)
        target_link_libraries(test_integration PRIVATE ${TRANSFORMER_ENGINE_LIB})
    endif()
    add_test(NAME IntegrationTests COMMAND test_integration)
endif()

# ============================================================================
# Install
# ============================================================================
install(TARGETS llm_nvfp4 DESTINATION bin)

# ============================================================================
# Summary
# ============================================================================
message(STATUS "")
message(STATUS "═══════════════════════════════════════════════════")
message(STATUS " Native CUDA LLM Inference Engine — Build Config")
message(STATUS "═══════════════════════════════════════════════════")
message(STATUS " CUDA Version:      ${CUDAToolkit_VERSION}")
message(STATUS " Architectures:     ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS " Build Type:        ${CMAKE_BUILD_TYPE}")
message(STATUS " Transformer Engine: ${TRANSFORMER_ENGINE_LIB}")
message(STATUS " cuTENSOR:          ${CUTENSOR_LIB}")
message(STATUS " Tests:             ${BUILD_TESTS}")
message(STATUS "═══════════════════════════════════════════════════")
message(STATUS "")
