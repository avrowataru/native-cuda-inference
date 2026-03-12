---
description: How to build the native CUDA inference engine for all target GPU architectures
---

# Build Workflow

## Prerequisites

Ensure the following are installed:
- CUDA Toolkit 13.0+ (`nvcc --version`)
- CMake 3.25+ (`cmake --version`)
- Ninja 1.11+ (`ninja --version`)
- Visual Studio 2022/2026 Build Tools (Windows) or GCC 12+ (Linux)
- Transformer Engine 1.5+ (optional, for NVFP4 GEMM)

## Steps

// turbo-all

1. Verify CUDA installation:
```powershell
nvcc --version
```

2. Create build directory and configure CMake:
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89-real;120-real;121-real"
```

3. Build the project:
```powershell
cmake --build build --config Release -j
```

4. Verify the binary was created:
```powershell
ls build/llm_nvfp4*
```

## Architecture-Specific Builds

### Ada Lovelace Only (RTX 40xx / RTX 6000 Ada)
```powershell
cmake -S . -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89-real" -DADA_ONLY=ON
cmake --build build-ada --config Release -j
```

### Blackwell Only (RTX 50xx)
```powershell
cmake -S . -B build-blackwell -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="120-real" -DBLACKWELL_ONLY=ON
cmake --build build-blackwell --config Release -j
```

### GB10 Only (Grace Blackwell Superchip)
```powershell
cmake -S . -B build-gb10 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="121-real" -DGB10_ONLY=ON
cmake --build build-gb10 --config Release -j
```

## Debug Build

```powershell
cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CUDA_ARCHITECTURES="89-real;120-real;121-real" -DENABLE_SANITIZERS=ON
cmake --build build-debug --config Debug -j
```

## Clean Build

```powershell
cmake --build build --target clean
```
