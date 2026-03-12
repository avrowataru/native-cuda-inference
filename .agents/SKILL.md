---
name: cuda-inference-engine
description: Skills and agent configuration for the Native CUDA LLM Inference Engine project
---

# CUDA Inference Engine — Skill Guide

## Overview

This project is a **zero-overhead, bare-metal LLM inference engine** written in pure CUDA C++.
It targets three NVIDIA GPU architectures via CUDA 13:

| Architecture | SM | GPUs | Best Precision |
|---|---|---|---|
| Ada Lovelace | sm_89 | RTX 40xx, RTX 6000 Ada | FP8 |
| Blackwell | sm_120 | RTX 50xx | NVFP4 |
| GB10 | sm_121 | Grace Blackwell Superchip | NVFP4 |

## Key Design Principles

1. **Zero Abstraction** — No Python, no PyTorch, no framework overhead
2. **Memory-First** — Single `cudaMalloc` arena, no runtime allocation
3. **Statically Compiled** — Forward pass hardcoded at compile time
4. **Raw Binary Weights** — Memory-mapped `.bin` files with `0x4E564650` magic
5. **Multi-Architecture** — Fat binary with sm_89, sm_120, sm_121 targets

## NVIDIA Library Stack

All initialized in `src/library_init.cu`:

- **cuBLAS/cuBLASLt** — GEMM operations (QKV, MLP projections, LM head)
- **cuDNN** — Flash Attention, normalization
- **cuRAND** — Philox 4x32-10 RNG for token sampling
- **cuSOLVER** — Dense/sparse solvers (future)
- **cuSPARSE** — Sparse ops (future MoE routing)
- **cuTENSOR** — Tensor fusion (optional)
- **NPP** — Signal/image preprocessing (multimodal extension)
- **Transformer Engine** — NVFP4 tensor core GEMM (Blackwell only)

## How to Work on This Project

### Adding a New Kernel
1. Create `src/kernels/your_kernel.cuh`
2. Write `__global__` kernel + `launch_*()` wrapper function
3. Add a unit test in `tests/test_kernels.cu`
4. Include the header in `src/llm_engine.cu`

### Modifying the Build
1. Edit `CMakeLists.txt`
2. Test with: `cmake -S . -B build -G Ninja && cmake --build build`
3. For single architecture: add `-DCMAKE_CUDA_ARCHITECTURES="89-real"`

### Preparing Model Weights
1. Run: `python scripts/prepare_weights.py --model <dir> --output <dir> --format nvfp4|fp8|fp16`
2. Validate: `python scripts/validate_weights.py --weights <file>`

### Workflows
Use slash commands:
- `/build` — Compile for all architectures
- `/prepare-weights` — Convert HuggingFace models
- `/benchmark` — Performance testing
- `/test` — Run test suite

## File Map

| File | Purpose |
|---|---|
| `include/gpu_targets.h` | GPU detection, architecture features, memory profiles |
| `include/types.h` | Core types, error macros, DeviceMemory struct |
| `include/cublas_wrapper.h` | cuBLAS GEMM dispatch |
| `src/main.cu` | Entry point, CLI parsing |
| `src/llm_engine.cu` | Transformer forward pass |
| `src/memory_manager.cu` | VRAM arena allocator |
| `src/weight_loader.cu` | Binary weight loader (mmap/CreateFileMapping) |
| `src/library_init.cu` | Library handle lifecycle |
| `src/kernels/*.cuh` | Custom CUDA kernels |
