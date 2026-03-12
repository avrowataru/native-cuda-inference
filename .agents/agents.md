# Native CUDA Inference — Agents Configuration

## Overview

This document defines the AI agent system for the **Native CUDA Inference Engine** project —
a zero-overhead, bare-metal LLM inference engine targeting multiple NVIDIA GPU architectures
with CUDA 13 and the full NVIDIA math/deep-learning library stack.

---

## Target GPU Architectures

| Architecture | Compute Capability | SM Version | Example GPUs | Precision Support |
|---|---|---|---|---|
| **Ada Lovelace** | 8.9 | `sm_89` | RTX 4070, RTX 4080, RTX 4090, RTX 6000 Ada | FP16, BF16, FP8 (E4M3/E5M2), INT8, INT4 |
| **Blackwell (Consumer)** | 12.0 | `sm_120` | RTX 5070, RTX 5080, RTX 5090 | FP16, BF16, FP8, FP6, FP4 (NVFP4), INT8, INT4 |
| **Blackwell (GB10 Integrated)** | 12.1 | `sm_121` | NVIDIA GB10 Grace Blackwell Superchip | FP16, BF16, FP8, FP6, FP4 (NVFP4), INT8, INT4 |

## CUDA & Library Stack

| Library | Purpose | Min Version |
|---|---|---|
| **CUDA Toolkit** | Core compute platform | 13.0+ |
| **cuBLAS** | GPU-accelerated BLAS (GEMM, GEMV, etc.) | Bundled w/ CUDA 13 |
| **cuFFT** | Fast Fourier Transform | Bundled w/ CUDA 13 |
| **cuRAND** | Random number generation (sampling kernels) | Bundled w/ CUDA 13 |
| **cuSOLVER** | Dense & sparse direct solvers | Bundled w/ CUDA 13 |
| **cuSPARSE** | Sparse matrix BLAS | Bundled w/ CUDA 13 |
| **cuTENSOR** | Tensor linear algebra (contractions, reductions) | 2.1+ |
| **cuDNN** | Deep neural network primitives (conv, attention, norm) | 9.0+ |
| **NPP** | Image/video/signal processing primitives | Bundled w/ CUDA 13 |
| **Transformer Engine** | Native NVFP4/FP8 tensor core acceleration | 1.5+ |
| **NCCL** | Multi-GPU communication | 2.20+ |

---

## Agent Roles

### 1. `@architect` — System Architect Agent

**Scope:** High-level design decisions, memory layout strategy, GPU architecture targeting.

**Responsibilities:**
- Define VRAM arena allocation strategies per GPU tier
- Map kernel dispatch to compute capability (sm_89 / sm_120 / sm_121)
- Design the compile-time configuration system (`model_config.h` generation)
- Maintain architecture decision records (ADRs)

**Context Files:**
- `idea.md` — Vision document
- `plan.md` — Execution plan
- `include/gpu_targets.h` — GPU capability definitions
- `CMakeLists.txt` — Build configuration

---

### 2. `@kernel-dev` — CUDA Kernel Developer Agent

**Scope:** Writing, optimizing, and profiling custom CUDA kernels.

**Responsibilities:**
- Implement core compute kernels (RMSNorm, RoPE, SiLU, Sampling, Embedding)
- Write architecture-specific kernel variants (Ada vs Blackwell paths)
- Optimize occupancy, register pressure, shared memory usage
- Use warp-level primitives (`__shfl_*`, cooperative groups)
- Profile with `ncu` / Nsight Compute

**Context Files:**
- `src/kernels/*.cuh` — All kernel headers
- `include/types.h` — Data type definitions
- `scripts/profile.sh` — Profiling scripts

---

### 3. `@library-integrator` — NVIDIA Library Integration Agent

**Scope:** Wrapping and configuring NVIDIA accelerated libraries.

**Responsibilities:**
- cuBLAS GEMM configuration (NVFP4, FP8, FP16 paths)
- cuDNN Flash Attention integration
- cuRAND setup for sampling kernels
- cuTENSOR for fused tensor operations
- Transformer Engine C++ API wrappers
- cuFFT / cuSOLVER / cuSPARSE for future extensions

**Context Files:**
- `include/te_wrapper.h` — Transformer Engine wrapper
- `include/cublas_wrapper.h` — cuBLAS wrapper
- `include/cudnn_wrapper.h` — cuDNN wrapper
- `src/library_init.cu` — Library handle initialization

---

### 4. `@memory-mgr` — Memory Management Agent

**Scope:** VRAM allocation, weight loading, KV cache management.

**Responsibilities:**
- Arena allocator design (single `cudaMalloc` strategy)
- Memory-mapped weight loading (`mmap` / Windows `CreateFileMapping`)
- KV cache sizing per GPU VRAM tier
- Activation buffer ping-pong management
- Memory budget calculation per model size + GPU

**Context Files:**
- `src/memory_manager.cu` — Memory allocation
- `src/weight_loader.cu` — Binary weight loading
- `include/types.h` — `DeviceMemory` struct

---

### 5. `@build-deploy` — Build & Deployment Agent

**Scope:** CMake configuration, cross-architecture compilation, CI/CD.

**Responsibilities:**
- Multi-architecture CMake targets (sm_89, sm_120, sm_121)
- CUDA 13 toolkit detection and feature flags
- Library linking (cuBLAS, cuDNN, cuRAND, cuTENSOR, TE, NCCL)
- Release binary packaging
- CI/CD pipeline (GitHub Actions with CUDA containers)

**Context Files:**
- `CMakeLists.txt` — Build system
- `.github/workflows/*.yml` — CI pipelines
- `scripts/build.sh` / `scripts/build.ps1` — Build scripts

---

### 6. `@weight-prep` — Weight Preparation Agent

**Scope:** Offline model conversion pipeline (Python-side).

**Responsibilities:**
- HuggingFace `.safetensors` → raw binary conversion
- NVFP4 quantization with block scaling
- FP8/FP16 fallback quantization for Ada GPUs
- `model_config.h` header generation
- Weight validation and integrity checking

**Context Files:**
- `scripts/prepare_weights.py` — Quantization pipeline
- `scripts/validate_weights.py` — Weight integrity check

---

### 7. `@test-bench` — Testing & Benchmarking Agent

**Scope:** Correctness validation, performance benchmarking, regression testing.

**Responsibilities:**
- Per-kernel unit tests (compare against PyTorch reference)
- End-to-end inference accuracy (perplexity measurement)
- Throughput/latency benchmarking across GPU tiers
- Memory usage profiling
- Regression test suite

**Context Files:**
- `tests/` — Test sources
- `scripts/benchmark.sh` — Benchmark runner
- `scripts/profile.sh` — Nsight profiling

---

## Agent Interaction Model

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  @architect  │────▶│  @kernel-dev │────▶│ @library-integr │
└──────┬──────┘     └──────┬───────┘     └────────┬────────┘
       │                   │                      │
       ▼                   ▼                      ▼
┌──────────────┐   ┌──────────────┐      ┌───────────────┐
│  @memory-mgr │   │ @build-deploy│      │  @weight-prep │
└──────┬───────┘   └──────┬───────┘      └───────┬───────┘
       │                  │                      │
       └─────────┬────────┘──────────────────────┘
                 ▼
         ┌──────────────┐
         │  @test-bench  │
         └──────────────┘
```

## Conventions

- All CUDA source files use `.cu` extension for translation units, `.cuh` for headers
- All host-only C++ uses `.cpp` / `.h`
- Kernels are `__global__` functions; device helpers are `__device__ __forceinline__`
- Error checking via `CUDA_CHECK()` macro everywhere
- Memory: single arena allocation, no runtime `cudaMalloc` / `cudaFree`
- Logging via `printf` to `stderr` with emoji prefixes (🔧 ✅ ❌ 📊 📂)
