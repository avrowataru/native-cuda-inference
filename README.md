# Native CUDA LLM Inference Engine

> Zero-overhead, bare-metal LLM inference targeting NVIDIA Ada Lovelace, Blackwell, and GB10 GPUs with CUDA 13

[![Build](https://img.shields.io/badge/CUDA-13.0+-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Overview

A production-grade LLM inference engine written in pure CUDA C++ that eliminates all framework overhead. By writing directly in `.cu` files and leveraging the full NVIDIA library stack, we achieve theoretical maximum throughput on modern GPUs.

### Key Targets

| Metric | Target |
|--------|--------|
| **Time-to-First-Token** | <5ms (7B) / <10ms (70B) |
| **Throughput** | 200+ tok/s (7B) / 80+ tok/s (70B) |
| **Cold Start** | <1 second |
| **Binary Size** | <100 MB |
| **Framework Overhead** | Zero |

## Supported GPUs

| Architecture | Compute | GPUs | Precision | Status |
|---|---|---|---|---|
| **Ada Lovelace** | sm_89 | RTX 4070/4080/4090, RTX 6000 Ada | FP8, FP16 | 🟡 In Progress |
| **Blackwell** | sm_120 | RTX 5070/5080/5090 | NVFP4, FP8, FP16 | 🟡 In Progress |
| **GB10** | sm_121 | Grace Blackwell Superchip | NVFP4, FP8, FP16 | 🟡 In Progress |

## NVIDIA Library Stack

All libraries are integrated and initialized at startup:

| Library | Purpose |
|---|---|
| **cuBLAS / cuBLASLt** | GPU-accelerated GEMM with heuristic algo selection |
| **cuDNN** | Flash Attention, normalization primitives |
| **cuRAND** | GPU-side random number generation for sampling |
| **cuSOLVER** | Dense & sparse direct solvers |
| **cuSPARSE** | Sparse matrix BLAS operations |
| **cuTENSOR** | Tensor contractions, reductions, element-wise ops |
| **NPP** | Image/signal preprocessing for multimodal |
| **Transformer Engine** | Native NVFP4/FP8 tensor core acceleration |
| **NCCL** | Multi-GPU communication (planned) |

## Quick Start

### Prerequisites

- CUDA Toolkit 13.0+
- CMake 3.25+
- Ninja 1.11+
- Windows: Visual Studio 2022/2026 Build Tools
- Linux: GCC 12+ or Clang 17+

### Build

```bash
# All architectures (fat binary)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Ada only (smaller binary)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DADA_ONLY=ON

# Blackwell only
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBLACKWELL_ONLY=ON
```

### Prepare Weights

```bash
# Install Python dependencies
pip install torch safetensors tqdm

# Convert HuggingFace model to raw binary
python scripts/prepare_weights.py \
    --model ./models/llama-3.1-7b \
    --output ./nvfp4_weights/llama-3.1-7b \
    --format nvfp4
```

### Run Inference

```bash
./build/llm_nvfp4 \
    --weights ./nvfp4_weights/llama-3.1-7b/weights.bin \
    --prompt "The future of AI is" \
    --max-tokens 100 \
    --temperature 0.7
```

## Project Structure

```
native-cuda-inference/
├── .agents/                    # AI agent configuration
│   ├── agents.md               # Agent role definitions
│   ├── skills.md               # Reusable capability catalog
│   └── workflows/              # Development workflows
│       ├── build.md            # /build — compilation
│       ├── prepare-weights.md  # /prepare-weights — quantization
│       ├── benchmark.md        # /benchmark — performance testing
│       └── test.md             # /test — correctness validation
├── .github/workflows/          # CI/CD pipelines
│   ├── build.yml               # Multi-arch build matrix
│   └── weights.yml             # Weight preparation pipeline
├── include/                    # Header files
│   ├── gpu_targets.h           # GPU architecture definitions & detection
│   ├── types.h                 # Core types, error macros, memory layout
│   ├── model_config.h          # Model architecture constants (template)
│   ├── cublas_wrapper.h        # cuBLAS/cuBLASLt GEMM wrapper
│   ├── cudnn_wrapper.h         # cuDNN attention wrapper
│   └── te_wrapper.h            # Transformer Engine NVFP4 wrapper
├── src/                        # CUDA source files
│   ├── main.cu                 # Entry point, CLI, orchestration
│   ├── llm_engine.cu           # Transformer forward pass
│   ├── memory_manager.cu       # VRAM arena allocator
│   ├── weight_loader.cu        # Binary weight loader (mmap)
│   ├── library_init.cu         # NVIDIA library initialization
│   └── kernels/                # Custom CUDA kernels
│       ├── embedding.cuh       # Token embedding lookup
│       ├── rmsnorm.cuh         # RMS normalization
│       ├── rope.cuh            # Rotary position embedding
│       ├── attention.cuh       # KV cache management
│       ├── mlp.cuh             # SiLU, SwiGLU activation
│       └── sampling.cuh        # Temperature, top-k, top-p sampling
├── tests/                      # Test suite
│   ├── test_kernels.cu         # Kernel unit tests
│   ├── test_memory.cu          # Memory management tests
│   └── test_integration.cu     # End-to-end integration tests
├── scripts/                    # Python utilities
│   ├── prepare_weights.py      # Weight quantization pipeline
│   └── validate_weights.py     # Weight file validation
├── CMakeLists.txt              # Build configuration
├── idea.md                     # Architecture vision document
├── plan.md                     # Detailed execution plan
└── README.md                   # This file
```

## Architecture

### Memory Model

Single `cudaMalloc` arena allocation at startup — no runtime allocation:

```
┌─────────────────────────────────────────────────┐
│                 VRAM Arena                       │
├──────────┬───────┬──────┬──────┬────┬────┬──────┤
│ Weights  │Scales │Embed │Norms │ KV │Act │Logits│
│ (NVFP4)  │(FP8)  │(FP16)│(FP16)│Cache│A/B │      │
└──────────┴───────┴──────┴──────┴────┴────┴──────┘
```

### Precision Dispatch

The engine automatically selects the optimal precision for the detected GPU:

- **Blackwell/GB10**: NVFP4 → 4x memory savings, 5th-gen tensor cores
- **Ada Lovelace**: FP8 → 2x memory savings, 4th-gen tensor cores
- **Fallback**: FP16 → Universal compatibility

### Forward Pass Pipeline

```
Input → Embedding → [RMSNorm → QKV (GEMM) → RoPE → Attention → Output (GEMM) → RMSNorm → MLP (GEMM)] × N → Final Norm → LM Head → Sampling → Token
```

## Development

### Run Tests

```bash
cmake --build build --target test_kernels
./build/test_kernels
```

### Profile

```bash
ncu --set full ./build/llm_nvfp4 --weights model.bin --prompt "Test" --max-tokens 5
nsys profile ./build/llm_nvfp4 --weights model.bin --prompt "Test" --max-tokens 5
```

## License

MIT
