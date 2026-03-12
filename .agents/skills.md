# Skills Reference — Native CUDA Inference

## Overview

Skills are reusable capabilities that agents can invoke. Each skill encapsulates
domain knowledge specific to the CUDA inference engine project.

---

## Skill Catalog

### 1. `cuda-kernel-authoring`

**Description:** Write high-performance CUDA kernels targeting sm_89 / sm_120 / sm_121.

**Key Knowledge:**
- Warp-level primitives (`__shfl_down_sync`, `__ballot_sync`, cooperative groups)
- Shared memory bank conflict avoidance (32-bank, 4-byte stride)
- Register pressure management (`--maxrregcount`, `__launch_bounds__`)
- FP16/BF16 intrinsics (`__half2float`, `__float2half`, `__hmul`, `__hadd`)
- Memory coalescing patterns (128-byte transactions on Ada/Blackwell)
- Tensor Core programming via `mma.sync` PTX or WMMA API

**Architecture-Specific Optimizations:**

| Feature | Ada (sm_89) | Blackwell (sm_120/121) |
|---|---|---|
| Max threads/SM | 1536 | 2048 |
| Shared mem/SM | 100 KB | 228 KB |
| L1 cache/SM | 128 KB | 256 KB |
| Tensor Core gen | 4th gen | 5th gen |
| Native FP4 | ❌ | ✅ (NVFP4) |
| Native FP8 | ✅ | ✅ |
| Warp size | 32 | 32 |

---

### 2. `nvfp4-quantization`

**Description:** Convert model weights from FP16/BF16 to NVFP4 format with block scaling.

**Key Knowledge:**
- NVFP4 format: 1 sign + 2 exponent + 1 mantissa bits
- Block size: 128 elements per FP8 scale factor
- Quantization: absmax per block → normalize → round to nearest NVFP4
- Packing: 2 NVFP4 values per `uint8_t`
- Scale format: FP8 E4M3 (`__nv_fp8_e4m3`)
- Tensor Engine `fp4_quantize()` API

**Fallback for Ada (no NVFP4 hardware):**
- Use FP8 E4M3 quantization instead
- Block size remains 128
- 2x memory vs NVFP4, but ~2x throughput vs FP16

---

### 3. `cublas-gemm-dispatch`

**Description:** Configure and dispatch cuBLAS/cuBLASLt GEMM operations optimally.

**Key Knowledge:**
- `cublasLtMatmul()` for maximum control
- Compute type selection per architecture:
  - Ada: `CUBLAS_COMPUTE_32F` with FP16/FP8 inputs
  - Blackwell: `CUBLAS_COMPUTE_32F` with NVFP4 inputs  
- Workspace allocation (256 MB recommended)
- Heuristic-based algo selection (`cublasLtMatmulAlgoGetHeuristic`)
- Grouped GEMM for batched operations (CUDA 13.2 MXFP8 API)
- Epilogue fusion (bias add, activation, scaling)

---

### 4. `cudnn-attention`

**Description:** Set up cuDNN Flash Attention for multi-head / grouped-query attention.

**Key Knowledge:**
- `cudnnCreateAttnDescriptor` / `cudnnMultiHeadAttnForward`
- Flash Attention v2 via cuDNN 9.0+ graph API
- GQA (Grouped Query Attention) configuration
- Causal masking
- Sliding window attention
- KV cache integration

---

### 5. `curand-sampling`

**Description:** GPU-accelerated random number generation for token sampling.

**Key Knowledge:**
- `curandCreateGenerator(CURAND_RNG_PSEUDO_PHILOX4_32_10)`
- Device-side API: `curand_init()`, `curand_uniform()`
- Top-p (nucleus) sampling on GPU
- Top-k sampling with bitonic sort
- Temperature scaling
- Reproducible sampling with fixed seeds

---

### 6. `cutensor-fusion`

**Description:** Use cuTENSOR for fused tensor operations.

**Key Knowledge:**
- Tensor contraction: `cutensorContraction()`
- Element-wise operations: `cutensorElementwiseBinary/Trinary()`
- Reduction: `cutensorReduction()`
- JIT compilation for custom fusions
- Mixed-precision support
- Up to 64-dimensional tensor support

---

### 7. `memory-arena-design`

**Description:** Design single-allocation VRAM arenas for zero-fragmentation inference.

**Key Knowledge:**
- Single `cudaMalloc` at startup
- Pointer arithmetic for region partitioning
- 256-byte alignment for all sub-allocations
- KV cache sizing formulas:
  ```
  kv_cache = num_layers × 2 × batch × max_seq × num_kv_heads × head_dim × sizeof(half)
  ```
- Ping-pong activation buffers
- Memory budgets per GPU:
  - RTX 4070: 12 GB → ~7B models
  - RTX 4090: 24 GB → ~13B models
  - RTX 6000 Ada: 48 GB → ~30B models
  - RTX 5090: 32 GB → ~20B models
  - GB10: unified memory (shared LPDDR5X)

---

### 8. `multi-arch-compilation`

**Description:** Compile CUDA code for multiple GPU architectures simultaneously.

**Key Knowledge:**
- CMake: `set(CMAKE_CUDA_ARCHITECTURES "89-real;120-real;121-real")`
- NVCC flags: `-gencode arch=compute_89,code=sm_89`
- Fat binary embedding (one binary, multiple GPU targets)
- Runtime architecture detection: `cudaGetDeviceProperties`
- Conditional compilation:
  ```cpp
  #if __CUDA_ARCH__ >= 1200
      // Blackwell-specific code (NVFP4)
  #elif __CUDA_ARCH__ >= 890
      // Ada-specific code (FP8)
  #endif
  ```
- CUDA 13 fatbin compression (`--compress-mode=default`)

---

### 9. `weight-binary-format`

**Description:** Design and parse the raw binary weight format.

**Key Knowledge:**
- Header: `[Magic: 0x4E564650][Version: u32][Num Layers: u32]`
- Layer offsets table: `uint64_t[num_layers * TENSORS_PER_LAYER]`
- Data regions: NVFP4 packed weights + FP8 scales
- Embedding / norm weights: remain FP16 (not quantized)
- Loading: `mmap()` (Linux) / `CreateFileMapping` (Windows)
- Transfer: `cudaMemcpyAsync` with pinned staging or `cudaHostRegister` for zero-copy

---

### 10. `npp-preprocessing`

**Description:** Use NPP for image/signal preprocessing in multimodal extensions.

**Key Knowledge:**
- Image resize/crop: `nppiResize_8u_C3R`
- Color conversion: `nppiRGBToYCbCr_8u_C3R`
- Normalization: `nppiNormalize_32f_C1R`
- Signal filtering: `nppsFilterMedian_32f`
- Batch processing with NPP streams
- Integration with vision encoder pipelines

---

### 11. `cuda-kernels-hf` *(External — HuggingFace)*

**Source:** [github.com/huggingface/kernels](https://github.com/huggingface/kernels)
**Skills.sh:** [skills.sh/huggingface/kernels/cuda-kernels](https://skills.sh/huggingface/kernels/cuda-kernels)
**Install:** `npx skills add https://github.com/huggingface/kernels --skill cuda-kernels`
**Installed at:** `.agents/skills/cuda-kernels-hf/skills/cuda-kernels/`
**SKILL.md:** `.agents/skills/cuda-kernels-hf/skills/cuda-kernels/SKILL.md` (20 KB)

**Description:** Production-grade CUDA kernel patterns for HuggingFace Diffusers & Transformers.
Optimized kernel templates, vectorization patterns, benchmarking framework, and integration
guides for deploying custom CUDA ops on NVIDIA GPUs and the HuggingFace Kernel Hub.

**When This Skill Applies:**
- Writing new CUDA kernels for LLM or diffusion inference
- Optimizing existing kernels for any NVIDIA architecture
- Implementing custom attention, normalization, or activation layers
- Integrating kernels with Transformers models (LLaMA, Mistral, Qwen)
- Integrating kernels with Diffusers pipelines (LTX-Video, Stable Diffusion, FLUX, DiT)
- Debugging kernel performance issues
- Benchmarking kernel performance against baseline PyTorch

**Supported Data Types:**
| Type | Identifier | Use Case |
|---|---|---|
| FP16 | `__half` | Default for inference (**our primary target**) |
| BF16 | `__nv_bfloat16` | Preferred for training |
| FP32 | `float` | Reference / debugging |

**Core Kernel Patterns:**

Vectorized memory access (critical for performance):
```cuda
// BFloat16 vectorization using __nv_bfloat162
const __nv_bfloat162* vec_input = reinterpret_cast<const __nv_bfloat162*>(row_input);
#pragma unroll 4
for (int i = tid; i < vec_hidden; i += stride) {
    __nv_bfloat162 v = vec_input[i];
    float v0 = __bfloat162float(v.x);
    float v1 = __bfloat162float(v.y);
    sum_sq += v0 * v0 + v1 * v1;
}

// FP16 vectorization using __half2
const __half2* vec_input = reinterpret_cast<const __half2*>(row_input);
__half2 v = vec_input[i];

// FP32 vectorization using float4
const float4* vec_input = reinterpret_cast<const float4*>(row_input);
float4 v = vec_input[i];
```

Warp shuffle reductions:
```cuda
template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}
```

Thread configuration:
```cuda
// Element-wise ops (RoPE, GEGLU): 256 threads
constexpr int BLOCK_SIZE = 256;
int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

// Reduction ops (LayerNorm, RMSNorm) with vectorization:
int threads = min(hidden_size / 2, MAX_THREADS);
threads = max(threads, WARP_SIZE);
threads = (threads + 32 - 1) / 32 * 32;  // Round to warp boundary
```

**Kernel-Specific Guidelines (relevant to our project):**

| Kernel | Input Layout | Notes |
|---|---|---|
| **RMSNorm** | `[..., hidden_size]` | Epsilon=1e-6, weight may be None, vectorize with `__half2` for 2.67x speedup |
| **RoPE** | `[batch, seq, heads, head_dim]` | 1D for text, 3D for video |
| **GEGLU** | `[batch, seq, 2*hidden]` → `[batch, seq, hidden]` | Split gate+up, apply GELU |
| **AdaLN** | `norm(x) * weight * (1 + scale) + shift` | Used in DiT blocks |
| **Attention** | Block sizes: M=128, N=64, K=64, NUM_WARPS=8 | TensorCore tile dimensions |

**Benchmark Results (H100 baseline):**
- RMSNorm: **2.67x** average speedup over PyTorch baseline
- Bandwidth: 38% of H100's theoretical 3.35 TB/s
- End-to-end: ~6% video generation speedup (RMSNorm is ~5% of total compute)

**Build System (`build.toml`):**
```toml
[general]
name = "ltx_kernels"
backends = ["cuda"]

[kernel.your_kernel]
backend = "cuda"
src = ["kernel_src/your_kernel.cu"]
cuda-capabilities = ["8.9", "12.0"]
```

**Common Issues:**
- `"NoneType has no attribute contiguous"` → RMSNorm weight is None, create ones
- `isinstance()` not matching → Use `type(module).__name__` instead
- Patching doesn't persist → Inject before `enable_model_cpu_offload()`
- `torch.compile` fails with custom kernels → Requires PyTorch custom op registration

**Reference Files:**
| File | Content |
|---|---|
| `references/kernel-templates.md` | Production kernel templates (~20KB) with vectorized implementations |
| `references/h100-optimization-guide.md` | H100 Hopper (sm_90) deep dive |
| `references/a100-optimization-guide.md` | A100 Ampere (sm_80) deep dive |
| `references/t4-optimization-guide.md` | T4 Turing (sm_75) deep dive |
| `references/huggingface-kernels-integration.md` | Hub kernel loading with `get_kernel()` |
| `references/diffusers-integration.md` | Diffusers pipeline injection patterns |
| `references/transformers-integration.md` | Transformers/LLM integration (~120 lines) |
| `references/troubleshooting.md` | Common issues and solutions |

**Scripts:**
| Script | Purpose |
|---|---|
| `scripts/benchmark_example.py` | End-to-end benchmark — **START HERE** |
| `scripts/benchmark_rmsnorm.py` | Isolated RMSNorm micro-benchmark |
| `scripts/ltx_kernel_injection_example.py` | Minimal diffusers integration (~150 lines) |
| `scripts/transformers_injection_example.py` | Minimal transformers integration (~120 lines) |
| `scripts/huggingface_kernels_example.py` | HuggingFace Kernels Hub `get_kernel()` example |

---

### 12. `cuda-ptx-isa` *(External — PTX ISA + CUDA API Reference)*

**Source:** [github.com/technillogue/ptx-isa-markdown](https://github.com/technillogue/ptx-isa-markdown)
**Skills.sh:** [skills.sh/technillogue/ptx-isa-markdown/cuda](https://skills.sh/technillogue/ptx-isa-markdown/cuda)
**Install:** `npx skills add https://github.com/technillogue/ptx-isa-markdown --skill cuda`
**Installed at:** `.agents/skills/cuda-ptx-isa/cuda_skill/`
**SKILL.md:** `.agents/skills/cuda-ptx-isa/cuda_skill/SKILL.md` (10 KB)
**Total size:** ~4.2 MB (2.3 MB PTX + 0.9 MB Runtime + 0.8 MB Driver + guides)

**Description:** Complete NVIDIA PTX ISA 9.1, CUDA Runtime API 13.1, and CUDA Driver API 13.1
documentation converted to searchable markdown. Provides an AI-agent-friendly reference
for instruction-level optimization, TensorCore programming, profiling, and debugging.

**Core Philosophy:**
> "**Measure before guessing.** GPU performance is deeply counterintuitive. Profile first, hypothesize second, change third, verify fourth."
>
> "**Small, isolated changes.** CUDA bugs compound. Make one change, test it, commit it."
>
> "**printf is your strongest tool.** When debuggers fail, printf in device code reveals truth."
>
> "**Sometimes, stare at the diff.** Minimize the diff, read it carefully, see the bug."

**Documentation Coverage:**

| Documentation | Files | Size | Content |
|---|---|---|---|
| **PTX ISA 9.1** | 405 files | 2.3 MB | Complete instruction set, TensorCore Gen5 (WGMMA, TMA, swizzling), memory model |
| **CUDA Runtime API 13.1** | 107 files | 0.9 MB | 41 API modules, 66 data structures (`cudaDeviceProp`, `cudaMemcpy3DParms`, etc.) |
| **CUDA Driver API 13.1** | 128 files | 0.8 MB | 50 API modules, 80 data structures (`CUdevice`, `CUcontext`, launch params) |

**Debugging Workflow (directly applicable to our project):**

1. **Reproduce minimally** — Isolate failing kernel with smallest input
2. **Add printf** — Before any tool, trace execution in device code:
   ```cuda
   __global__ void myKernel(float* data, int n) {
       int idx = blockIdx.x * blockDim.x + threadIdx.x;
       if (idx == 0) printf("Kernel launched, n=%d, data[0]=%f\n", n, data[0]);
   }
   ```
3. **Run compute-sanitizer:**
   ```bash
   compute-sanitizer --tool memcheck ./program      # Memory errors
   compute-sanitizer --tool racecheck ./program     # Race conditions
   compute-sanitizer --tool initcheck ./program     # Uninitialized memory
   ```
4. **If stuck, cuda-gdb non-interactively:**
   ```bash
   cuda-gdb -batch -ex "run" -ex "bt" ./program
   ```
5. **When tools fail** — Minimize the diff between working and broken code. Read it.

> **Gotcha:** `"Invalid shared write... out of bounds"` usually means insufficient dynamic
> shared memory allocation in `<<<grid, block, smem_size>>>`, not wrong array indexing.

**Performance Investigation Steps:**

1. **Establish baseline** — Time the operation, record it
2. **Profile with nsys** — Get timeline, identify which kernels matter
3. **Deep-dive with ncu** — Analyze specific bottleneck kernels
4. **Hypothesize** — Based on metrics, form a specific hypothesis
5. **Change one thing** — Single targeted change
6. **Verify** — Re-profile, confirm improvement
7. **Repeat**

```bash
# nsys — "Where is time being spent?"
nsys profile -o report ./llm_nvfp4 --weights model.bin --prompt "Test" --max-tokens 5
nsys stats report.nsys-rep --report cuda_gpu_kern_sum

# ncu — "Why is this kernel slow?"
ncu --kernel-name "rmsnorm_kernel" -o report ./llm_nvfp4 --weights model.bin --prompt "Test"
ncu --set full ./llm_nvfp4 --weights model.bin --prompt "Test" --max-tokens 5
```

**Common Performance Patterns:**

| Symptom | Likely Cause | Investigation |
|---|---|---|
| Low GPU utilization | Kernel launch overhead, CPU bottleneck | nsys timeline — look for gaps |
| Memory bound | Poor access patterns, low cache hit | ncu memory section — check coalescing |
| Compute bound but slow | Low occupancy, register pressure | ncu occupancy — reduce registers |
| Lots of small kernels | Launch overhead dominates | nsys timeline — consider fusion |
| High memcpy time | Excessive H2D/D2H transfers | nsys `cuda_gpu_mem` — batch transfers |
| Most cycles stalled | Bank conflicts, memory stalls | ncu SchedulerStatistics — check shared mem |
| High sectors/request | Poor coalescing (>4 sectors/req) | ncu memory metrics — use vectorized loads |

> **Warning:** ncu expert system recommendations can be misleading. Always verify
> with actual metrics. Scale matters — optimizations that help at large scale can hurt
> at small scale. Profile at your *actual* problem size.

**NVTX Instrumentation (for our engine):**
```cuda
#include <nvtx3/nvToolsExt.h>
nvtxRangePush("RMSNorm Layer 5");
launch_rmsnorm(input, weight, output, ...);
nvtxRangePop();
// Compile: -lnvToolsExt | Profile: nsys profile --trace=cuda,nvtx
```

**Compilation Reference:**
```bash
# Debug build
nvcc -g -G -lineinfo -O0 program.cu -o program_debug

# Release build (always use -lineinfo for profiling)
nvcc -O3 -lineinfo program.cu -o program

# Architecture-specific
nvcc -arch=sm_89 program.cu -o program   # Ada Lovelace
nvcc -arch=sm_120 program.cu -o program  # Blackwell
nvcc -arch=sm_121 program.cu -o program  # GB10

# Generate PTX (inspect intermediate representation)
nvcc -ptx program.cu

# Verbose compilation (see register usage per kernel)
nvcc --ptxas-options=-v program.cu

# Binary inspection
cuobjdump -ptx ./llm_nvfp4     # Dump PTX
cuobjdump -sass ./llm_nvfp4    # Dump SASS assembly
```

**Checklist Before Optimizing:**
- [ ] Established reproducible baseline timing
- [ ] Profiled with nsys to identify hotspots
- [ ] Know which kernel(s) dominate runtime
- [ ] Profiled target kernel with ncu
- [ ] Identified specific bottleneck (memory? compute? latency?)
- [ ] Formed specific, testable hypothesis
- [ ] Plan to change **ONE** thing

**Reference Files:**
| Guide | Purpose |
|---|---|
| `references/ptx-isa.md` | PTX instruction search guide & examples |
| `references/cuda-runtime.md` | Runtime API navigation & grep patterns |
| `references/cuda-driver.md` | Driver API navigation & grep patterns |
| `references/nsys-guide.md` | Nsight Systems timeline analysis workflows |
| `references/ncu-guide.md` | Nsight Compute metrics, roofline, occupancy interpretation |
| `references/debugging-tools.md` | `compute-sanitizer`, `cuda-gdb`, `cuobjdump` detailed usage |
| `references/performance-traps.md` | Bank conflicts, memory coalescing, scale-dependent traps |
| `references/nvtx-patterns.md` | NVTX ranges, colors, and analysis workflows |

**Search Examples:**
```bash
# Find WGMMA register fragments (TensorCore Gen5 for Blackwell sm_120)
grep -r "register fragment" .agents/skills/cuda-ptx-isa/cuda_skill/references/ptx-docs/9-instruction-set/ | grep -i wgmma

# Look up cudaDeviceProp fields (used in gpu_targets.h detection)
cat .agents/skills/cuda-ptx-isa/cuda_skill/references/cuda-runtime-docs/data-structures/structcudadeviceprop.md

# Find cudaMemcpyAsync details (used in weight_loader.cu)
grep -A 20 "cudaMemcpyAsync" .agents/skills/cuda-ptx-isa/cuda_skill/references/cuda-runtime-docs/modules/group__cudart__memory.md

# Find context creation in Driver API
grep -A 20 "cuCtxCreate" .agents/skills/cuda-ptx-isa/cuda_skill/references/cuda-driver-docs/modules/group__cuda__ctx.md

# Look up all swizzling modes (for shared memory optimization)
find .agents/skills/cuda-ptx-isa/cuda_skill/references/ptx-docs -name "*swizzl*"

# Search for any PTX instruction
grep -r "mbarrier.init" .agents/skills/cuda-ptx-isa/cuda_skill/references/ptx-docs/

# Find stream API docs (for our async pipeline)
grep -r "cudaStreamSynchronize" .agents/skills/cuda-ptx-isa/cuda_skill/references/cuda-runtime-docs/
```

**Use Cases for Our Project:**
- **Kernel optimization** — Look up PTX for `__shfl_down_sync`, warp intrinsics
- **Memory model** — Understand coalescing patterns for our weight loader
- **TensorCore Gen5** — WGMMA/TMA docs for Blackwell sm_120 NVFP4 kernels
- **Runtime API** — Error code lookup, `cudaDeviceProp` fields for `gpu_targets.h`
- **Driver API** — Virtual memory APIs for future unified memory on GB10
- **Profiling** — nsys/ncu workflows for benchmarking against llama.cpp

---

## Skill Composition

Agents compose skills to accomplish complex tasks:

| Task | Skills Used | Project Relevance |
|---|---|---|
| **Implement transformer layer** | cuda-kernel-authoring + cublas-gemm-dispatch + cudnn-attention + cuda-kernels-hf | Core forward pass in `llm_engine.cu` |
| **Prepare model weights** | nvfp4-quantization + weight-binary-format | `scripts/prepare_weights.py` pipeline |
| **Build for all GPUs** | multi-arch-compilation + memory-arena-design | `CMakeLists.txt` CUDA 13 fat binary |
| **Add sampling** | curand-sampling + cuda-kernel-authoring | `src/kernels/sampling.cuh` top-p/top-k |
| **Optimize fused ops** | cutensor-fusion + cuda-kernel-authoring + cuda-ptx-isa | Fused RMSNorm + GEMM, attention + MLP |
| **Add vision support** | npp-preprocessing + cutensor-fusion | Future multimodal extension |
| **Profile & debug kernels** | cuda-ptx-isa (nsys/ncu) + cuda-kernels-hf (benchmarks) | Performance validation vs llama.cpp |
| **Write inline PTX** | cuda-ptx-isa (PTX ISA 9.1) | Custom tensor core instructions |
| **TensorCore programming** | cuda-ptx-isa (WGMMA/TMA) + cuda-kernel-authoring | Blackwell sm_120 NVFP4 kernels |
| **HuggingFace Hub kernels** | cuda-kernels-hf (kernel-builder + `get_kernel()`) | Optional kernel distribution |
| **Debug segfaults** | cuda-ptx-isa (compute-sanitizer + cuda-gdb) | Kernel memory errors, race conditions |
| **Optimize memory access** | cuda-kernels-hf (vectorization) + cuda-ptx-isa (coalescing) | Weight loading, activation access |
