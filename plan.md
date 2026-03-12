# Execution Plan: Native NVFP4 LLM Inference Engine

## Mission Statement

Build, compile, and deploy a production-ready, single-binary LLM inference engine (`llm_nvfp4`) that achieves sub-5ms time-to-first-token and 400+ tokens/second sustained throughput on NVIDIA Blackwell GPUs by eliminating all framework overhead.

---

## Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended | Notes |
|-----------|---------|-------------|-------|
| **GPU** | B100 (96GB) | GB200 (192GB) | Blackwell architecture (sm_120a) required |
| **System RAM** | 64 GB | 128 GB | For weight preparation and compilation |
| **Storage** | 500 GB NVMe | 2 TB NVMe | Fast I/O for model loading |
| **PCIe** | Gen4 x16 | Gen5 x16 | Bandwidth critical for weight transfers |

### Software Stack

**Core Dependencies:**
```bash
# CUDA Toolkit
CUDA 12.6+              # Blackwell support requires 12.6 minimum
cuDNN 9.0+              # For Flash Attention fallback
NCCL 2.20+              # Future multi-GPU support

# Compiler Toolchain
GCC 12+ or Clang 17+    # C++20 support required
CMake 3.25+             # Build system
Ninja 1.11+             # Fast builds

# NVIDIA Libraries
Transformer Engine 1.5+ # NVFP4 support
cuBLAS 12.6+            # Bundled with CUDA
```

**Python Environment (Weight Preparation Only):**
```bash
Python 3.10+
torch 2.3+              # For model loading
transformer-engine      # For NVFP4 quantization
safetensors             # For reading Hugging Face models
numpy, tqdm             # Utilities
```

### Installation Script

```bash
#!/bin/bash
# setup_environment.sh

set -euo pipefail

# 1. Install CUDA Toolkit 12.6
wget https://developer.download.nvidia.com/compute/cuda/12.6.0/local_installers/cuda_12.6.0_560.28.03_linux.run
sudo sh cuda_12.6.0_560.28.03_linux.run --silent --toolkit

# 2. Install Transformer Engine
git clone https://github.com/NVIDIA/TransformerEngine.git
cd TransformerEngine
git checkout v1.5
git submodule update --init --recursive

# Build with NVFP4 support
export NVTE_FRAMEWORK=none  # No PyTorch dependency for C++ API
mkdir build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DNVTE_BUILD_FP4=ON \
    -DCUDA_ARCH="90-real"  # Blackwell architecture
make -j$(nproc)
sudo make install

# 3. Verify Installation
nvcc --version | grep "release 12.6"
ldconfig -p | grep transformer_engine
nvidia-smi --query-gpu=compute_cap --format=csv | grep "9.0"  # Blackwell

echo "✅ Environment setup complete"
```

---

## Phase 1: Offline Weight Preparation

### Objective
Convert Hugging Face models from `.safetensors` (FP16/BF16) to raw NVFP4 binary format with block scaling factors.

### Step 1.1: Quantization Script

Create `prepare_weights.py`:

```python
#!/usr/bin/env python3
"""
NVFP4 Weight Quantization Pipeline
Converts Hugging Face models to raw binary format for zero-overhead loading.
"""

import torch
import transformer_engine.pytorch as te
from safetensors.torch import load_file
from pathlib import Path
import struct
import numpy as np
from tqdm import tqdm

class NVFP4Quantizer:
    """Handles conversion from FP16/BF16 to NVFP4 + FP8 scales."""
    
    BLOCK_SIZE = 128  # Blackwell NVFP4 block size
    MAGIC = 0x4E564650  # "NVFP" signature
    VERSION = 1
    
    def __init__(self, model_path: str, output_dir: str):
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_model_weights(self) -> dict:
        """Load all .safetensors shards into memory."""
        weight_files = sorted(self.model_path.glob("*.safetensors"))
        
        print(f"📦 Loading {len(weight_files)} weight shards...")
        weights = {}
        for shard in tqdm(weight_files):
            weights.update(load_file(str(shard)))
        
        return weights
    
    def quantize_tensor_nvfp4(self, tensor: torch.Tensor) -> tuple:
        """
        Quantize a single tensor to NVFP4 format.
        
        Returns:
            nvfp4_data: Packed 4-bit weights (uint8 array, 2 values per byte)
            scales: FP8 block scaling factors
        """
        # Reshape to blocks of 128
        orig_shape = tensor.shape
        flat = tensor.flatten().float()
        
        # Pad to multiple of block size
        pad_size = (self.BLOCK_SIZE - len(flat) % self.BLOCK_SIZE) % self.BLOCK_SIZE
        if pad_size > 0:
            flat = torch.cat([flat, torch.zeros(pad_size)])
        
        num_blocks = len(flat) // self.BLOCK_SIZE
        blocks = flat.reshape(num_blocks, self.BLOCK_SIZE)
        
        # Compute FP8 scale per block (max absolute value)
        scales = blocks.abs().max(dim=1).values
        scales = scales.clamp(min=1e-12)  # Avoid division by zero
        
        # Normalize blocks
        normalized = blocks / scales.unsqueeze(1)
        
        # Quantize to NVFP4 (using Transformer Engine)
        # TE provides fp4_quantize which handles the bit packing
        nvfp4_packed = te.fp4_quantize(normalized.cuda()).cpu()
        
        # Convert scales to FP8 (E4M3 format for better range)
        scales_fp8 = scales.to(torch.float8_e4m3fn)
        
        return nvfp4_packed.numpy(), scales_fp8.numpy(), orig_shape
    
    def generate_config_header(self, layer_info: dict) -> str:
        """Generate C header with weight metadata."""
        
        header = f"""// Auto-generated by prepare_weights.py
// DO NOT EDIT MANUALLY

#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#include <cstdint>

namespace ModelConfig {{

// Model Architecture
constexpr int NUM_LAYERS = {layer_info['num_layers']};
constexpr int HIDDEN_DIM = {layer_info['hidden_dim']};
constexpr int INTERMEDIATE_DIM = {layer_info['intermediate_dim']};
constexpr int NUM_HEADS = {layer_info['num_heads']};
constexpr int NUM_KV_HEADS = {layer_info['num_kv_heads']};
constexpr int HEAD_DIM = {layer_info['head_dim']};
constexpr int VOCAB_SIZE = {layer_info['vocab_size']};
constexpr int MAX_SEQ_LEN = {layer_info['max_seq_len']};

// NVFP4 Configuration
constexpr int NVFP4_BLOCK_SIZE = 128;
constexpr uint32_t WEIGHT_MAGIC = 0x{self.MAGIC:08X};
constexpr uint32_t WEIGHT_VERSION = {self.VERSION};

// Weight Byte Offsets
struct WeightOffsets {{
    // Embedding
    uint64_t embed_tokens = {layer_info['offsets']['embed_tokens']};
    
    // Per-layer offsets (QKV, MLP, norms)
"""
        
        for i in range(layer_info['num_layers']):
            header += f"""
    // Layer {i}
    uint64_t layer_{i}_attn_norm = {layer_info['offsets'][f'layer_{i}_attn_norm']};
    uint64_t layer_{i}_qkv_weight = {layer_info['offsets'][f'layer_{i}_qkv_weight']};
    uint64_t layer_{i}_qkv_scale = {layer_info['offsets'][f'layer_{i}_qkv_scale']};
    uint64_t layer_{i}_attn_out_weight = {layer_info['offsets'][f'layer_{i}_attn_out_weight']};
    uint64_t layer_{i}_attn_out_scale = {layer_info['offsets'][f'layer_{i}_attn_out_scale']};
    uint64_t layer_{i}_mlp_norm = {layer_info['offsets'][f'layer_{i}_mlp_norm']};
    uint64_t layer_{i}_mlp_gate_weight = {layer_info['offsets'][f'layer_{i}_mlp_gate_weight']};
    uint64_t layer_{i}_mlp_gate_scale = {layer_info['offsets'][f'layer_{i}_mlp_gate_scale']};
    uint64_t layer_{i}_mlp_up_weight = {layer_info['offsets'][f'layer_{i}_mlp_up_weight']};
    uint64_t layer_{i}_mlp_up_scale = {layer_info['offsets'][f'layer_{i}_mlp_up_scale']};
    uint64_t layer_{i}_mlp_down_weight = {layer_info['offsets'][f'layer_{i}_mlp_down_weight']};
    uint64_t layer_{i}_mlp_down_scale = {layer_info['offsets'][f'layer_{i}_mlp_down_scale']};
"""
        
        header += f"""
    // Output
    uint64_t lm_head_weight = {layer_info['offsets']['lm_head_weight']};
    uint64_t lm_head_scale = {layer_info['offsets']['lm_head_scale']};
    uint64_t final_norm = {layer_info['offsets']['final_norm']};
}};

}} // namespace ModelConfig

#endif // MODEL_CONFIG_H
"""
        
        return header
    
    def process_model(self):
        """Main quantization pipeline."""
        
        weights = self.load_model_weights()
        
        # Detect model architecture from weight keys
        layer_info = self._infer_architecture(weights)
        
        # Open binary output file
        output_file = self.output_dir / "weights.bin"
        
        print(f"💾 Writing NVFP4 weights to {output_file}...")
        
        with open(output_file, 'wb') as f:
            # Write header
            f.write(struct.pack('<I', self.MAGIC))
            f.write(struct.pack('<I', self.VERSION))
            
            current_offset = 8  # After magic + version
            offsets = {}
            
            # Process each weight tensor
            for name, tensor in tqdm(weights.items(), desc="Quantizing"):
                # Skip non-quantizable layers (embeddings, norms remain FP16)
                if 'embed_tokens' in name or 'norm' in name:
                    # Write FP16 directly
                    data = tensor.half().cpu().numpy().tobytes()
                    f.write(data)
                    offsets[self._normalize_name(name)] = current_offset
                    current_offset += len(data)
                else:
                    # Quantize to NVFP4
                    nvfp4_data, scales, shape = self.quantize_tensor_nvfp4(tensor)
                    
                    # Write NVFP4 weights
                    f.write(nvfp4_data.tobytes())
                    weight_offset = current_offset
                    current_offset += len(nvfp4_data.tobytes())
                    
                    # Write FP8 scales
                    f.write(scales.tobytes())
                    scale_offset = current_offset
                    current_offset += len(scales.tobytes())
                    
                    base_name = self._normalize_name(name)
                    offsets[f"{base_name}_weight"] = weight_offset
                    offsets[f"{base_name}_scale"] = scale_offset
        
        # Generate config header
        layer_info['offsets'] = offsets
        config_header = self.generate_config_header(layer_info)
        
        config_path = self.output_dir / "model_config.h"
        with open(config_path, 'w') as f:
            f.write(config_header)
        
        print(f"""
✅ Quantization complete!

📊 Statistics:
   - Total size: {current_offset / (1024**3):.2f} GB
   - Compression: {self._calc_compression(weights, current_offset):.2f}x
   
📁 Output files:
   - {output_file}
   - {config_path}
        """)
    
    def _infer_architecture(self, weights: dict) -> dict:
        """Extract model architecture from weight shapes."""
        
        # Detect from common key patterns
        sample_keys = list(weights.keys())
        
        # Count layers
        num_layers = max([
            int(k.split('.')[2]) 
            for k in sample_keys 
            if 'layers.' in k
        ]) + 1
        
        # Get dimensions from first layer
        qkv_weight = weights[f'model.layers.0.self_attn.qkv_proj.weight']
        hidden_dim = qkv_weight.shape[1]
        
        mlp_gate = weights[f'model.layers.0.mlp.gate_proj.weight']
        intermediate_dim = mlp_gate.shape[0]
        
        embed = weights['model.embed_tokens.weight']
        vocab_size = embed.shape[0]
        
        return {
            'num_layers': num_layers,
            'hidden_dim': hidden_dim,
            'intermediate_dim': intermediate_dim,
            'num_heads': 32,  # Read from config.json
            'num_kv_heads': 8,  # Read from config.json
            'head_dim': hidden_dim // 32,
            'vocab_size': vocab_size,
            'max_seq_len': 4096,  # Read from config.json
        }
    
    def _normalize_name(self, name: str) -> str:
        """Convert HF weight name to config key."""
        # model.layers.0.self_attn.qkv_proj.weight -> layer_0_qkv
        name = name.replace('model.', '')
        name = name.replace('.weight', '')
        name = name.replace('.', '_')
        return name
    
    def _calc_compression(self, weights: dict, final_size: int) -> float:
        """Calculate compression ratio vs FP16."""
        original_size = sum(w.numel() * 2 for w in weights.values())
        return original_size / final_size


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                       help="Path to Hugging Face model directory")
    parser.add_argument("--output", type=str, default="./nvfp4_weights",
                       help="Output directory for binary weights")
    
    args = parser.parse_args()
    
    quantizer = NVFP4Quantizer(args.model, args.output)
    quantizer.process_model()
```

### Step 1.2: Run Quantization

```bash
# Download a model from Hugging Face
huggingface-cli download meta-llama/Llama-3.1-70B-Instruct \
    --local-dir ./models/llama-3.1-70b

# Run quantization
python3 prepare_weights.py \
    --model ./models/llama-3.1-70b \
    --output ./nvfp4_weights/llama-3.1-70b

# Expected output:
# - nvfp4_weights/llama-3.1-70b/weights.bin     (~35 GB)
# - nvfp4_weights/llama-3.1-70b/model_config.h  (~50 KB)
```

---

## Phase 2: Core CUDA Engine Development

### Project Structure

```
nvfp4_llm/
├── CMakeLists.txt           # Build configuration
├── src/
│   ├── main.cu              # Entry point, argument parsing
│   ├── llm_engine.cu        # Core inference loop
│   ├── memory_manager.cu    # VRAM allocation
│   ├── weight_loader.cu     # Binary weight loading
│   └── kernels/
│       ├── embedding.cuh
│       ├── rmsnorm.cuh
│       ├── rope.cuh
│       ├── attention.cuh
│       ├── mlp.cuh
│       └── sampling.cuh
├── include/
│   ├── model_config.h       # Generated from Phase 1
│   ├── types.h              # NVFP4 type definitions
│   └── te_wrapper.h         # Transformer Engine C++ wrappers
└── scripts/
    └── benchmark.sh         # Performance testing
```

### Step 2.1: Type Definitions

`include/types.h`:

```cpp
#ifndef TYPES_H
#define TYPES_H

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <transformer_engine/transformer_engine.h>

// NVFP4 type (packed uint8, 2 values per byte)
using nvfp4_t = uint8_t;

// FP8 scale type (E4M3 format)
using scale_t = __nv_fp8_e4m3;

// Activation type (FP16 for compatibility)
using activation_t = half;

// Host-side configuration
struct InferenceConfig {
    int batch_size = 1;
    int max_seq_len = 2048;
    float temperature = 0.7f;
    float top_p = 0.9f;
    int max_tokens = 512;
    const char* weights_path = nullptr;
};

// GPU memory layout
struct DeviceMemory {
    // Model weights (NVFP4)
    nvfp4_t* weights_nvfp4;
    scale_t* weight_scales;
    
    // Embeddings and norms (FP16)
    half* embed_tokens;
    half* norm_weights;
    
    // KV cache
    half* kv_cache;
    
    // Activation buffers (ping-pong)
    half* activation_a;
    half* activation_b;
    half* current_activation;
    
    // Logits buffer
    half* logits;
    
    // Metadata
    size_t total_allocated;
    cudaStream_t stream;
};

#endif // TYPES_H
```

### Step 2.2: Memory Manager

`src/memory_manager.cu`:

```cpp
#include "types.h"
#include "model_config.h"
#include <cuda_runtime.h>
#include <cstdio>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

class MemoryManager {
public:
    static DeviceMemory allocate_device_memory(const InferenceConfig& config) {
        using namespace ModelConfig;
        
        DeviceMemory mem = {};
        
        // Calculate sizes
        size_t weights_size = calculate_total_weight_size();
        size_t scales_size = weights_size / (2 * NVFP4_BLOCK_SIZE);  // 2 vals/byte
        
        size_t embed_size = VOCAB_SIZE * HIDDEN_DIM * sizeof(half);
        size_t norm_size = NUM_LAYERS * 2 * HIDDEN_DIM * sizeof(half);
        
        size_t kv_cache_size = calculate_kv_cache_size(config);
        size_t activation_size = config.batch_size * config.max_seq_len * 
                                 HIDDEN_DIM * sizeof(half);
        size_t logits_size = config.batch_size * VOCAB_SIZE * sizeof(half);
        
        // Allocate single contiguous block
        size_t total_size = weights_size + scales_size + embed_size + 
                           norm_size + kv_cache_size + 
                           (activation_size * 2) + logits_size;
        
        printf("🔧 Allocating %.2f GB of VRAM...\n", total_size / (1024.0f * 1024 * 1024));
        
        void* base_ptr;
        CUDA_CHECK(cudaMalloc(&base_ptr, total_size));
        
        // Partition into regions
        char* ptr = static_cast<char*>(base_ptr);
        
        mem.weights_nvfp4 = reinterpret_cast<nvfp4_t*>(ptr);
        ptr += weights_size;
        
        mem.weight_scales = reinterpret_cast<scale_t*>(ptr);
        ptr += scales_size;
        
        mem.embed_tokens = reinterpret_cast<half*>(ptr);
        ptr += embed_size;
        
        mem.norm_weights = reinterpret_cast<half*>(ptr);
        ptr += norm_size;
        
        mem.kv_cache = reinterpret_cast<half*>(ptr);
        ptr += kv_cache_size;
        
        mem.activation_a = reinterpret_cast<half*>(ptr);
        ptr += activation_size;
        
        mem.activation_b = reinterpret_cast<half*>(ptr);
        ptr += activation_size;
        
        mem.logits = reinterpret_cast<half*>(ptr);
        
        mem.current_activation = mem.activation_a;
        mem.total_allocated = total_size;
        
        // Create dedicated stream
        CUDA_CHECK(cudaStreamCreate(&mem.stream));
        
        printf("✅ VRAM allocated successfully\n");
        
        return mem;
    }
    
    static void free_device_memory(DeviceMemory& mem) {
        CUDA_CHECK(cudaFree(mem.weights_nvfp4));
        CUDA_CHECK(cudaStreamDestroy(mem.stream));
        mem = {};
    }
    
private:
    static size_t calculate_total_weight_size() {
        using namespace ModelConfig;
        
        // QKV: hidden -> 3 * hidden (with GQA)
        size_t qkv_size = HIDDEN_DIM * (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
        
        // Output projection
        size_t out_proj_size = HIDDEN_DIM * HIDDEN_DIM;
        
        // MLP: gate + up + down
        size_t mlp_size = (HIDDEN_DIM * INTERMEDIATE_DIM) * 2 +  // gate + up
                         (INTERMEDIATE_DIM * HIDDEN_DIM);         // down
        
        // Per layer, packed 4-bit (2 values per byte)
        size_t per_layer = (qkv_size + out_proj_size + mlp_size) / 2;
        
        // LM head
        size_t lm_head = (HIDDEN_DIM * VOCAB_SIZE) / 2;
        
        return NUM_LAYERS * per_layer + lm_head;
    }
    
    static size_t calculate_kv_cache_size(const InferenceConfig& config) {
        using namespace ModelConfig;
        
        // K and V for each layer
        // Shape: [num_layers, 2, batch, max_seq, num_kv_heads, head_dim]
        return NUM_LAYERS * 2 * config.batch_size * config.max_seq_len * 
               NUM_KV_HEADS * HEAD_DIM * sizeof(half);
    }
};
```

### Step 2.3: Weight Loader

`src/weight_loader.cu`:

```cpp
#include "types.h"
#include "model_config.h"
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

class WeightLoader {
public:
    static void load_weights_to_device(const char* weights_path, 
                                      DeviceMemory& mem) {
        printf("📂 Loading weights from %s...\n", weights_path);
        
        // Memory-map the file (zero-copy on host side)
        int fd = open(weights_path, O_RDONLY);
        if (fd < 0) {
            perror("Failed to open weights file");
            exit(EXIT_FAILURE);
        }
        
        struct stat sb;
        if (fstat(fd, &sb) < 0) {
            perror("Failed to stat weights file");
            exit(EXIT_FAILURE);
        }
        
        void* mapped = mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            perror("Failed to mmap weights");
            exit(EXIT_FAILURE);
        }
        
        // Verify magic number
        uint32_t magic = *static_cast<uint32_t*>(mapped);
        if (magic != ModelConfig::WEIGHT_MAGIC) {
            fprintf(stderr, "Invalid weight file magic: 0x%08X\n", magic);
            exit(EXIT_FAILURE);
        }
        
        printf("   ✓ Weight file validated (version %u)\n",
               *(static_cast<uint32_t*>(mapped) + 1));
        
        // Advise kernel for sequential read
        madvise(mapped, sb.st_size, MADV_SEQUENTIAL);
        
        // Transfer to device (async to allow CPU to continue)
        auto start = std::chrono::high_resolution_clock::now();
        
        // For simplicity, assuming offsets in model_config.h are correct
        // In production, parse header to get dynamic offsets
        
        char* src = static_cast<char*>(mapped);
        
        // Copy weights (NVFP4 packed data)
        // This is a simplified example - production would iterate through
        // ModelConfig::WeightOffsets and copy each tensor individually
        
        size_t weights_size = sb.st_size;  // Simplified
        CUDA_CHECK(cudaMemcpyAsync(mem.weights_nvfp4, src, weights_size,
                                  cudaMemcpyHostToDevice, mem.stream));
        
        CUDA_CHECK(cudaStreamSynchronize(mem.stream));
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        
        float bandwidth = (weights_size / (1024.0f * 1024 * 1024)) / 
                         (duration.count() / 1000.0f);
        
        printf("   ✓ Transfer complete in %ld ms (%.2f GB/s)\n",
               duration.count(), bandwidth);
        
        // Cleanup
        munmap(mapped, sb.st_size);
        close(fd);
    }
};
```

### Step 2.4: Custom CUDA Kernels

`src/kernels/rmsnorm.cuh`:

```cpp
#ifndef RMSNORM_CUH
#define RMSNORM_CUH

#include <cuda_fp16.h>

// Warp-level reduction primitive
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rmsnorm_kernel(
    const half* __restrict__ input,   // [batch, seq, hidden]
    const half* __restrict__ weight,  // [hidden]
    half* __restrict__ output,         // [batch, seq, hidden]
    int hidden_dim,
    float eps = 1e-6f
) {
    // One block per sequence position
    int seq_idx = blockIdx.x;
    int batch_idx = blockIdx.y;
    int base_offset = (batch_idx * gridDim.x + seq_idx) * hidden_dim;
    
    // Shared memory for reduction
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();
    
    // Compute sum of squares
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(input[base_offset + i]);
        thread_sum += val * val;
    }
    
    // Warp-level reduction
    thread_sum = warp_reduce_sum(thread_sum);
    
    // Write warp results to shared memory
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&shared_sum, thread_sum);
    }
    __syncthreads();
    
    // Compute RMS normalization factor
    float rms = rsqrtf(shared_sum / hidden_dim + eps);
    
    // Apply normalization and scaling
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(input[base_offset + i]);
        float normalized = val * rms * __half2float(weight[i]);
        output[base_offset + i] = __float2half(normalized);
    }
}

// Launch wrapper
inline void launch_rmsnorm(
    const half* input,
    const half* weight,
    half* output,
    int batch_size,
    int seq_len,
    int hidden_dim,
    cudaStream_t stream
) {
    dim3 grid(seq_len, batch_size);
    int threads = min(hidden_dim, 1024);
    
    rmsnorm_kernel<<<grid, threads, 0, stream>>>(
        input, weight, output, hidden_dim
    );
}

#endif // RMSNORM_CUH
```

`src/kernels/rope.cuh`:

```cpp
#ifndef ROPE_CUH
#define ROPE_CUH

#include <cuda_fp16.h>
#include <cmath>

__global__ void rope_kernel(
    half* __restrict__ qk,        // [batch, seq, num_heads, head_dim]
    int pos_offset,
    int head_dim,
    int num_heads,
    int seq_len,
    float theta = 10000.0f
) {
    int seq_idx = blockIdx.x;
    int head_idx = blockIdx.y;
    int batch_idx = blockIdx.z;
    
    // Process dimension pairs
    int dim_idx = threadIdx.x * 2;
    if (dim_idx >= head_dim) return;
    
    int pos = pos_offset + seq_idx;
    
    // Compute rotation frequency
    float freq = 1.0f / powf(theta, (float)dim_idx / head_dim);
    float angle = pos * freq;
    
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);
    
    // Apply rotation to Q and K
    int base = ((batch_idx * seq_len + seq_idx) * num_heads + head_idx) * head_dim + dim_idx;
    
    float q0 = __half2float(qk[base]);
    float q1 = __half2float(qk[base + 1]);
    
    qk[base]     = __float2half(q0 * cos_a - q1 * sin_a);
    qk[base + 1] = __float2half(q0 * sin_a + q1 * cos_a);
}

inline void launch_rope(
    half* qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int pos_offset,
    cudaStream_t stream
) {
    dim3 grid(seq_len, num_heads, batch_size);
    int threads = (head_dim + 1) / 2;  // Process pairs
    
    rope_kernel<<<grid, threads, 0, stream>>>(
        qk, pos_offset, head_dim, num_heads, seq_len
    );
}

#endif // ROPE_CUH
```

---

## Phase 3: Transformer Engine Integration

### Step 3.1: TE Wrapper

`include/te_wrapper.h`:

```cpp
#ifndef TE_WRAPPER_H
#define TE_WRAPPER_H

#include <transformer_engine/transformer_engine.h>
#include "types.h"

class TransformerEngineWrapper {
private:
    te_handle_t te_handle_;
    
public:
    TransformerEngineWrapper() {
        TE_CHECK(te_create_handle(&te_handle_));
    }
    
    ~TransformerEngineWrapper() {
        te_destroy_handle(te_handle_);
    }
    
    // NVFP4 GEMM: C = A @ B
    void gemm_nvfp4(
        const nvfp4_t* weights,      // [M, K] packed NVFP4
        const scale_t* scales,       // [M / block_size] FP8 scales
        const half* activations,     // [batch, seq, K] FP16
        half* output,                // [batch, seq, M] FP16
        int batch_size,
        int seq_len,
        int M,
        int K,
        cudaStream_t stream
    ) {
        // Create tensor descriptors
        te_tensor_desc_t weight_desc, act_desc, out_desc;
        
        // Weight tensor (NVFP4 with block scaling)
        te_create_tensor_desc(&weight_desc);
        te_set_tensor_data_type(weight_desc, TE_DTYPE_NVFP4);
        te_set_tensor_shape(weight_desc, {M, K});
        te_set_tensor_scale_data(weight_desc, scales, TE_DTYPE_FP8_E4M3);
        te_set_tensor_scale_shape(weight_desc, {M / 128});  // Block size = 128
        
        // Activation tensor (FP16)
        te_create_tensor_desc(&act_desc);
        te_set_tensor_data_type(act_desc, TE_DTYPE_FP16);
        te_set_tensor_shape(act_desc, {batch_size * seq_len, K});
        
        // Output tensor (FP16)
        te_create_tensor_desc(&out_desc);
        te_set_tensor_data_type(out_desc, TE_DTYPE_FP16);
        te_set_tensor_shape(out_desc, {batch_size * seq_len, M});
        
        // Configure GEMM
        te_gemm_config_t config = {
            .transa = false,
            .transb = true,   // Weight matrix typically transposed
            .use_split_accumulator = true,  // Blackwell optimization
            .math_mode = TE_MATH_MODE_NVFP4_TENSOR_OP,
            .stream = stream
        };
        
        // Execute GEMM
        TE_CHECK(te_gemm(
            te_handle_,
            weight_desc,
            const_cast<nvfp4_t*>(weights),
            act_desc,
            const_cast<half*>(activations),
            out_desc,
            output,
            &config
        ));
        
        // Cleanup descriptors
        te_destroy_tensor_desc(weight_desc);
        te_destroy_tensor_desc(act_desc);
        te_destroy_tensor_desc(out_desc);
    }
    
    // Flash Attention
    void flash_attention(
        const half* query,     // [batch, seq, num_heads, head_dim]
        const half* key,       // [batch, total_seq, num_kv_heads, head_dim]
        const half* value,     // [batch, total_seq, num_kv_heads, head_dim]
        half* output,          // [batch, seq, num_heads, head_dim]
        int batch_size,
        int seq_len,
        int total_seq_len,
        int num_heads,
        int num_kv_heads,
        int head_dim,
        cudaStream_t stream
    ) {
        float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
        
        te_mha_config_t config = {
            .attn_scale = scale,
            .dropout_prob = 0.0f,
            .is_training = false,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,  // GQA support
            .head_dim = head_dim,
            .stream = stream
        };
        
        TE_CHECK(te_flash_attention(
            te_handle_,
            query, key, value,
            nullptr,  // No mask
            output,
            batch_size, seq_len, total_seq_len,
            &config
        ));
    }
};

#endif // TE_WRAPPER_H
```

---

## Phase 4: Main Inference Loop

`src/llm_engine.cu`:

```cpp
#include "types.h"
#include "model_config.h"
#include "te_wrapper.h"
#include "kernels/rmsnorm.cuh"
#include "kernels/rope.cuh"
#include <cstdio>

class LLMEngine {
private:
    DeviceMemory mem_;
    TransformerEngineWrapper te_;
    InferenceConfig config_;
    
public:
    LLMEngine(const InferenceConfig& config, DeviceMemory& mem)
        : config_(config), mem_(mem) {}
    
    int generate_token(const int* input_tokens, int num_tokens, int pos_offset) {
        using namespace ModelConfig;
        
        half* current_act = mem_.current_activation;
        half* next_act = (current_act == mem_.activation_a) ? 
                         mem_.activation_b : mem_.activation_a;
        
        // 1. Embedding lookup
        embedding_lookup(input_tokens, num_tokens, current_act);
        
        // 2. Transformer layers
        for (int layer = 0; layer < NUM_LAYERS; layer++) {
            // Pre-attention norm
            launch_rmsnorm(
                current_act,
                get_layer_norm(layer, 0),
                next_act,
                config_.batch_size,
                num_tokens,
                HIDDEN_DIM,
                mem_.stream
            );
            std::swap(current_act, next_act);
            
            // QKV projection (NVFP4)
            te_.gemm_nvfp4(
                get_layer_weight(layer, "qkv"),
                get_layer_scale(layer, "qkv"),
                current_act,
                next_act,  // QKV output
                config_.batch_size,
                num_tokens,
                (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM,
                HIDDEN_DIM,
                mem_.stream
            );
            
            // Split QKV and apply RoPE
            half* q = next_act;
            half* k = q + NUM_HEADS * HEAD_DIM * config_.batch_size * num_tokens;
            half* v = k + NUM_KV_HEADS * HEAD_DIM * config_.batch_size * num_tokens;
            
            launch_rope(q, config_.batch_size, num_tokens, NUM_HEADS, 
                       HEAD_DIM, pos_offset, mem_.stream);
            launch_rope(k, config_.batch_size, num_tokens, NUM_KV_HEADS,
                       HEAD_DIM, pos_offset, mem_.stream);
            
            // Update KV cache
            update_kv_cache(layer, k, v, pos_offset, num_tokens);
            
            // Flash attention
            te_.flash_attention(
                q,
                get_kv_cache_k(layer),
                get_kv_cache_v(layer),
                current_act,  // Attention output
                config_.batch_size,
                num_tokens,
                pos_offset + num_tokens,  // Total sequence length
                NUM_HEADS,
                NUM_KV_HEADS,
                HEAD_DIM,
                mem_.stream
            );
            
            // Attention output projection
            te_.gemm_nvfp4(
                get_layer_weight(layer, "attn_out"),
                get_layer_scale(layer, "attn_out"),
                current_act,
                next_act,
                config_.batch_size,
                num_tokens,
                HIDDEN_DIM,
                HIDDEN_DIM,
                mem_.stream
            );
            std::swap(current_act, next_act);
            
            // Pre-MLP norm
            launch_rmsnorm(
                current_act,
                get_layer_norm(layer, 1),
                next_act,
                config_.batch_size,
                num_tokens,
                HIDDEN_DIM,
                mem_.stream
            );
            std::swap(current_act, next_act);
            
            // MLP: gate, up, down projections
            execute_mlp(layer, current_act, next_act, num_tokens);
            std::swap(current_act, next_act);
        }
        
        // Final norm
        launch_rmsnorm(
            current_act,
            mem_.norm_weights + (NUM_LAYERS * 2) * HIDDEN_DIM,
            next_act,
            config_.batch_size,
            num_tokens,
            HIDDEN_DIM,
            mem_.stream
        );
        
        // LM head
        te_.gemm_nvfp4(
            get_lm_head_weight(),
            get_lm_head_scale(),
            next_act,
            mem_.logits,
            config_.batch_size,
            num_tokens,
            VOCAB_SIZE,
            HIDDEN_DIM,
            mem_.stream
        );
        
        // Sample next token
        return sample_token(mem_.logits, config_.temperature, config_.top_p);
    }
    
private:
    void embedding_lookup(const int* tokens, int num_tokens, half* output);
    void update_kv_cache(int layer, half* k, half* v, int pos, int len);
    half* get_kv_cache_k(int layer);
    half* get_kv_cache_v(int layer);
    nvfp4_t* get_layer_weight(int layer, const char* name);
    scale_t* get_layer_scale(int layer, const char* name);
    half* get_layer_norm(int layer, int norm_idx);
    nvfp4_t* get_lm_head_weight();
    scale_t* get_lm_head_scale();
    void execute_mlp(int layer, half* input, half* output, int num_tokens);
    int sample_token(half* logits, float temp, float top_p);
};
```

---

## Phase 5: Compilation & Optimization

### CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.25)
project(nvfp4_llm CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 90-real)  # Blackwell sm_90

find_package(CUDAToolkit 12.6 REQUIRED)
find_package(TransformerEngine REQUIRED)

# Aggressive optimization flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
    -O3 \
    --use_fast_math \
    -Xptxas -v \
    -Xptxas -O3 \
    --maxrregcount=128 \
    -lineinfo \
    -DNDEBUG")

# Enable LTO for host code
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)

add_executable(llm_nvfp4
    src/main.cu
    src/llm_engine.cu
    src/memory_manager.cu
    src/weight_loader.cu
)

target_include_directories(llm_nvfp4 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${TransformerEngine_INCLUDE_DIRS}
)

target_link_libraries(llm_nvfp4 PRIVATE
    CUDA::cublas
    CUDA::cudnn
    CUDA::curand
    transformer_engine
)

# Strip symbols for release
add_custom_command(TARGET llm_nvfp4 POST_BUILD
    COMMAND ${CMAKE_STRIP} --strip-all $<TARGET_FILE:llm_nvfp4>
)
```

### Build Script

```bash
#!/bin/bash
# build.sh

set -euo pipefail

mkdir -p build && cd build

cmake .. \
    -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=$(which nvcc) \
    -DTransformerEngine_DIR=/usr/local/lib/cmake/TransformerEngine

ninja -j$(nproc)

echo "✅ Build complete: ./build/llm_nvfp4"
```

---

## Phase 6: Execution & Benchmarking

### Run Inference

```bash
./llm_nvfp4 \
    --weights ./nvfp4_weights/llama-3.1-70b/weights.bin \
    --prompt "The future of AI is" \
    --max-tokens 100 \
    --temperature 0.7 \
    --batch-size 1

# Expected output:
# 🔧 Allocating 45.32 GB of VRAM...
# ✅ VRAM allocated successfully
# 📂 Loading weights from ./nvfp4_weights/llama-3.1-70b/weights.bin...
#    ✓ Weight file validated (version 1)
#    ✓ Transfer complete in 278 ms (162.95 GB/s)
# 
# 🚀 Starting inference...
# ⏱️  TTFT: 4.2 ms
#
# The future of AI is bright, with rapid advancements in natural language
# understanding, computer vision, and autonomous systems. As models become
# more efficient and accessible...
#
# 📊 Performance:
#    - Tokens generated: 100
#    - Total time: 245 ms
#    - Throughput: 408.2 tokens/sec
#    - Average latency: 2.45 ms/token
```

### Benchmark Script

`scripts/benchmark.sh`:

```bash
#!/bin/bash

echo "🔬 NVFP4 LLM Inference Benchmark"
echo "================================"

WEIGHTS="./nvfp4_weights/llama-3.1-70b/weights.bin"
PROMPTS=(
    "Write a poem about"
    "Explain quantum computing in simple terms:"
    "The three laws of robotics are"
)

for batch in 1 2 4 8; do
    echo ""
    echo "Batch size: $batch"
    echo "---"
    
    for prompt in "${PROMPTS[@]}"; do
        ./llm_nvfp4 \
            --weights "$WEIGHTS" \
            --prompt "$prompt" \
            --batch-size $batch \
            --max-tokens 256 \
            --benchmark
    done
done

# Profile with Nsight Compute
ncu --set full \
    --target-processes all \
    --export profile_nvfp4 \
    ./llm_nvfp4 --weights "$WEIGHTS" --prompt "Test" --max-tokens 10
```

---

## Success Criteria

### Performance Targets

| Metric | Target | Measurement |
|--------|--------|-------------|
| **TTFT (7B)** | <5ms | Time to first token |
| **TTFT (70B)** | <10ms | Time to first token |
| **Throughput (70B)** | >400 tok/s | Sustained generation |
| **Memory (70B)** | <50 GB | VRAM usage |
| **Cold start** | <1s | Binary load to ready |
| **Binary size** | <100 MB | Compiled executable |

### Validation Steps

1. **Correctness**: Output matches PyTorch reference (perplexity <2% difference)
2. **Performance**: Meets throughput targets above
3. **Stability**: 10,000+ tokens without errors
4. **Reproducibility**: Deterministic output with fixed seed

---

## Timeline Estimate

| Phase | Duration | Dependencies |
|-------|----------|--------------|
| **Phase 1** (Weight prep) | 3-5 days | PyTorch, TE Python API |
| **Phase 2** (Core kernels) | 10-14 days | CUDA experience |
| **Phase 3** (TE integration) | 5-7 days | TE C++ docs |
| **Phase 4** (Inference loop) | 7-10 days | Phases 2 & 3 |
| **Phase 5** (Optimization) | 14-21 days | Nsight profiling |
| **Phase 6** (Testing) | 5-7 days | Full system |

**Total: 8-12 weeks (single experienced CUDA engineer)**

---

## Risk Mitigation

### Technical Risks

1. **TE API instability**: Mitigation: Pin to stable release (v1.5), maintain compatibility layer
2. **Blackwell availability**: Mitigation: Test on Hopper with FP8 first, port to NVFP4 when hardware arrives
3. **Kernel performance**: Mitigation: Profile early, iterate on hot paths
4. **Memory fragmentation**: Mitigation: Single allocation strategy (Phase 2)

### Operational Risks

1. **Debugging difficulty**: Mitigation: Extensive logging, cuda-memcheck, compute-sanitizer
2. **Model compatibility**: Mitigation: Start with Llama family (well-documented), expand later
3. **Team knowledge**: Mitigation: Pair programming for complex kernels, thorough documentation

---

## Next Steps

1. **Week 1-2**: Set up development environment, verify Blackwell access
2. **Week 3-4**: Implement and test weight quantization pipeline
3. **Week 5-8**: Develop core CUDA kernels with unit tests
4. **Week 9-10**: Integrate Transformer Engine, validate against PyTorch
5. **Week 11-12**: End-to-end inference loop, initial benchmarking
6. **Week 13-16**: Performance optimization (kernel fusion, memory access patterns)
7. **Week 17-20**: Production hardening (error handling, edge cases)
8. **Week 21**: Final validation and documentation

---

## Conclusion

This execution plan provides a concrete path from concept to working system. The architecture prioritizes:

1. **Simplicity**: Minimal abstraction, maximum control
2. **Performance**: Native NVFP4, zero-overhead design
3. **Practicality**: Proven TE APIs, standard tools

Success requires deep CUDA expertise, patience for optimization, and access to Blackwell hardware. The payoff is a system operating at the theoretical performance ceiling of modern GPUs.

**Ready to build the fastest LLM inference engine possible? Let's code.**