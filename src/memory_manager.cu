/**
 * @file memory_manager.cu
 * @brief VRAM arena allocator — single-allocation memory management
 *
 * Allocates all GPU memory in one cudaMalloc call and partitions into regions.
 * No runtime allocation/deallocation during inference.
 *
 * Supports architecture-specific memory budgets:
 *   - Ada (sm_89):     FP8/FP16 weights, smaller KV cache
 *   - Blackwell (120): NVFP4 weights, larger KV cache
 *   - GB10 (sm_121):   Unified memory with LPDDR5X
 */

#include "types.h"
#include "model_config.h"
#include "gpu_targets.h"
#include <cstdio>
#include <cstring>

// 256-byte alignment for all sub-allocations
constexpr size_t ALIGNMENT = 256;

static inline size_t align_up(size_t size) {
    return (size + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
}

/**
 * Calculate total weight size in bytes based on quantization format.
 */
static size_t calculate_weight_size(WeightFormat format) {
    using namespace ModelConfig;

    // QKV projection: hidden -> (num_heads + 2*num_kv_heads) * head_dim
    size_t qkv_params = (size_t)HIDDEN_DIM * (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;

    // Output projection: hidden -> hidden
    size_t out_params = (size_t)HIDDEN_DIM * HIDDEN_DIM;

    // MLP: gate + up (hidden -> intermediate) + down (intermediate -> hidden)
    size_t mlp_params = (size_t)HIDDEN_DIM * INTERMEDIATE_DIM * 2 +
                        (size_t)INTERMEDIATE_DIM * HIDDEN_DIM;

    size_t params_per_layer = qkv_params + out_params + mlp_params;

    // LM head: hidden -> vocab
    size_t lm_head_params = (size_t)HIDDEN_DIM * VOCAB_SIZE;

    size_t total_params = (size_t)NUM_LAYERS * params_per_layer + lm_head_params;

    // Size depends on quantization format
    switch (format) {
        case WeightFormat::NVFP4:
            return total_params / 2;  // 4-bit = 0.5 bytes per param
        case WeightFormat::FP8:
            return total_params;      // 8-bit = 1 byte per param
        case WeightFormat::FP16:
        case WeightFormat::BF16:
            return total_params * 2;  // 16-bit = 2 bytes per param
        default:
            return total_params * 2;  // Fallback to FP16
    }
}

/**
 * Calculate scale factor storage size (NVFP4 and FP8 only).
 */
static size_t calculate_scale_size(WeightFormat format, size_t weight_size) {
    if (format == WeightFormat::NVFP4) {
        // One FP8 scale per 128 elements, each element is 4-bit (0.5 byte)
        // So: weight_bytes * 2 / 128 = weight_bytes / 64
        return weight_size / 64;
    }
    return 0;
}

/**
 * Calculate KV cache size.
 */
static size_t calculate_kv_cache_size(int batch_size, int max_seq_len) {
    using namespace ModelConfig;
    // [num_layers, 2 (K+V), batch, max_seq, num_kv_heads, head_dim] * FP16
    return (size_t)NUM_LAYERS * 2 * batch_size * max_seq_len *
           NUM_KV_HEADS * HEAD_DIM * sizeof(half);
}

/**
 * Allocate device memory in a single arena allocation.
 *
 * @param config  Inference configuration
 * @param format  Weight quantization format
 * @param gpu     Detected GPU (for VRAM budget validation)
 * @return        Populated DeviceMemory struct with all pointers set
 */
DeviceMemory allocate_device_memory(
    const InferenceConfig& config,
    WeightFormat format,
    const gpu::DetectedGPU& gpu
) {
    using namespace ModelConfig;

    DeviceMemory mem = {};
    mem.format = format;

    // Calculate region sizes
    size_t weights_size = align_up(calculate_weight_size(format));
    size_t scales_size  = align_up(calculate_scale_size(format, weights_size));
    size_t embed_size   = align_up((size_t)VOCAB_SIZE * HIDDEN_DIM * sizeof(half));
    size_t norm_size    = align_up((size_t)(NUM_LAYERS * 2 + 1) * HIDDEN_DIM * sizeof(half));
    size_t kv_size      = align_up(calculate_kv_cache_size(config.batch_size, config.max_seq_len));
    size_t act_size     = align_up((size_t)config.batch_size * config.max_seq_len * HIDDEN_DIM * sizeof(half));
    size_t logits_size  = align_up((size_t)config.batch_size * VOCAB_SIZE * sizeof(half));
    size_t workspace_sz = align_up(256 * 1024 * 1024);  // 256 MB cuBLAS workspace

    size_t total = weights_size + scales_size + embed_size + norm_size +
                   kv_size + (act_size * 2) + logits_size + workspace_sz;

    // Validate against GPU VRAM
    if (total > gpu.free_vram) {
        fprintf(stderr, "❌ Insufficient VRAM! Need %.2f GB, have %.2f GB free\n",
                total / (1024.0 * 1024.0 * 1024.0),
                gpu.free_vram / (1024.0 * 1024.0 * 1024.0));
        fprintf(stderr, "   Breakdown:\n");
        fprintf(stderr, "     Weights:    %.2f GB\n", weights_size / (1024.0*1024*1024));
        fprintf(stderr, "     Scales:     %.2f MB\n", scales_size / (1024.0*1024));
        fprintf(stderr, "     Embeddings: %.2f MB\n", embed_size / (1024.0*1024));
        fprintf(stderr, "     Norms:      %.2f MB\n", norm_size / (1024.0*1024));
        fprintf(stderr, "     KV Cache:   %.2f GB\n", kv_size / (1024.0*1024*1024));
        fprintf(stderr, "     Activations:%.2f GB\n", act_size*2 / (1024.0*1024*1024));
        fprintf(stderr, "     Workspace:  %.2f MB\n", workspace_sz / (1024.0*1024));
        exit(EXIT_FAILURE);
    }

    fprintf(stderr, "🔧 Allocating %.2f GB of VRAM (%.1f%% of %.2f GB available)...\n",
            total / (1024.0 * 1024 * 1024),
            100.0 * total / gpu.free_vram,
            gpu.free_vram / (1024.0 * 1024 * 1024));

    // Single allocation
    void* base_ptr;
    CUDA_CHECK(cudaMalloc(&base_ptr, total));
    CUDA_CHECK(cudaMemset(base_ptr, 0, total));  // Zero-initialize

    // Partition
    char* ptr = static_cast<char*>(base_ptr);

    mem.weights_data = ptr;              ptr += weights_size;
    mem.weight_scales = ptr;             ptr += scales_size;
    mem.embed_tokens = (half*)ptr;       ptr += embed_size;
    mem.norm_weights = (half*)ptr;       ptr += norm_size;
    mem.kv_cache = (half*)ptr;           ptr += kv_size;
    mem.activation_a = (half*)ptr;       ptr += act_size;
    mem.activation_b = (half*)ptr;       ptr += act_size;
    mem.logits = (half*)ptr;             ptr += logits_size;
    mem.workspace = ptr;                 ptr += workspace_sz;
    mem.workspace_size = workspace_sz;

    mem.current_activation = mem.activation_a;
    mem.total_allocated = total;

    // Create streams
    CUDA_CHECK(cudaStreamCreate(&mem.compute_stream));
    CUDA_CHECK(cudaStreamCreate(&mem.copy_stream));

    fprintf(stderr, "✅ VRAM allocated: %.2f GB in single arena\n",
            total / (1024.0 * 1024 * 1024));

    return mem;
}

/**
 * Free all device memory.
 */
void free_device_memory(DeviceMemory& mem) {
    if (mem.weights_data) {
        CUDA_CHECK(cudaFree(mem.weights_data));  // Frees entire arena
    }
    if (mem.compute_stream) CUDA_CHECK(cudaStreamDestroy(mem.compute_stream));
    if (mem.copy_stream)    CUDA_CHECK(cudaStreamDestroy(mem.copy_stream));
    memset(&mem, 0, sizeof(mem));
    fprintf(stderr, "✅ VRAM freed\n");
}
