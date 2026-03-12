/**
 * @file gpu_targets.h
 * @brief GPU architecture detection, capability definitions, and runtime dispatch
 *
 * Defines compile-time and runtime constants for all supported NVIDIA GPU architectures:
 *   - Ada Lovelace  (sm_89)  : RTX 40xx, RTX 6000 Ada
 *   - Blackwell     (sm_120) : RTX 50xx
 *   - GB10          (sm_121) : Grace Blackwell Superchip
 *
 * CUDA 13 required. Uses cuBLAS, cuDNN, cuRAND, cuSOLVER, cuSPARSE, cuTENSOR, NPP.
 */

#ifndef GPU_TARGETS_H
#define GPU_TARGETS_H

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

// ============================================================================
// Architecture Constants
// ============================================================================

namespace gpu {

// Compute capability identifiers
constexpr int SM_ADA_LOVELACE  = 89;   // RTX 40xx, RTX 6000 Ada
constexpr int SM_BLACKWELL     = 120;  // RTX 50xx
constexpr int SM_GB10          = 121;  // Grace Blackwell Superchip

// Architecture feature flags (compile-time)
struct ArchFeatures {
    bool has_nvfp4;              // Native NVFP4 tensor core support
    bool has_fp8;                // Native FP8 (E4M3/E5M2) support
    bool has_fp6;                // Native FP6 support
    bool has_bf16;               // BFloat16 support
    int  tensor_core_gen;        // Tensor Core generation (4=Ada, 5=Blackwell)
    int  max_threads_per_sm;     // Max resident threads per SM
    int  max_shared_mem_per_sm;  // Max shared memory per SM (bytes)
    int  max_shared_mem_per_block; // Max shared mem per block (bytes)
    int  l1_cache_size;          // L1 cache per SM (bytes)
    int  warp_size;              // Always 32 for current NVIDIA GPUs
    int  max_registers_per_sm;   // Max 32-bit registers per SM
};

// Ada Lovelace (RTX 4070, 4080, 4090, RTX 6000 Ada)
constexpr ArchFeatures ADA_FEATURES = {
    .has_nvfp4             = false,
    .has_fp8               = true,
    .has_fp6               = false,
    .has_bf16              = true,
    .tensor_core_gen       = 4,
    .max_threads_per_sm    = 1536,
    .max_shared_mem_per_sm = 102400,    // 100 KB
    .max_shared_mem_per_block = 99328,  // 97 KB (configurable)
    .l1_cache_size         = 131072,    // 128 KB
    .warp_size             = 32,
    .max_registers_per_sm  = 65536,
};

// Blackwell Consumer (RTX 5070, 5080, 5090)
constexpr ArchFeatures BLACKWELL_FEATURES = {
    .has_nvfp4             = true,
    .has_fp8               = true,
    .has_fp6               = true,
    .has_bf16              = true,
    .tensor_core_gen       = 5,
    .max_threads_per_sm    = 2048,
    .max_shared_mem_per_sm = 233472,    // 228 KB
    .max_shared_mem_per_block = 229376, // 224 KB
    .l1_cache_size         = 262144,    // 256 KB
    .warp_size             = 32,
    .max_registers_per_sm  = 65536,
};

// GB10 (Grace Blackwell Superchip — integrated GPU)
constexpr ArchFeatures GB10_FEATURES = {
    .has_nvfp4             = true,
    .has_fp8               = true,
    .has_fp6               = true,
    .has_bf16              = true,
    .tensor_core_gen       = 5,
    .max_threads_per_sm    = 2048,
    .max_shared_mem_per_sm = 233472,    // 228 KB
    .max_shared_mem_per_block = 229376, // 224 KB (same arch as Blackwell)
    .l1_cache_size         = 262144,    // 256 KB
    .warp_size             = 32,
    .max_registers_per_sm  = 65536,
};

// ============================================================================
// GPU Memory Budgets (VRAM in bytes)
// ============================================================================

struct GPUMemoryProfile {
    const char* name;
    uint64_t    total_vram;
    uint64_t    usable_vram;      // Leave ~500MB for OS/driver overhead
    int         sm_count;
    int         compute_capability;
};

// Ada Lovelace GPUs
constexpr GPUMemoryProfile RTX_4070     = { "RTX 4070",     12ULL * 1024*1024*1024, 11500ULL * 1024*1024, 46, 89 };
constexpr GPUMemoryProfile RTX_4070_TI  = { "RTX 4070 Ti",  12ULL * 1024*1024*1024, 11500ULL * 1024*1024, 60, 89 };
constexpr GPUMemoryProfile RTX_4070_TIS = { "RTX 4070 Ti S", 16ULL * 1024*1024*1024, 15500ULL * 1024*1024, 60, 89 };
constexpr GPUMemoryProfile RTX_4080     = { "RTX 4080",     16ULL * 1024*1024*1024, 15500ULL * 1024*1024, 76, 89 };
constexpr GPUMemoryProfile RTX_4080_S   = { "RTX 4080 S",   16ULL * 1024*1024*1024, 15500ULL * 1024*1024, 80, 89 };
constexpr GPUMemoryProfile RTX_4090     = { "RTX 4090",     24ULL * 1024*1024*1024, 23500ULL * 1024*1024, 128, 89 };
constexpr GPUMemoryProfile RTX_6000_ADA = { "RTX 6000 Ada", 48ULL * 1024*1024*1024, 47500ULL * 1024*1024, 142, 89 };

// Blackwell GPUs
constexpr GPUMemoryProfile RTX_5070     = { "RTX 5070",     12ULL * 1024*1024*1024, 11500ULL * 1024*1024,  48, 120 };
constexpr GPUMemoryProfile RTX_5070_TI  = { "RTX 5070 Ti",  16ULL * 1024*1024*1024, 15500ULL * 1024*1024,  70, 120 };
constexpr GPUMemoryProfile RTX_5080     = { "RTX 5080",     16ULL * 1024*1024*1024, 15500ULL * 1024*1024,  84, 120 };
constexpr GPUMemoryProfile RTX_5090     = { "RTX 5090",     32ULL * 1024*1024*1024, 31500ULL * 1024*1024, 170, 120 };

// GB10 (uses unified memory — LPDDR5X shared with Grace CPU)
constexpr GPUMemoryProfile GB10_CHIP    = { "GB10",        128ULL * 1024*1024*1024, 96000ULL * 1024*1024,  20, 121 };

// ============================================================================
// Runtime GPU Detection
// ============================================================================

struct DetectedGPU {
    int                device_id;
    char               name[256];
    int                compute_major;
    int                compute_minor;
    int                sm_count;
    uint64_t           total_vram;
    uint64_t           free_vram;
    ArchFeatures       features;
    bool               is_supported;
};

/**
 * Detect and validate the current GPU at runtime.
 * Returns populated DetectedGPU struct.
 * Exits with error if no supported GPU found.
 */
inline DetectedGPU detect_gpu(int device_id = 0) {
    DetectedGPU gpu = {};
    gpu.device_id = device_id;

    cudaDeviceProp props;
    cudaError_t err = cudaGetDeviceProperties(&props, device_id);
    if (err != cudaSuccess) {
        fprintf(stderr, "❌ Failed to query GPU %d: %s\n",
                device_id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    // Copy GPU info
    snprintf(gpu.name, sizeof(gpu.name), "%s", props.name);
    gpu.compute_major = props.major;
    gpu.compute_minor = props.minor;
    gpu.sm_count      = props.multiProcessorCount;
    gpu.total_vram    = props.totalGlobalMem;

    // Query free VRAM
    size_t free_mem, total_mem;
    cudaSetDevice(device_id);
    cudaMemGetInfo(&free_mem, &total_mem);
    gpu.free_vram = free_mem;

    // Map to architecture features
    int cc = props.major * 10 + props.minor;
    if (cc == SM_ADA_LOVELACE) {
        gpu.features     = ADA_FEATURES;
        gpu.is_supported = true;
    } else if (cc == SM_BLACKWELL) {
        gpu.features     = BLACKWELL_FEATURES;
        gpu.is_supported = true;
    } else if (cc == SM_GB10) {
        gpu.features     = GB10_FEATURES;
        gpu.is_supported = true;
    } else {
        gpu.is_supported = false;
        fprintf(stderr, "⚠️  GPU '%s' (cc %d.%d) is not a targeted architecture.\n",
                gpu.name, props.major, props.minor);
        fprintf(stderr, "   Supported: Ada Lovelace (8.9), Blackwell (12.0), GB10 (12.1)\n");
    }

    return gpu;
}

/**
 * Print GPU information to stdout.
 */
inline void print_gpu_info(const DetectedGPU& gpu) {
    const char* arch_name = "Unknown";
    int cc = gpu.compute_major * 10 + gpu.compute_minor;
    if (cc == SM_ADA_LOVELACE)  arch_name = "Ada Lovelace";
    else if (cc == SM_BLACKWELL) arch_name = "Blackwell";
    else if (cc == SM_GB10)      arch_name = "GB10 (Grace Blackwell)";

    printf("═══════════════════════════════════════════════════\n");
    printf(" 🖥️  GPU Information\n");
    printf("═══════════════════════════════════════════════════\n");
    printf(" Device:          %s\n", gpu.name);
    printf(" Architecture:    %s (sm_%d)\n", arch_name, cc);
    printf(" SM Count:        %d\n", gpu.sm_count);
    printf(" Total VRAM:      %.2f GB\n", gpu.total_vram / (1024.0 * 1024.0 * 1024.0));
    printf(" Free VRAM:       %.2f GB\n", gpu.free_vram / (1024.0 * 1024.0 * 1024.0));
    printf(" Tensor Cores:    Gen %d\n", gpu.features.tensor_core_gen);
    printf(" NVFP4 Support:   %s\n", gpu.features.has_nvfp4 ? "✅ Yes" : "❌ No (FP8 fallback)");
    printf(" FP8 Support:     %s\n", gpu.features.has_fp8 ? "✅ Yes" : "❌ No");
    printf(" Max Shared/SM:   %d KB\n", gpu.features.max_shared_mem_per_sm / 1024);
    printf(" L1 Cache/SM:     %d KB\n", gpu.features.l1_cache_size / 1024);
    printf("═══════════════════════════════════════════════════\n\n");
}

// ============================================================================
// Compile-time architecture selection
// ============================================================================

/**
 * Select optimal kernel parameters based on detected architecture.
 * Use at runtime after GPU detection.
 */
struct KernelConfig {
    int preferred_block_size;      // Threads per block
    int preferred_shared_mem;      // Shared memory per block (bytes)
    int max_occupancy_blocks;      // Max concurrent blocks per SM
    bool use_nvfp4;                // Use NVFP4 precision for GEMM
    bool use_fp8;                  // Use FP8 precision for GEMM
};

inline KernelConfig get_kernel_config(const DetectedGPU& gpu) {
    KernelConfig config = {};

    if (gpu.features.has_nvfp4) {
        // Blackwell / GB10 — use NVFP4 for maximum throughput
        config.preferred_block_size  = 256;
        config.preferred_shared_mem  = 65536;   // 64 KB
        config.max_occupancy_blocks  = 8;
        config.use_nvfp4             = true;
        config.use_fp8               = false;
    } else if (gpu.features.has_fp8) {
        // Ada Lovelace — use FP8 as best available
        config.preferred_block_size  = 256;
        config.preferred_shared_mem  = 49152;   // 48 KB
        config.max_occupancy_blocks  = 6;
        config.use_nvfp4             = false;
        config.use_fp8               = true;
    } else {
        // Fallback — FP16 only
        config.preferred_block_size  = 256;
        config.preferred_shared_mem  = 49152;
        config.max_occupancy_blocks  = 4;
        config.use_nvfp4             = false;
        config.use_fp8               = false;
    }

    return config;
}

} // namespace gpu

#endif // GPU_TARGETS_H
