/**
 * @file types.h
 * @brief Core type definitions for the CUDA inference engine
 *
 * Defines data types, configuration structs, and memory layout for
 * multi-architecture GPU support (Ada sm_89 / Blackwell sm_120 / GB10 sm_121).
 */

#ifndef TYPES_H
#define TYPES_H

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// ============================================================================
// CUDA Error Checking
// ============================================================================

#define CUDA_CHECK(call) do {                                              \
    cudaError_t err = (call);                                              \
    if (err != cudaSuccess) {                                              \
        fprintf(stderr, "❌ CUDA error at %s:%d — %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));              \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while(0)

#define CUBLAS_CHECK(call) do {                                            \
    cublasStatus_t status = (call);                                        \
    if (status != CUBLAS_STATUS_SUCCESS) {                                 \
        fprintf(stderr, "❌ cuBLAS error at %s:%d — status %d\n",          \
                __FILE__, __LINE__, (int)status);                          \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while(0)

#define CUDNN_CHECK(call) do {                                             \
    cudnnStatus_t status = (call);                                         \
    if (status != CUDNN_STATUS_SUCCESS) {                                  \
        fprintf(stderr, "❌ cuDNN error at %s:%d — %s\n",                  \
                __FILE__, __LINE__, cudnnGetErrorString(status));          \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while(0)

#define CURAND_CHECK(call) do {                                            \
    curandStatus_t status = (call);                                        \
    if (status != CURAND_STATUS_SUCCESS) {                                 \
        fprintf(stderr, "❌ cuRAND error at %s:%d — status %d\n",          \
                __FILE__, __LINE__, (int)status);                          \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while(0)

#define CUSOLVER_CHECK(call) do {                                          \
    cusolverStatus_t status = (call);                                      \
    if (status != CUSOLVER_STATUS_SUCCESS) {                               \
        fprintf(stderr, "❌ cuSOLVER error at %s:%d — status %d\n",        \
                __FILE__, __LINE__, (int)status);                          \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while(0)

#define CUSPARSE_CHECK(call) do {                                          \
    cusparseStatus_t status = (call);                                      \
    if (status != CUSPARSE_STATUS_SUCCESS) {                               \
        fprintf(stderr, "❌ cuSPARSE error at %s:%d — status %d\n",        \
                __FILE__, __LINE__, (int)status);                          \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while(0)

// ============================================================================
// Precision Types
// ============================================================================

// NVFP4 type (packed uint8, 2 values per byte) — Blackwell+ only
using nvfp4_t = uint8_t;

// FP8 scale type (E4M3 format)
#ifdef __CUDA_ARCH__
using scale_t = __nv_fp8_e4m3;
#else
using scale_t = uint8_t;  // Host-side placeholder
#endif

// Primary activation type
using activation_t = half;

// ============================================================================
// Weight Format
// ============================================================================

enum class WeightFormat : uint32_t {
    NVFP4  = 0x01,    // 4-bit with FP8 block scales (Blackwell+)
    FP8    = 0x02,    // 8-bit E4M3 (Ada+)
    FP16   = 0x03,    // 16-bit half-precision (universal)
    BF16   = 0x04,    // 16-bit brain float (Ada+)
};

// Binary weight file header
struct WeightFileHeader {
    uint32_t    magic;           // 0x4E564650 = "NVFP"
    uint32_t    version;         // Format version
    uint32_t    format;          // WeightFormat enum
    uint32_t    num_layers;      // Number of transformer layers
    uint32_t    hidden_dim;      // Model hidden dimension
    uint32_t    num_heads;       // Number of attention heads
    uint32_t    num_kv_heads;    // Number of KV heads (GQA)
    uint32_t    head_dim;        // Per-head dimension
    uint32_t    intermediate_dim;// MLP intermediate dimension
    uint32_t    vocab_size;      // Vocabulary size
    uint32_t    max_seq_len;     // Maximum sequence length
    uint32_t    block_size;      // Quantization block size (128 for NVFP4)
    uint64_t    total_size;      // Total file size in bytes
    uint64_t    reserved[4];     // Future use
};

static_assert(sizeof(WeightFileHeader) == 96, "WeightFileHeader must be 96 bytes");

constexpr uint32_t WEIGHT_FILE_MAGIC   = 0x4E564650;  // "NVFP"
constexpr uint32_t WEIGHT_FILE_VERSION = 2;

// ============================================================================
// Inference Configuration
// ============================================================================

struct InferenceConfig {
    // Model parameters
    const char* weights_path   = nullptr;
    const char* prompt         = nullptr;

    // Generation parameters
    int         batch_size     = 1;
    int         max_seq_len    = 2048;
    int         max_tokens     = 512;
    float       temperature    = 0.7f;
    float       top_p          = 0.9f;
    int         top_k          = 50;
    uint64_t    seed           = 42;

    // Runtime options
    int         device_id      = 0;
    bool        benchmark_mode = false;
    bool        verbose        = false;
};

// ============================================================================
// Device Memory Layout
// ============================================================================

struct DeviceMemory {
    // Model weights (quantized)
    void*       weights_data;        // NVFP4 or FP8 packed weights
    void*       weight_scales;       // FP8 block scaling factors (NVFP4) or nullptr

    // Embeddings and norms (always FP16 — not quantized)
    half*       embed_tokens;        // [vocab_size, hidden_dim]
    half*       norm_weights;        // [num_layers * 2 + 1, hidden_dim]

    // KV cache
    half*       kv_cache;            // [num_layers, 2, batch, max_seq, num_kv_heads, head_dim]

    // Activation buffers (ping-pong)
    half*       activation_a;        // [batch, seq, hidden_dim]
    half*       activation_b;        // [batch, seq, hidden_dim]
    half*       current_activation;  // Points to activation_a or activation_b

    // Logits buffer
    half*       logits;              // [batch, vocab_size]

    // Workspace for cuBLAS/cuDNN
    void*       workspace;           // cuBLAS workspace (256 MB recommended)
    size_t      workspace_size;

    // Metadata
    size_t      total_allocated;
    WeightFormat format;
    cudaStream_t compute_stream;
    cudaStream_t copy_stream;
};

// ============================================================================
// Library Handles (initialized once, used globally)
// ============================================================================

struct LibraryHandles {
    void*       cublas_handle;       // cublasHandle_t
    void*       cublaslt_handle;     // cublasLtHandle_t
    void*       cudnn_handle;        // cudnnHandle_t
    void*       curand_generator;    // curandGenerator_t
    void*       cusolver_handle;     // cusolverDnHandle_t
    void*       cusparse_handle;     // cusparseHandle_t
#ifdef HAS_TRANSFORMER_ENGINE
    void*       te_handle;           // te_handle_t
#endif
#ifdef HAS_CUTENSOR
    void*       cutensor_handle;     // cutensorHandle_t
#endif
};

#endif // TYPES_H
