/**
 * @file llm_engine.cu
 * @brief Core LLM inference engine — transformer forward pass
 *
 * Orchestrates the full inference pipeline:
 *   1. Token embedding
 *   2. N transformer layers (RMSNorm → QKV → RoPE → Attention → MLP)
 *   3. Final norm → LM head → sampling
 *
 * Dispatches to architecture-specific paths:
 *   - Blackwell/GB10: NVFP4 GEMM via Transformer Engine
 *   - Ada: FP8/FP16 GEMM via cuBLAS
 */

#include "types.h"
#include "model_config.h"
#include "gpu_targets.h"
#include "cublas_wrapper.h"
#include "cudnn_wrapper.h"
#include "te_wrapper.h"

#include "kernels/embedding.cuh"
#include "kernels/rmsnorm.cuh"
#include "kernels/rope.cuh"
#include "kernels/attention.cuh"
#include "kernels/mlp.cuh"
#include "kernels/sampling.cuh"

#include <cstdio>
#include <cstring>
#include <algorithm>

// Forward declarations from library_init.cu
extern CublasWrapper&            get_cublas();
extern CudnnWrapper&             get_cudnn();
extern TransformerEngineWrapper& get_te();
extern curandGenerator_t         get_curand();

/**
 * Core inference engine.
 */
class LLMEngine {
private:
    DeviceMemory         mem_;
    InferenceConfig      config_;
    gpu::DetectedGPU     gpu_;
    gpu::KernelConfig    kernel_cfg_;
    int                  generated_tokens_;

public:
    LLMEngine(
        const InferenceConfig& config,
        DeviceMemory& mem,
        const gpu::DetectedGPU& gpu
    ) : config_(config), mem_(mem), gpu_(gpu), generated_tokens_(0)
    {
        kernel_cfg_ = gpu::get_kernel_config(gpu_);

        fprintf(stderr, "🚀 LLM Engine initialized\n");
        fprintf(stderr, "   Architecture: %s (sm_%d%d)\n",
                gpu_.name, gpu_.compute_major, gpu_.compute_minor);
        fprintf(stderr, "   Precision: %s\n",
                kernel_cfg_.use_nvfp4 ? "NVFP4 (Tensor Engine)" :
                kernel_cfg_.use_fp8   ? "FP8 (cuBLAS)" : "FP16 (cuBLAS)");
        fprintf(stderr, "   Batch size: %d, Max seq: %d\n",
                config_.batch_size, config_.max_seq_len);
    }

    /**
     * Generate a single next token given input tokens.
     *
     * @param input_tokens  Array of input token IDs
     * @param num_tokens    Number of input tokens
     * @param pos_offset    Position offset (for KV cache continuation)
     * @return              Generated token ID
     */
    int generate_token(const int* input_tokens, int num_tokens, int pos_offset) {
        using namespace ModelConfig;

        half* current = mem_.activation_a;
        half* next    = mem_.activation_b;

        // === Stage 1: Embedding ===
        int* d_tokens;
        CUDA_CHECK(cudaMalloc(&d_tokens, num_tokens * sizeof(int)));
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, input_tokens,
                                    num_tokens * sizeof(int),
                                    cudaMemcpyHostToDevice,
                                    mem_.compute_stream));

        launch_embedding_lookup(
            d_tokens, mem_.embed_tokens, current,
            num_tokens, HIDDEN_DIM, mem_.compute_stream
        );

        // === Stage 2: Transformer layers ===
        for (int layer = 0; layer < NUM_LAYERS; layer++) {
            // Pre-attention RMSNorm
            launch_rmsnorm(
                current,
                mem_.norm_weights + (layer * 2) * HIDDEN_DIM,
                next,
                config_.batch_size, num_tokens, HIDDEN_DIM,
                mem_.compute_stream
            );

            // QKV projection (dispatch by architecture)
            // TODO: Full implementation with TE/cuBLAS dispatch

            // RoPE on Q and K
            // TODO: Split QKV buffer and apply RoPE

            // KV cache update
            // TODO: launch_update_kv_cache(...)

            // Flash Attention (via cuDNN or TE)
            // TODO: Flash attention dispatch

            // Attention output projection
            // TODO: GEMM dispatch

            // Residual connection
            // TODO: launch_residual_add(...)

            // Pre-MLP RMSNorm
            launch_rmsnorm(
                current,
                mem_.norm_weights + (layer * 2 + 1) * HIDDEN_DIM,
                next,
                config_.batch_size, num_tokens, HIDDEN_DIM,
                mem_.compute_stream
            );

            // MLP: gate + up + silu_multiply + down
            // TODO: Full MLP GEMM dispatch

            // Residual connection
            // TODO: launch_residual_add(...)

            std::swap(current, next);
        }

        // === Stage 3: Final norm ===
        launch_rmsnorm(
            current,
            mem_.norm_weights + (NUM_LAYERS * 2) * HIDDEN_DIM,
            next,
            config_.batch_size, 1, HIDDEN_DIM,
            mem_.compute_stream
        );

        // === Stage 4: LM head + sampling ===
        // TODO: LM head GEMM projection
        // TODO: Temperature scaling + top-p sampling

        // Placeholder: return 0 (will be replaced with actual sampling)
        CUDA_CHECK(cudaFree(d_tokens));
        generated_tokens_++;
        return 0;
    }

    int get_generated_count() const { return generated_tokens_; }
};
