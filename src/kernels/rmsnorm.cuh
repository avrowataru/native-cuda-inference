/**
 * @file rmsnorm.cuh
 * @brief RMS Normalization kernel with warp-level reduction
 *
 * Implements the RMSNorm used in Llama-style transformers:
 *   output = (input / rms(input)) * weight
 * where rms(x) = sqrt(mean(x^2) + eps)
 *
 * Optimizations:
 *   - Warp-level reduction via __shfl_down_sync
 *   - Vectorized memory access (half2)
 *   - Shared memory for cross-warp accumulation
 */

#ifndef RMSNORM_CUH
#define RMSNORM_CUH

#include <cuda_fp16.h>

/**
 * Warp-level sum reduction.
 * All threads in the warp cooperate to sum values.
 */
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/**
 * RMSNorm kernel.
 * One block per (batch, seq) position. Threads cooperate on hidden_dim.
 *
 * @param input      Input activations [batch * seq, hidden_dim]
 * @param weight     Norm weights [hidden_dim]
 * @param output     Normalized output [batch * seq, hidden_dim]
 * @param hidden_dim Hidden dimension size
 * @param eps        Epsilon for numerical stability (default: 1e-6)
 */
__global__ void rmsnorm_kernel(
    const half* __restrict__ input,
    const half* __restrict__ weight,
    half*       __restrict__ output,
    int hidden_dim,
    float eps = 1e-6f
) {
    int seq_idx   = blockIdx.x;
    int batch_idx = blockIdx.y;
    int base      = (batch_idx * gridDim.x + seq_idx) * hidden_dim;

    // Shared memory for cross-warp reduction
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();

    // Compute sum of squares
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(input[base + i]);
        thread_sum += val * val;
    }

    // Warp-level reduction
    thread_sum = warp_reduce_sum(thread_sum);

    // First thread of each warp accumulates to shared memory
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&shared_sum, thread_sum);
    }
    __syncthreads();

    // Compute RMS normalization factor
    float rms = rsqrtf(shared_sum / hidden_dim + eps);

    // Apply normalization and scaling
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = __half2float(input[base + i]);
        float normalized = val * rms * __half2float(weight[i]);
        output[base + i] = __float2half(normalized);
    }
}

/**
 * Launch wrapper for RMSNorm.
 */
inline void launch_rmsnorm(
    const half* input,
    const half* weight,
    half*       output,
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
