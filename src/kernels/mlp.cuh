/**
 * @file mlp.cuh
 * @brief MLP activation kernels (SiLU, element-wise multiply)
 *
 * Implements the SwiGLU activation used in Llama-style transformers:
 *   output = SiLU(gate) * up
 * where SiLU(x) = x * sigmoid(x)
 *
 * The actual gate/up/down projections are GEMM ops handled by
 * cuBLAS or Transformer Engine.
 */

#ifndef MLP_CUH
#define MLP_CUH

#include <cuda_fp16.h>

/**
 * SiLU (Swish) activation: x * sigmoid(x)
 */
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

/**
 * Fused SiLU-multiply kernel.
 * Computes: output[i] = SiLU(gate[i]) * up[i]
 *
 * @param gate    Gate projection output [batch*seq, intermediate_dim]
 * @param up      Up projection output   [batch*seq, intermediate_dim]
 * @param output  Fused SiLU*up result   [batch*seq, intermediate_dim]
 * @param n       Total number of elements
 */
__global__ void silu_multiply_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half*       __restrict__ output,
    int n
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    float g = __half2float(gate[idx]);
    float u = __half2float(up[idx]);
    float result = silu(g) * u;
    output[idx] = __float2half(result);
}

/**
 * Vectorized SiLU-multiply using half2 for 2x throughput.
 * Input size must be a multiple of 2.
 */
__global__ void silu_multiply_kernel_vec2(
    const half2* __restrict__ gate,
    const half2* __restrict__ up,
    half2*       __restrict__ output,
    int n_half2
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_half2) return;

    half2 g = gate[idx];
    half2 u = up[idx];

    float g0 = __half2float(g.x);
    float g1 = __half2float(g.y);
    float u0 = __half2float(u.x);
    float u1 = __half2float(u.y);

    half2 result;
    result.x = __float2half(silu(g0) * u0);
    result.y = __float2half(silu(g1) * u1);

    output[idx] = result;
}

/**
 * Launch wrapper for SiLU-multiply.
 * Automatically selects vectorized path when possible.
 */
inline void launch_silu_multiply(
    const half* gate,
    const half* up,
    half*       output,
    int total_elements,
    cudaStream_t stream
) {
    int threads = 256;

    if (total_elements % 2 == 0) {
        // Use vectorized kernel
        int n_vec = total_elements / 2;
        int blocks = (n_vec + threads - 1) / threads;
        silu_multiply_kernel_vec2<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const half2*>(gate),
            reinterpret_cast<const half2*>(up),
            reinterpret_cast<half2*>(output),
            n_vec
        );
    } else {
        int blocks = (total_elements + threads - 1) / threads;
        silu_multiply_kernel<<<blocks, threads, 0, stream>>>(
            gate, up, output, total_elements
        );
    }
}

/**
 * Residual add kernel: output = x + residual
 * Used after attention and MLP blocks.
 */
__global__ void residual_add_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    half*       __restrict__ output,
    int n
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    float a = __half2float(x[idx]);
    float b = __half2float(residual[idx]);
    output[idx] = __float2half(a + b);
}

inline void launch_residual_add(
    const half* x,
    const half* residual,
    half*       output,
    int total_elements,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks  = (total_elements + threads - 1) / threads;
    residual_add_kernel<<<blocks, threads, 0, stream>>>(
        x, residual, output, total_elements
    );
}

#endif // MLP_CUH
