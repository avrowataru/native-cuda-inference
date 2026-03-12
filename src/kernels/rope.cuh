/**
 * @file rope.cuh
 * @brief Rotary Position Embedding (RoPE) kernel
 *
 * Applies rotary position embeddings to query and key tensors.
 * Each thread processes a pair of dimensions (cos/sin rotation).
 */

#ifndef ROPE_CUH
#define ROPE_CUH

#include <cuda_fp16.h>
#include <cmath>

/**
 * RoPE kernel — applies rotary position embedding in-place.
 * Processes dimension pairs (2i, 2i+1) with cached sin/cos frequencies.
 *
 * @param qk          Q or K tensor [batch, seq, num_heads, head_dim]
 * @param pos_offset  Position offset for KV cache continuation
 * @param head_dim    Per-head dimension
 * @param num_heads   Number of attention heads
 * @param seq_len     Current sequence length
 * @param theta       RoPE frequency base (default: 10000)
 */
__global__ void rope_kernel(
    half* __restrict__ qk,
    int pos_offset,
    int head_dim,
    int num_heads,
    int seq_len,
    float theta = 10000.0f
) {
    int seq_idx   = blockIdx.x;
    int head_idx  = blockIdx.y;
    int batch_idx = blockIdx.z;

    // Process dimension pairs
    int dim_idx = threadIdx.x * 2;
    if (dim_idx >= head_dim) return;

    int pos = pos_offset + seq_idx;

    // Compute rotation frequency
    float freq  = 1.0f / powf(theta, (float)dim_idx / head_dim);
    float angle = pos * freq;

    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    // Apply rotation
    int base = ((batch_idx * seq_len + seq_idx) * num_heads + head_idx) * head_dim + dim_idx;

    float q0 = __half2float(qk[base]);
    float q1 = __half2float(qk[base + 1]);

    qk[base]     = __float2half(q0 * cos_a - q1 * sin_a);
    qk[base + 1] = __float2half(q0 * sin_a + q1 * cos_a);
}

/**
 * Launch wrapper for RoPE.
 */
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
