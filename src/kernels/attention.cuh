/**
 * @file attention.cuh
 * @brief Multi-head attention kernels
 *
 * Provides KV cache management and attention output computation.
 * For Flash Attention, delegates to cuDNN or Transformer Engine.
 * Custom softmax + attention kernel for small sequence lengths.
 */

#ifndef ATTENTION_CUH
#define ATTENTION_CUH

#include <cuda_fp16.h>
#include <float.h>

/**
 * Update KV cache with new key/value vectors.
 * Copies the new K and V into the appropriate cache positions.
 *
 * @param kv_cache   KV cache [num_layers, 2, batch, max_seq, num_kv_heads, head_dim]
 * @param new_k      New key tensor [batch, seq_len, num_kv_heads, head_dim]
 * @param new_v      New value tensor [batch, seq_len, num_kv_heads, head_dim]
 * @param layer      Current layer index
 * @param pos        Position offset in cache
 * @param seq_len    Number of new positions to write
 * @param max_seq    Maximum sequence length
 * @param num_kv_heads  Number of KV heads
 * @param head_dim   Per-head dimension
 */
__global__ void update_kv_cache_kernel(
    half*       __restrict__ kv_cache,
    const half* __restrict__ new_k,
    const half* __restrict__ new_v,
    int layer,
    int pos,
    int seq_len,
    int max_seq,
    int num_kv_heads,
    int head_dim,
    int num_layers
) {
    int idx       = threadIdx.x + blockIdx.x * blockDim.x;
    int total_elems = seq_len * num_kv_heads * head_dim;
    if (idx >= total_elems) return;

    int batch_idx = blockIdx.y;

    // Decode indices
    int head_dim_idx = idx % head_dim;
    int kv_head_idx  = (idx / head_dim) % num_kv_heads;
    int seq_idx      = idx / (head_dim * num_kv_heads);

    // Cache layout: [num_layers, 2, batch, max_seq, num_kv_heads, head_dim]
    int cache_pos = pos + seq_idx;
    int cache_stride = max_seq * num_kv_heads * head_dim;
    int batch_stride = cache_stride;

    // K cache offset (kv_type=0)
    int k_offset = ((layer * 2 + 0) * gridDim.y + batch_idx) * cache_stride
                 + (cache_pos * num_kv_heads + kv_head_idx) * head_dim
                 + head_dim_idx;

    // V cache offset (kv_type=1)
    int v_offset = ((layer * 2 + 1) * gridDim.y + batch_idx) * cache_stride
                 + (cache_pos * num_kv_heads + kv_head_idx) * head_dim
                 + head_dim_idx;

    // Source offset
    int src_offset = (batch_idx * seq_len + seq_idx) * num_kv_heads * head_dim
                   + kv_head_idx * head_dim + head_dim_idx;

    kv_cache[k_offset] = new_k[src_offset];
    kv_cache[v_offset] = new_v[src_offset];
}

/**
 * Launch wrapper for KV cache update.
 */
inline void launch_update_kv_cache(
    half* kv_cache,
    const half* new_k,
    const half* new_v,
    int layer,
    int pos,
    int batch_size,
    int seq_len,
    int max_seq,
    int num_kv_heads,
    int head_dim,
    int num_layers,
    cudaStream_t stream
) {
    int total_elems = seq_len * num_kv_heads * head_dim;
    int threads = 256;
    dim3 grid((total_elems + threads - 1) / threads, batch_size);

    update_kv_cache_kernel<<<grid, threads, 0, stream>>>(
        kv_cache, new_k, new_v,
        layer, pos, seq_len, max_seq,
        num_kv_heads, head_dim, num_layers
    );
}

#endif // ATTENTION_CUH
