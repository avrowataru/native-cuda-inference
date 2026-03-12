/**
 * @file embedding.cuh
 * @brief Token embedding lookup kernel
 *
 * Simple parallel lookup into the embedding table.
 * Embedding weights are always stored in FP16 (not quantized).
 */

#ifndef EMBEDDING_CUH
#define EMBEDDING_CUH

#include <cuda_fp16.h>

/**
 * Parallel embedding lookup.
 * Each block handles one token, threads cooperate on the hidden dimension.
 *
 * @param token_ids      Input token IDs [batch_size]
 * @param embed_table    Embedding table [vocab_size, hidden_dim]
 * @param output         Output embeddings [batch_size, hidden_dim]
 * @param hidden_dim     Hidden dimension size
 */
__global__ void embedding_lookup_kernel(
    const int*  __restrict__ token_ids,
    const half* __restrict__ embed_table,
    half*       __restrict__ output,
    int hidden_dim
) {
    int batch_idx = blockIdx.x;
    int token_id  = token_ids[batch_idx];
    int idx       = threadIdx.x + blockIdx.y * blockDim.x;

    if (idx < hidden_dim) {
        output[batch_idx * hidden_dim + idx] =
            embed_table[token_id * hidden_dim + idx];
    }
}

/**
 * Launch wrapper for embedding lookup.
 */
inline void launch_embedding_lookup(
    const int*  token_ids,
    const half* embed_table,
    half*       output,
    int batch_size,
    int hidden_dim,
    cudaStream_t stream
) {
    int threads = 256;
    dim3 grid(batch_size, (hidden_dim + threads - 1) / threads);

    embedding_lookup_kernel<<<grid, threads, 0, stream>>>(
        token_ids, embed_table, output, hidden_dim
    );
}

#endif // EMBEDDING_CUH
