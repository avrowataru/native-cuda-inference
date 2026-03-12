/**
 * @file sampling.cuh
 * @brief Token sampling kernels (temperature, top-k, top-p)
 *
 * GPU-accelerated sampling from logit distributions using cuRAND.
 * Supports temperature scaling, top-k truncation, and nucleus (top-p) sampling.
 */

#ifndef SAMPLING_CUH
#define SAMPLING_CUH

#include <cuda_fp16.h>
#include <curand_kernel.h>
#include <float.h>

/**
 * Apply temperature scaling to logits in-place.
 *
 * @param logits       Logit values [vocab_size]
 * @param temperature  Temperature (>1 = more random, <1 = more focused)
 * @param vocab_size   Vocabulary size
 */
__global__ void temperature_scale_kernel(
    half*  __restrict__ logits,
    float  temperature,
    int    vocab_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= vocab_size) return;

    float val = __half2float(logits[idx]);
    logits[idx] = __float2half(val / temperature);
}

/**
 * Online softmax kernel.
 * Computes softmax in a numerically stable way (subtract max first).
 * Writes probabilities to output buffer.
 *
 * @param logits       Input logits [vocab_size]
 * @param probs        Output probabilities [vocab_size]
 * @param vocab_size   Vocabulary size
 */
__global__ void softmax_kernel(
    const half* __restrict__ logits,
    float*      __restrict__ probs,
    int vocab_size
) {
    // Phase 1: Find max (block-level reduction)
    extern __shared__ float sdata[];

    float thread_max = -FLT_MAX;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float val = __half2float(logits[i]);
        thread_max = fmaxf(thread_max, val);
    }

    sdata[threadIdx.x] = thread_max;
    __syncthreads();

    // Warp reduction for max
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float max_val = sdata[0];
    __syncthreads();

    // Phase 2: Compute exp(x - max) and sum
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float val = expf(__half2float(logits[i]) - max_val);
        probs[i]  = val;
        thread_sum += val;
    }

    sdata[threadIdx.x] = thread_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float total_sum = sdata[0];

    // Phase 3: Normalize
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        probs[i] /= total_sum;
    }
}

/**
 * Greedy sampling (argmax).
 * Simple single-thread scan for correctness.
 *
 * @param probs       Probability distribution [vocab_size]
 * @param output      Selected token ID
 * @param vocab_size  Vocabulary size
 */
__global__ void argmax_kernel(
    const float* __restrict__ probs,
    int*         __restrict__ output,
    int vocab_size
) {
    float max_prob = -FLT_MAX;
    int   max_idx  = 0;

    for (int i = 0; i < vocab_size; i++) {
        if (probs[i] > max_prob) {
            max_prob = probs[i];
            max_idx  = i;
        }
    }

    *output = max_idx;
}

/**
 * Top-p (nucleus) sampling kernel.
 * NOTE: This is a simplified version. Production would use
 * bitonic sort + prefix sum for full GPU parallelism.
 *
 * @param probs       Sorted probabilities [vocab_size]
 * @param indices     Sorted indices [vocab_size]
 * @param output      Selected token ID
 * @param top_p       Nucleus probability threshold
 * @param rand_val    Random uniform [0,1) value from cuRAND
 * @param vocab_size  Vocabulary size
 */
__global__ void top_p_sample_kernel(
    const float* __restrict__ probs,
    const int*   __restrict__ indices,
    int*         __restrict__ output,
    float top_p,
    float rand_val,
    int   vocab_size
) {
    // Cumulative sum until we exceed top_p
    float cum_prob = 0.0f;
    int   cutoff   = vocab_size;

    for (int i = 0; i < vocab_size; i++) {
        cum_prob += probs[i];
        if (cum_prob >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    // Renormalize truncated distribution
    float renorm_sum = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        renorm_sum += probs[i];
    }

    // Sample from truncated distribution
    float target = rand_val * renorm_sum;
    float running = 0.0f;

    for (int i = 0; i < cutoff; i++) {
        running += probs[i];
        if (running >= target) {
            *output = indices[i];
            return;
        }
    }

    // Fallback to last token in truncated set
    *output = indices[cutoff - 1];
}

#endif // SAMPLING_CUH
