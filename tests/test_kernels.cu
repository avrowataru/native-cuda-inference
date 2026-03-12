/**
 * @file test_kernels.cu
 * @brief Unit tests for custom CUDA kernels
 *
 * Tests each kernel against CPU reference implementations.
 * Run: ./test_kernels
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>

#include "types.h"
#include "kernels/rmsnorm.cuh"
#include "kernels/rope.cuh"
#include "kernels/embedding.cuh"
#include "kernels/mlp.cuh"

// ============================================================================
// Test Framework (minimal)
// ============================================================================

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST_ASSERT(cond, msg) do {                            \
    if (!(cond)) {                                             \
        fprintf(stderr, "  ❌ FAIL: %s (line %d)\n", msg, __LINE__); \
        tests_failed++;                                        \
        return;                                                \
    }                                                          \
} while(0)

#define TEST_PASS(name) do {                                   \
    fprintf(stderr, "  ✅ PASS: %s\n", name);                  \
    tests_passed++;                                            \
} while(0)

// Compare FP16 arrays with tolerance
static bool compare_fp16(const half* a, const half* b, int n, float tol = 1e-2f) {
    for (int i = 0; i < n; i++) {
        float va = __half2float(a[i]);
        float vb = __half2float(b[i]);
        if (fabsf(va - vb) > tol) {
            fprintf(stderr, "    Mismatch at [%d]: got %.6f, expected %.6f\n",
                    i, va, vb);
            return false;
        }
    }
    return true;
}

// ============================================================================
// RMSNorm Test
// ============================================================================

static void cpu_rmsnorm(const float* input, const float* weight, float* output,
                        int hidden_dim, float eps = 1e-6f) {
    float sum_sq = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        sum_sq += input[i] * input[i];
    }
    float rms = 1.0f / sqrtf(sum_sq / hidden_dim + eps);
    for (int i = 0; i < hidden_dim; i++) {
        output[i] = input[i] * rms * weight[i];
    }
}

static void test_rmsnorm() {
    fprintf(stderr, "\n🧪 Testing RMSNorm kernel...\n");

    const int hidden = 128;

    float h_input[128], h_weight[128], h_expected[128];
    srand(42);
    for (int i = 0; i < hidden; i++) {
        h_input[i]  = (float)rand() / RAND_MAX - 0.5f;
        h_weight[i] = (float)rand() / RAND_MAX * 2.0f;
    }

    cpu_rmsnorm(h_input, h_weight, h_expected, hidden);

    // Convert to half
    half h_input_h[128], h_weight_h[128];
    for (int i = 0; i < hidden; i++) {
        h_input_h[i]  = __float2half(h_input[i]);
        h_weight_h[i] = __float2half(h_weight[i]);
    }

    half *d_input, *d_weight, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input,  hidden * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_weight, hidden * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_output, hidden * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_input,  h_input_h,  hidden * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, h_weight_h, hidden * sizeof(half), cudaMemcpyHostToDevice));

    launch_rmsnorm(d_input, d_weight, d_output, 1, 1, hidden, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    half h_output[128];
    CUDA_CHECK(cudaMemcpy(h_output, d_output, hidden * sizeof(half), cudaMemcpyDeviceToHost));

    // Compare
    half h_expected_h[128];
    for (int i = 0; i < hidden; i++) {
        h_expected_h[i] = __float2half(h_expected[i]);
    }

    TEST_ASSERT(compare_fp16(h_output, h_expected_h, hidden, 0.05f),
                "RMSNorm output mismatch");

    cudaFree(d_input);
    cudaFree(d_weight);
    cudaFree(d_output);

    TEST_PASS("RMSNorm");
}

// ============================================================================
// Embedding Test
// ============================================================================

static void test_embedding() {
    fprintf(stderr, "\n🧪 Testing Embedding kernel...\n");

    const int vocab = 100, hidden = 64, batch = 2;

    // Create embedding table
    half h_table[100 * 64];
    for (int i = 0; i < vocab * hidden; i++) {
        h_table[i] = __float2half((float)(i % 100) / 100.0f);
    }

    int h_tokens[2] = {5, 42};

    half *d_table, *d_output;
    int  *d_tokens;
    CUDA_CHECK(cudaMalloc(&d_table,  vocab * hidden * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_output, batch * hidden * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tokens, batch * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_table,  h_table,  vocab * hidden * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens, batch * sizeof(int), cudaMemcpyHostToDevice));

    launch_embedding_lookup(d_tokens, d_table, d_output, batch, hidden, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    half h_output[2 * 64];
    CUDA_CHECK(cudaMemcpy(h_output, d_output, batch * hidden * sizeof(half), cudaMemcpyDeviceToHost));

    // Verify: output[0] should equal table[5*hidden : 6*hidden]
    TEST_ASSERT(compare_fp16(h_output, &h_table[5 * hidden], hidden),
                "Embedding lookup token 5");
    TEST_ASSERT(compare_fp16(&h_output[hidden], &h_table[42 * hidden], hidden),
                "Embedding lookup token 42");

    cudaFree(d_table);
    cudaFree(d_output);
    cudaFree(d_tokens);

    TEST_PASS("Embedding");
}

// ============================================================================
// SiLU-Multiply Test
// ============================================================================

static void test_silu_multiply() {
    fprintf(stderr, "\n🧪 Testing SiLU-Multiply kernel...\n");

    const int n = 256;
    half h_gate[256], h_up[256];
    float h_expected[256];

    srand(123);
    for (int i = 0; i < n; i++) {
        float g = (float)rand() / RAND_MAX * 4.0f - 2.0f;
        float u = (float)rand() / RAND_MAX * 4.0f - 2.0f;
        h_gate[i] = __float2half(g);
        h_up[i]   = __float2half(u);
        h_expected[i] = (g / (1.0f + expf(-g))) * u;  // SiLU(g) * u
    }

    half *d_gate, *d_up, *d_out;
    CUDA_CHECK(cudaMalloc(&d_gate, n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up,   n * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out,  n * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_gate, h_gate, n * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up,   h_up,   n * sizeof(half), cudaMemcpyHostToDevice));

    launch_silu_multiply(d_gate, d_up, d_out, n, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    half h_output[256];
    CUDA_CHECK(cudaMemcpy(h_output, d_out, n * sizeof(half), cudaMemcpyDeviceToHost));

    half h_expected_h[256];
    for (int i = 0; i < n; i++) {
        h_expected_h[i] = __float2half(h_expected[i]);
    }

    TEST_ASSERT(compare_fp16(h_output, h_expected_h, n, 0.1f),
                "SiLU-Multiply output mismatch");

    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_out);

    TEST_PASS("SiLU-Multiply");
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("\n");
    printf("╔═══════════════════════════════════════════╗\n");
    printf("║   CUDA Kernel Unit Tests                  ║\n");
    printf("╚═══════════════════════════════════════════╝\n");

    // Check GPU
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "❌ No CUDA devices found\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);
    fprintf(stderr, "🖥️  Testing on: %s (sm_%d%d)\n", props.name, props.major, props.minor);

    // Run tests
    test_rmsnorm();
    test_embedding();
    test_silu_multiply();

    // Summary
    printf("\n═══════════════════════════════════════════\n");
    printf(" Results: %d passed, %d failed\n", tests_passed, tests_failed);
    printf("═══════════════════════════════════════════\n\n");

    return tests_failed > 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
