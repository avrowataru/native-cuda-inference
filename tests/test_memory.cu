/**
 * @file test_memory.cu
 * @brief Memory management unit tests
 *
 * Tests arena allocation, alignment, and VRAM budget calculations.
 */

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "types.h"
#include "gpu_targets.h"

// Forward declarations
extern DeviceMemory allocate_device_memory(
    const InferenceConfig& config, WeightFormat format,
    const gpu::DetectedGPU& gpu);
extern void free_device_memory(DeviceMemory& mem);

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

static void test_arena_allocation() {
    fprintf(stderr, "\n🧪 Testing arena allocation...\n");

    gpu::DetectedGPU gpu = gpu::detect_gpu(0);
    if (!gpu.is_supported) {
        fprintf(stderr, "  ⚠️  SKIP: GPU not in supported list\n");
        return;
    }

    InferenceConfig config;
    config.batch_size   = 1;
    config.max_seq_len  = 512;
    config.max_tokens   = 64;

    DeviceMemory mem = allocate_device_memory(config, WeightFormat::FP16, gpu);

    TEST_ASSERT(mem.weights_data != nullptr, "weights_data should be non-null");
    TEST_ASSERT(mem.embed_tokens != nullptr, "embed_tokens should be non-null");
    TEST_ASSERT(mem.kv_cache != nullptr, "kv_cache should be non-null");
    TEST_ASSERT(mem.activation_a != nullptr, "activation_a should be non-null");
    TEST_ASSERT(mem.activation_b != nullptr, "activation_b should be non-null");
    TEST_ASSERT(mem.logits != nullptr, "logits should be non-null");
    TEST_ASSERT(mem.total_allocated > 0, "total_allocated should be > 0");
    TEST_ASSERT(mem.compute_stream != nullptr, "compute_stream should be created");

    // Check 256-byte alignment
    TEST_ASSERT((uintptr_t)mem.weights_data % 256 == 0, "weights_data alignment");
    TEST_ASSERT((uintptr_t)mem.embed_tokens % 256 == 0, "embed_tokens alignment");
    TEST_ASSERT((uintptr_t)mem.kv_cache % 256 == 0, "kv_cache alignment");

    free_device_memory(mem);
    TEST_PASS("Arena allocation and alignment");
}

static void test_gpu_detection() {
    fprintf(stderr, "\n🧪 Testing GPU detection...\n");

    gpu::DetectedGPU gpu = gpu::detect_gpu(0);

    TEST_ASSERT(strlen(gpu.name) > 0, "GPU name should be non-empty");
    TEST_ASSERT(gpu.total_vram > 0, "Total VRAM should be > 0");
    TEST_ASSERT(gpu.sm_count > 0, "SM count should be > 0");

    gpu::print_gpu_info(gpu);
    TEST_PASS("GPU detection");
}

int main() {
    printf("\n");
    printf("╔═══════════════════════════════════════════╗\n");
    printf("║   Memory Management Tests                 ║\n");
    printf("╚═══════════════════════════════════════════╝\n");

    test_gpu_detection();
    test_arena_allocation();

    printf("\n═══════════════════════════════════════════\n");
    printf(" Results: %d passed, %d failed\n", tests_passed, tests_failed);
    printf("═══════════════════════════════════════════\n\n");

    return tests_failed > 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
