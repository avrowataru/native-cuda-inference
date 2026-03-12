/**
 * @file main.cu
 * @brief Entry point for the Native CUDA LLM Inference Engine
 *
 * Usage:
 *   llm_nvfp4 --weights <path> --prompt "text" [options]
 *
 * Supported GPU architectures:
 *   - Ada Lovelace  (sm_89)  : RTX 40xx, RTX 6000 Ada
 *   - Blackwell     (sm_120) : RTX 50xx
 *   - GB10          (sm_121) : Grace Blackwell Superchip
 */

#include "types.h"
#include "gpu_targets.h"
#include "model_config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

// Forward declarations
extern void init_all_libraries(const gpu::DetectedGPU& gpu, cudaStream_t stream);
extern void destroy_all_libraries();
extern DeviceMemory allocate_device_memory(
    const InferenceConfig& config, WeightFormat format,
    const gpu::DetectedGPU& gpu);
extern void free_device_memory(DeviceMemory& mem);
extern void load_weights_to_device(const char* weights_path, DeviceMemory& mem);

// ============================================================================
// Command-line Argument Parsing
// ============================================================================

static void print_usage(const char* prog) {
    printf("Native CUDA LLM Inference Engine (CUDA 13)\n");
    printf("============================================\n\n");
    printf("Usage: %s --weights <path> --prompt \"text\" [options]\n\n", prog);
    printf("Required:\n");
    printf("  --weights <path>    Path to binary weight file (.bin)\n");
    printf("  --prompt <text>     Input prompt text\n\n");
    printf("Options:\n");
    printf("  --max-tokens <n>    Maximum tokens to generate (default: 512)\n");
    printf("  --temperature <f>   Sampling temperature (default: 0.7)\n");
    printf("  --top-p <f>         Top-p nucleus sampling (default: 0.9)\n");
    printf("  --top-k <n>         Top-k sampling (default: 50)\n");
    printf("  --batch-size <n>    Batch size (default: 1)\n");
    printf("  --max-seq-len <n>   Max sequence length (default: 2048)\n");
    printf("  --seed <n>          Random seed (default: 42)\n");
    printf("  --device <n>        GPU device ID (default: 0)\n");
    printf("  --benchmark         Enable benchmark mode\n");
    printf("  --verbose           Enable verbose output\n");
    printf("  --help              Show this help message\n\n");
    printf("Supported GPUs:\n");
    printf("  Ada Lovelace (sm_89):  RTX 4070/4080/4090, RTX 6000 Ada\n");
    printf("  Blackwell (sm_120):    RTX 5070/5080/5090\n");
    printf("  GB10 (sm_121):         Grace Blackwell Superchip\n\n");
    printf("Libraries: cuBLAS, cuDNN, cuRAND, cuSOLVER, cuSPARSE, cuTENSOR, NPP, TE\n");
}

static InferenceConfig parse_args(int argc, char* argv[]) {
    InferenceConfig config;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            config.weights_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            config.prompt = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            config.max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            config.temperature = atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            config.top_p = atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            config.top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) {
            config.batch_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-seq-len") == 0 && i + 1 < argc) {
            config.max_seq_len = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            config.seed = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            config.device_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--benchmark") == 0) {
            config.benchmark_mode = true;
        } else if (strcmp(argv[i], "--verbose") == 0) {
            config.verbose = true;
        } else if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            exit(EXIT_SUCCESS);
        } else {
            fprintf(stderr, "❌ Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            exit(EXIT_FAILURE);
        }
    }

    return config;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    // Print banner
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════╗\n");
    printf("║   Native CUDA LLM Inference Engine                   ║\n");
    printf("║   NVFP4 / FP8 / FP16 — Ada · Blackwell · GB10       ║\n");
    printf("║   CUDA 13 + cuBLAS + cuDNN + cuRAND + cuTENSOR       ║\n");
    printf("╚═══════════════════════════════════════════════════════╝\n\n");

    // Parse arguments
    InferenceConfig config = parse_args(argc, argv);

    if (!config.weights_path || !config.prompt) {
        fprintf(stderr, "❌ --weights and --prompt are required\n\n");
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // ── Step 1: Detect GPU ──
    fprintf(stderr, "🔍 Detecting GPU...\n");
    gpu::DetectedGPU gpu = gpu::detect_gpu(config.device_id);
    gpu::print_gpu_info(gpu);

    if (!gpu.is_supported) {
        fprintf(stderr, "❌ GPU not supported. Exiting.\n");
        return EXIT_FAILURE;
    }

    // Determine weight format based on GPU capability
    WeightFormat format;
    if (gpu.features.has_nvfp4) {
        format = WeightFormat::NVFP4;
        fprintf(stderr, "📊 Using NVFP4 precision (Blackwell tensor cores)\n");
    } else if (gpu.features.has_fp8) {
        format = WeightFormat::FP8;
        fprintf(stderr, "📊 Using FP8 precision (Ada tensor cores)\n");
    } else {
        format = WeightFormat::FP16;
        fprintf(stderr, "📊 Using FP16 precision (fallback)\n");
    }

    // ── Step 2: Allocate memory ──
    DeviceMemory mem = allocate_device_memory(config, format, gpu);

    // ── Step 3: Initialize libraries ──
    init_all_libraries(gpu, mem.compute_stream);

    // ── Step 4: Load weights ──
    load_weights_to_device(config.weights_path, mem);

    // ── Step 5: Run inference ──
    fprintf(stderr, "\n🚀 Starting inference...\n");
    fprintf(stderr, "   Prompt: \"%s\"\n", config.prompt);
    fprintf(stderr, "   Max tokens: %d\n", config.max_tokens);
    fprintf(stderr, "   Temperature: %.2f\n", config.temperature);
    fprintf(stderr, "   Top-p: %.2f\n\n", config.top_p);

    auto start = std::chrono::high_resolution_clock::now();

    // TODO: Tokenize prompt (requires tokenizer implementation)
    // TODO: Create LLMEngine and run generation loop
    // For now, this is the scaffolding that will be filled in

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    if (config.benchmark_mode) {
        printf("\n📊 Benchmark Results:\n");
        printf("   Total time: %lld ms\n", (long long)duration.count());
        printf("   GPU: %s\n", gpu.name);
        printf("   Format: %s\n",
               format == WeightFormat::NVFP4 ? "NVFP4" :
               format == WeightFormat::FP8   ? "FP8" : "FP16");
    }

    // ── Cleanup ──
    destroy_all_libraries();
    free_device_memory(mem);

    fprintf(stderr, "\n✅ Done.\n");
    return EXIT_SUCCESS;
}
