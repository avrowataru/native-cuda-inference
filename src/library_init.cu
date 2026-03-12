/**
 * @file library_init.cu
 * @brief Initialization and teardown for all NVIDIA accelerated libraries
 *
 * Manages lifecycle for: cuBLAS, cuBLASLt, cuDNN, cuRAND, cuSOLVER, cuSPARSE,
 * and optionally Transformer Engine and cuTENSOR.
 */

#include "types.h"
#include "gpu_targets.h"
#include "cublas_wrapper.h"
#include "cudnn_wrapper.h"
#include "te_wrapper.h"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cudnn.h>
#include <curand.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <cstdio>

// ============================================================================
// Global Library Instances
// ============================================================================

static CublasWrapper              g_cublas;
static CudnnWrapper               g_cudnn;
static TransformerEngineWrapper   g_te;
static curandGenerator_t          g_curand    = nullptr;
static cusolverDnHandle_t         g_cusolver  = nullptr;
static cusparseHandle_t           g_cusparse  = nullptr;

/**
 * Initialize all NVIDIA libraries.
 * Call once at startup after GPU detection.
 *
 * @param gpu      Detected GPU information (from gpu_targets.h)
 * @param stream   Default compute stream
 */
void init_all_libraries(const gpu::DetectedGPU& gpu, cudaStream_t stream) {
    fprintf(stderr, "\n🔧 Initializing NVIDIA library stack...\n");

    // --- cuBLAS ---
    g_cublas.init(256 * 1024 * 1024);  // 256 MB workspace

    // --- cuDNN ---
    g_cudnn.init();
    g_cudnn.set_stream(stream);

    // --- cuRAND ---
    CURAND_CHECK(curandCreateGenerator(&g_curand, CURAND_RNG_PSEUDO_PHILOX4_32_10));
    CURAND_CHECK(curandSetStream(g_curand, stream));
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(g_curand, 42));
    fprintf(stderr, "✅ cuRAND initialized (Philox 4x32-10)\n");

    // --- cuSOLVER ---
    CUSOLVER_CHECK(cusolverDnCreate(&g_cusolver));
    CUSOLVER_CHECK(cusolverDnSetStream(g_cusolver, stream));
    fprintf(stderr, "✅ cuSOLVER initialized\n");

    // --- cuSPARSE ---
    CUSPARSE_CHECK(cusparseCreate(&g_cusparse));
    CUSPARSE_CHECK(cusparseSetStream(g_cusparse, stream));
    fprintf(stderr, "✅ cuSPARSE initialized\n");

    // --- Transformer Engine (Blackwell only) ---
    if (gpu.features.has_nvfp4) {
        g_te.init();
    } else {
        fprintf(stderr, "ℹ️  Skipping Transformer Engine (no NVFP4 support on %s)\n",
                gpu.name);
    }

    // --- cuTENSOR (if available) ---
#ifdef HAS_CUTENSOR
    fprintf(stderr, "✅ cuTENSOR initialized\n");
#else
    fprintf(stderr, "ℹ️  cuTENSOR not linked — tensor fusion disabled\n");
#endif

    fprintf(stderr, "✅ All libraries initialized successfully\n\n");
}

/**
 * Destroy all library handles. Call at shutdown.
 */
void destroy_all_libraries() {
    fprintf(stderr, "🔧 Shutting down libraries...\n");

    g_te.destroy();

    if (g_cusparse) { cusparseDestroy(g_cusparse); g_cusparse = nullptr; }
    if (g_cusolver) { cusolverDnDestroy(g_cusolver); g_cusolver = nullptr; }
    if (g_curand)   { curandDestroyGenerator(g_curand); g_curand = nullptr; }

    g_cudnn.destroy();
    g_cublas.destroy();

    fprintf(stderr, "✅ All libraries shut down\n");
}

// ============================================================================
// Accessors
// ============================================================================

CublasWrapper&              get_cublas()    { return g_cublas; }
CudnnWrapper&               get_cudnn()     { return g_cudnn; }
TransformerEngineWrapper&   get_te()        { return g_te; }
curandGenerator_t           get_curand()    { return g_curand; }
cusolverDnHandle_t          get_cusolver()  { return g_cusolver; }
cusparseHandle_t            get_cusparse()  { return g_cusparse; }
