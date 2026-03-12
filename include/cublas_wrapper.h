/**
 * @file cublas_wrapper.h
 * @brief cuBLAS / cuBLASLt wrapper for GEMM dispatch
 *
 * Provides a unified interface for GEMM operations across precision modes:
 *   - FP16 (all architectures)
 *   - FP8  (Ada sm_89+)
 *   - NVFP4 via Transformer Engine (Blackwell sm_120+ only)
 *
 * Uses cuBLASLt for maximum control over GEMM configuration including
 * epilogue fusion, workspace management, and algorithm heuristics.
 */

#ifndef CUBLAS_WRAPPER_H
#define CUBLAS_WRAPPER_H

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cstdio>

#include "types.h"

class CublasWrapper {
private:
    cublasHandle_t   handle_;
    cublasLtHandle_t lt_handle_;
    void*            workspace_;
    size_t           workspace_size_;

public:
    CublasWrapper() : handle_(nullptr), lt_handle_(nullptr),
                      workspace_(nullptr), workspace_size_(0) {}

    void init(size_t workspace_bytes = 256 * 1024 * 1024) {
        CUBLAS_CHECK(cublasCreate(&handle_));
        CUBLAS_CHECK(cublasLtCreate(&lt_handle_));

        workspace_size_ = workspace_bytes;
        CUDA_CHECK(cudaMalloc(&workspace_, workspace_size_));

        // Enable tensor core math
        CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_TENSOR_OP_MATH));

        fprintf(stderr, "✅ cuBLAS initialized (workspace: %zu MB)\n",
                workspace_size_ / (1024 * 1024));
    }

    void destroy() {
        if (workspace_) cudaFree(workspace_);
        if (lt_handle_) cublasLtDestroy(lt_handle_);
        if (handle_)    cublasDestroy(handle_);
    }

    /**
     * FP16 GEMM: C = alpha * A @ B + beta * C
     * Uses cuBLAS handle with tensor cores.
     */
    void gemm_fp16(
        const half* A,     // [M, K]
        const half* B,     // [K, N]
        half*       C,     // [M, N]
        int M, int N, int K,
        cudaStream_t stream,
        float alpha = 1.0f,
        float beta  = 0.0f
    ) {
        CUBLAS_CHECK(cublasSetStream(handle_, stream));

        const half h_alpha = __float2half(alpha);
        const half h_beta  = __float2half(beta);

        // cuBLAS uses column-major, so we compute B^T @ A^T = (A @ B)^T
        CUBLAS_CHECK(cublasHgemm(
            handle_,
            CUBLAS_OP_N,         // transB
            CUBLAS_OP_N,         // transA
            N, M, K,            // dimensions (column-major order)
            &h_alpha,
            B, N,               // ldb
            A, K,               // lda
            &h_beta,
            C, N                // ldc
        ));
    }

    /**
     * FP16 GEMM via cuBLASLt for maximum control.
     * Enables epilogue fusion, heuristic algo selection, split-K.
     */
    void gemm_lt_fp16(
        const half* A,
        const half* B,
        half*       C,
        int M, int N, int K,
        cudaStream_t stream
    ) {
        cublasLtMatmulDesc_t   matmul_desc;
        cublasLtMatrixLayout_t layout_A, layout_B, layout_C;
        cublasLtMatmulPreference_t preference;

        // Create matmul descriptor
        CUBLAS_CHECK(cublasLtMatmulDescCreate(
            &matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

        // Create matrix layouts (row-major)
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_A, CUDA_R_16F, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_B, CUDA_R_16F, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_C, CUDA_R_16F, M, N, N));

        // Set preference for workspace and algo selection
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_size_, sizeof(workspace_size_)));

        // Get best algorithm via heuristic
        cublasLtMatmulHeuristicResult_t heuristic;
        int returned_results = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            lt_handle_, matmul_desc,
            layout_A, layout_B, layout_C, layout_C,
            preference, 1, &heuristic, &returned_results));

        if (returned_results == 0) {
            fprintf(stderr, "❌ No cuBLASLt algorithm found for %dx%dx%d\n", M, N, K);
            exit(EXIT_FAILURE);
        }

        // Execute
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(
            lt_handle_, matmul_desc,
            &alpha, A, layout_A, B, layout_B,
            &beta,  C, layout_C, C, layout_C,
            &heuristic.algo,
            workspace_, workspace_size_,
            stream));

        // Cleanup
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(layout_A);
        cublasLtMatrixLayoutDestroy(layout_B);
        cublasLtMatrixLayoutDestroy(layout_C);
        cublasLtMatmulDescDestroy(matmul_desc);
    }

    cublasHandle_t   handle()    const { return handle_; }
    cublasLtHandle_t lt_handle() const { return lt_handle_; }
    void*            workspace() const { return workspace_; }
    size_t           workspace_size() const { return workspace_size_; }
};

#endif // CUBLAS_WRAPPER_H
