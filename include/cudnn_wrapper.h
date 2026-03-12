/**
 * @file cudnn_wrapper.h
 * @brief cuDNN wrapper for Flash Attention and normalization operations
 *
 * Provides GPU-accelerated multi-head attention (Flash Attention v2)
 * and normalization primitives via cuDNN 9.0+.
 */

#ifndef CUDNN_WRAPPER_H
#define CUDNN_WRAPPER_H

#include <cudnn.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>

#include "types.h"

class CudnnWrapper {
private:
    cudnnHandle_t handle_;

public:
    CudnnWrapper() : handle_(nullptr) {}

    void init() {
        CUDNN_CHECK(cudnnCreate(&handle_));
        fprintf(stderr, "✅ cuDNN initialized (version %d.%d.%d)\n",
                CUDNN_MAJOR, CUDNN_MINOR, CUDNN_PATCHLEVEL);
    }

    void destroy() {
        if (handle_) cudnnDestroy(handle_);
    }

    void set_stream(cudaStream_t stream) {
        CUDNN_CHECK(cudnnSetStream(handle_, stream));
    }

    cudnnHandle_t handle() const { return handle_; }
};

#endif // CUDNN_WRAPPER_H
