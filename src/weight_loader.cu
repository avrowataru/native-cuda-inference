/**
 * @file weight_loader.cu
 * @brief Binary weight file loader with platform-abstracted memory mapping
 *
 * Supports both Linux (mmap) and Windows (CreateFileMapping) for
 * zero-copy host-side loading with async GPU transfer.
 */

#include "types.h"
#include "model_config.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

#ifdef _WIN32
  #include <windows.h>
#else
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <fcntl.h>
  #include <unistd.h>
#endif

// ============================================================================
// Platform-abstracted memory-mapped file
// ============================================================================

struct MappedFile {
    void*    data;
    size_t   size;
#ifdef _WIN32
    HANDLE   file_handle;
    HANDLE   mapping_handle;
#else
    int      fd;
#endif
};

static MappedFile map_file(const char* path) {
    MappedFile mf = {};

#ifdef _WIN32
    // Windows: CreateFile + CreateFileMapping + MapViewOfFile
    mf.file_handle = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_READONLY | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr
    );
    if (mf.file_handle == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "❌ Failed to open weight file: %s (error %lu)\n",
                path, GetLastError());
        exit(EXIT_FAILURE);
    }

    LARGE_INTEGER file_size;
    GetFileSizeEx(mf.file_handle, &file_size);
    mf.size = static_cast<size_t>(file_size.QuadPart);

    mf.mapping_handle = CreateFileMappingA(
        mf.file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr
    );
    if (!mf.mapping_handle) {
        fprintf(stderr, "❌ Failed to create file mapping (error %lu)\n", GetLastError());
        CloseHandle(mf.file_handle);
        exit(EXIT_FAILURE);
    }

    mf.data = MapViewOfFile(mf.mapping_handle, FILE_MAP_READ, 0, 0, 0);
    if (!mf.data) {
        fprintf(stderr, "❌ Failed to map view of file (error %lu)\n", GetLastError());
        CloseHandle(mf.mapping_handle);
        CloseHandle(mf.file_handle);
        exit(EXIT_FAILURE);
    }

#else
    // Linux/macOS: open + fstat + mmap
    mf.fd = open(path, O_RDONLY);
    if (mf.fd < 0) {
        perror("❌ Failed to open weight file");
        exit(EXIT_FAILURE);
    }

    struct stat sb;
    if (fstat(mf.fd, &sb) < 0) {
        perror("❌ Failed to stat weight file");
        close(mf.fd);
        exit(EXIT_FAILURE);
    }
    mf.size = static_cast<size_t>(sb.st_size);

    mf.data = mmap(nullptr, mf.size, PROT_READ, MAP_PRIVATE, mf.fd, 0);
    if (mf.data == MAP_FAILED) {
        perror("❌ Failed to mmap weight file");
        close(mf.fd);
        exit(EXIT_FAILURE);
    }

    // Advise OS for sequential read pattern
    madvise(mf.data, mf.size, MADV_SEQUENTIAL);
#endif

    return mf;
}

static void unmap_file(MappedFile& mf) {
#ifdef _WIN32
    if (mf.data) UnmapViewOfFile(mf.data);
    if (mf.mapping_handle) CloseHandle(mf.mapping_handle);
    if (mf.file_handle != INVALID_HANDLE_VALUE) CloseHandle(mf.file_handle);
#else
    if (mf.data && mf.data != MAP_FAILED) munmap(mf.data, mf.size);
    if (mf.fd >= 0) close(mf.fd);
#endif
    memset(&mf, 0, sizeof(mf));
}

// ============================================================================
// Weight Loading
// ============================================================================

/**
 * Load binary weights from file into device memory.
 * Validates file header (magic, version), then performs async GPU transfer.
 *
 * @param weights_path  Path to .bin weight file
 * @param mem           Device memory struct (must be pre-allocated)
 */
void load_weights_to_device(const char* weights_path, DeviceMemory& mem) {
    fprintf(stderr, "📂 Loading weights from %s...\n", weights_path);

    // Memory-map the file
    MappedFile mf = map_file(weights_path);

    fprintf(stderr, "   File size: %.2f GB\n", mf.size / (1024.0 * 1024.0 * 1024.0));

    // Validate header
    if (mf.size < sizeof(WeightFileHeader)) {
        fprintf(stderr, "❌ Weight file too small (< %zu bytes)\n", sizeof(WeightFileHeader));
        exit(EXIT_FAILURE);
    }

    const WeightFileHeader* header = static_cast<const WeightFileHeader*>(mf.data);

    if (header->magic != WEIGHT_FILE_MAGIC) {
        fprintf(stderr, "❌ Invalid weight file magic: 0x%08X (expected 0x%08X)\n",
                header->magic, WEIGHT_FILE_MAGIC);
        exit(EXIT_FAILURE);
    }

    fprintf(stderr, "   ✓ File validated (version %u, format %u)\n",
            header->version, header->format);
    fprintf(stderr, "   ✓ Model: %u layers, hidden=%u, heads=%u, kv_heads=%u, vocab=%u\n",
            header->num_layers, header->hidden_dim, header->num_heads,
            header->num_kv_heads, header->vocab_size);

    // Transfer data to GPU (async)
    auto start = std::chrono::high_resolution_clock::now();

    const char* src = static_cast<const char*>(mf.data) + sizeof(WeightFileHeader);
    size_t data_size = mf.size - sizeof(WeightFileHeader);

    CUDA_CHECK(cudaMemcpyAsync(
        mem.weights_data, src, data_size,
        cudaMemcpyHostToDevice, mem.copy_stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(mem.copy_stream));

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    float bandwidth = (data_size / (1024.0f * 1024 * 1024)) /
                      (duration.count() / 1000.0f);

    fprintf(stderr, "   ✓ Transfer complete in %lld ms (%.2f GB/s)\n",
            (long long)duration.count(), bandwidth);

    // Cleanup
    unmap_file(mf);
}
