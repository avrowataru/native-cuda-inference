---
description: How to run the test suite for kernel correctness and integration tests
---

# Testing Workflow

## Prerequisites

- Built debug binary (`cmake -DCMAKE_BUILD_TYPE=Debug`)
- Python 3.10+ with PyTorch (for reference outputs)
- CUDA compute-sanitizer

## Steps

1. Build in debug mode with sanitizers:
```powershell
cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DENABLE_SANITIZERS=ON
cmake --build build-debug -j
```

2. Run kernel unit tests:
```powershell
./build-debug/test_kernels
```

3. Run memory sanitizer:
```powershell
compute-sanitizer --tool memcheck ./build-debug/test_kernels
```

4. Run race condition checker:
```powershell
compute-sanitizer --tool racecheck ./build-debug/test_kernels
```

5. Generate PyTorch reference outputs:
```powershell
python tests/generate_reference.py --model meta-llama/Llama-3.1-7B-Instruct --output tests/reference/
```

6. Run accuracy comparison:
```powershell
./build-debug/test_accuracy --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --reference tests/reference/
```

## Test Categories

| Category | Binary | What it tests |
|----------|--------|--------------|
| Kernel unit tests | `test_kernels` | Individual CUDA kernels vs CPU reference |
| Memory tests | `test_memory` | Arena allocator, weight loading, KV cache |
| Integration tests | `test_integration` | Full forward pass, end-to-end inference |
| Accuracy tests | `test_accuracy` | Output quality vs PyTorch reference |
