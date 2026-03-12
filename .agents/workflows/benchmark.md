---
description: How to benchmark the inference engine across GPU architectures
---

# Benchmarking Workflow

## Prerequisites

- Built binary (`llm_nvfp4` or `llm_nvfp4.exe`)
- Prepared weight file(s)
- NVIDIA Nsight Compute (`ncu`) for kernel profiling
- NVIDIA Nsight Systems (`nsys`) for system profiling

## Steps

1. Run basic inference to verify correctness:
```powershell
./build/llm_nvfp4 --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --prompt "Hello, world" --max-tokens 50
```

2. Run throughput benchmark (batch=1):
```powershell
./build/llm_nvfp4 --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --prompt "The future of AI" --max-tokens 256 --benchmark --batch-size 1
```

3. Run throughput benchmark (batch=4):
```powershell
./build/llm_nvfp4 --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --prompt "The future of AI" --max-tokens 256 --benchmark --batch-size 4
```

4. Profile with Nsight Systems (full timeline):
```powershell
nsys profile --output profile_timeline ./build/llm_nvfp4 --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --prompt "Test" --max-tokens 10
```

5. Profile with Nsight Compute (kernel-level):
```powershell
ncu --set full --target-processes all --export profile_kernels ./build/llm_nvfp4 --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --prompt "Test" --max-tokens 10
```

6. Check VRAM usage:
```powershell
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv -l 1
```

## Performance Targets

| Metric | 7B Model | 13B Model | 70B Model |
|--------|----------|-----------|-----------|
| TTFT | <3ms | <5ms | <10ms |
| Throughput (batch=1) | 200+ tok/s | 150+ tok/s | 80+ tok/s |
| Throughput (batch=4) | 600+ tok/s | 400+ tok/s | 200+ tok/s |
| VRAM (Ada FP8) | ~7 GB | ~13 GB | ~70 GB |
| VRAM (Blackwell NVFP4) | ~3.5 GB | ~6.5 GB | ~35 GB |
