---
description: How to convert HuggingFace model weights to raw binary NVFP4/FP8 format
---

# Weight Preparation Workflow

## Prerequisites

- Python 3.10+ with conda/venv
- PyTorch 2.3+
- transformer-engine Python package
- safetensors package
- A HuggingFace model (e.g., `meta-llama/Llama-3.1-7B-Instruct`)

## Steps

1. Create and activate the weight-prep conda environment:
```powershell
conda create -n cuda-weight-prep python=3.11 -y
conda activate cuda-weight-prep
```

2. Install Python dependencies:
```powershell
pip install torch transformer-engine safetensors numpy tqdm
```

3. Download model weights from HuggingFace:
```powershell
huggingface-cli download meta-llama/Llama-3.1-7B-Instruct --local-dir ./models/llama-3.1-7b
```

4. Run the quantization script for your target GPU:

### For Blackwell GPUs (NVFP4):
```powershell
python scripts/prepare_weights.py --model ./models/llama-3.1-7b --output ./nvfp4_weights/llama-3.1-7b --format nvfp4
```

### For Ada GPUs (FP8):
```powershell
python scripts/prepare_weights.py --model ./models/llama-3.1-7b --output ./fp8_weights/llama-3.1-7b --format fp8
```

### For Ada GPUs (FP16 — no quantization):
```powershell
python scripts/prepare_weights.py --model ./models/llama-3.1-7b --output ./fp16_weights/llama-3.1-7b --format fp16
```

5. Validate the converted weights:
```powershell
python scripts/validate_weights.py --weights ./nvfp4_weights/llama-3.1-7b/weights.bin --config ./nvfp4_weights/llama-3.1-7b/model_config.h
```

## Expected Output Files

```
nvfp4_weights/llama-3.1-7b/
├── weights.bin         # Raw binary weights (~3.5 GB for 7B model)
├── model_config.h      # Generated C header with offsets & architecture params
└── manifest.json       # Metadata (original model, quantization params, checksums)
```

## Notes

- NVFP4 requires Blackwell (sm_120+) at runtime; the quantization step runs on any GPU
- FP8 works on Ada (sm_89) and Blackwell
- FP16 is the universal fallback (largest memory footprint)
- Weight files use the custom `.bin` format with magic `0x4E564650` ("NVFP")
