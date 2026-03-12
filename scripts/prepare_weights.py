#!/usr/bin/env python3
"""
NVFP4 / FP8 / FP16 Weight Quantization Pipeline

Converts HuggingFace LLM weights (.safetensors) to raw binary format
for zero-overhead GPU loading.

Usage:
    python prepare_weights.py --model <hf_model_dir> --output <output_dir> --format nvfp4|fp8|fp16

Output:
    <output_dir>/weights.bin       - Raw binary weights
    <output_dir>/model_config.h    - C header with offsets and architecture params
    <output_dir>/manifest.json     - Metadata and checksums
"""

import argparse
import json
import struct
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    import torch
    from safetensors.torch import load_file
    from tqdm import tqdm
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("⚠️  PyTorch/safetensors not installed. Install with:")
    print("   pip install torch safetensors tqdm")

# Weight file format constants
WEIGHT_MAGIC   = 0x4E564650   # "NVFP"
WEIGHT_VERSION = 2
BLOCK_SIZE     = 128


def quantize_to_fp8(tensor: 'torch.Tensor') -> np.ndarray:
    """Quantize FP32/FP16 tensor to FP8 E4M3 format (simulated as uint8)."""
    flat = tensor.flatten().float().numpy()
    # Clamp to FP8 E4M3 range: [-448, 448]
    clamped = np.clip(flat, -448.0, 448.0)
    # Scale to uint8 range (simplified — production would use proper E4M3 encoding)
    scale = np.max(np.abs(clamped)) if np.max(np.abs(clamped)) > 0 else 1.0
    quantized = np.round(clamped / scale * 127).astype(np.int8)
    return quantized.view(np.uint8), np.float32(scale)


def quantize_to_nvfp4(tensor: 'torch.Tensor') -> tuple:
    """
    Quantize tensor to NVFP4 format with block scaling.
    Returns packed uint8 array (2 values per byte) and FP8 scales.
    """
    flat = tensor.flatten().float().numpy()

    # Pad to multiple of block size
    pad_size = (BLOCK_SIZE - len(flat) % BLOCK_SIZE) % BLOCK_SIZE
    if pad_size > 0:
        flat = np.concatenate([flat, np.zeros(pad_size, dtype=np.float32)])

    num_blocks = len(flat) // BLOCK_SIZE
    blocks = flat.reshape(num_blocks, BLOCK_SIZE)

    # Compute per-block scales (max absolute value)
    scales = np.max(np.abs(blocks), axis=1)
    scales = np.maximum(scales, 1e-12)

    # Normalize blocks to [-1, 1]
    normalized = blocks / scales[:, np.newaxis]

    # Quantize to 4-bit (16 levels: -7 to +7, mapped from normalized range)
    quantized = np.round(normalized * 7).astype(np.int8)
    quantized = np.clip(quantized, -7, 7)

    # Pack two 4-bit values per byte
    even = (quantized[:, 0::2] + 8).astype(np.uint8)  # Shift to unsigned [1, 15]
    odd  = (quantized[:, 1::2] + 8).astype(np.uint8)
    packed = (even & 0x0F) | ((odd & 0x0F) << 4)

    # Scales as FP32 (would be FP8 E4M3 on hardware)
    return packed.flatten(), scales.astype(np.float32)


def write_header(f, model_info: dict, fmt: str):
    """Write binary file header."""
    format_map = {'nvfp4': 1, 'fp8': 2, 'fp16': 3, 'bf16': 4}

    header = struct.pack('<II',    WEIGHT_MAGIC, WEIGHT_VERSION)
    header += struct.pack('<I',    format_map.get(fmt, 3))
    header += struct.pack('<I',    model_info['num_layers'])
    header += struct.pack('<I',    model_info['hidden_dim'])
    header += struct.pack('<I',    model_info['num_heads'])
    header += struct.pack('<I',    model_info['num_kv_heads'])
    header += struct.pack('<I',    model_info['head_dim'])
    header += struct.pack('<I',    model_info['intermediate_dim'])
    header += struct.pack('<I',    model_info['vocab_size'])
    header += struct.pack('<I',    model_info['max_seq_len'])
    header += struct.pack('<I',    BLOCK_SIZE)
    header += struct.pack('<Q',    0)  # total_size (filled later)
    header += struct.pack('<QQQQ', 0, 0, 0, 0)  # reserved

    assert len(header) == 96, f"Header size mismatch: {len(header)} != 96"
    f.write(header)


def infer_architecture(weights: dict) -> dict:
    """Detect model architecture from weight tensor shapes."""
    keys = list(weights.keys())

    # Count layers
    layer_indices = [
        int(k.split('.')[2])
        for k in keys
        if 'layers.' in k and k.split('.')[2].isdigit()
    ]
    num_layers = max(layer_indices) + 1 if layer_indices else 0

    # Get dimensions
    hidden_dim = 4096  # default
    intermediate_dim = 11008
    vocab_size = 32000
    num_heads = 32
    num_kv_heads = 8

    for k, v in weights.items():
        if 'embed_tokens' in k:
            vocab_size = v.shape[0]
            hidden_dim = v.shape[1]
        elif 'gate_proj' in k or 'gate_up_proj' in k:
            intermediate_dim = v.shape[0]

    # Try to detect from config.json in model directory
    head_dim = hidden_dim // num_heads

    return {
        'num_layers': num_layers,
        'hidden_dim': hidden_dim,
        'intermediate_dim': intermediate_dim,
        'num_heads': num_heads,
        'num_kv_heads': num_kv_heads,
        'head_dim': head_dim,
        'vocab_size': vocab_size,
        'max_seq_len': 4096,
    }


def process_model(model_path: str, output_dir: str, fmt: str):
    """Main quantization pipeline."""
    if not HAS_TORCH:
        print("❌ PyTorch is required for weight preparation")
        return

    model_path = Path(model_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load weights
    weight_files = sorted(model_path.glob("*.safetensors"))
    if not weight_files:
        print(f"❌ No .safetensors files found in {model_path}")
        return

    print(f"📦 Loading {len(weight_files)} weight shard(s)...")
    weights = {}
    for shard in tqdm(weight_files, desc="Loading"):
        weights.update(load_file(str(shard)))

    # Detect architecture
    model_info = infer_architecture(weights)
    print(f"🏗️  Detected: {model_info['num_layers']} layers, "
          f"hidden={model_info['hidden_dim']}, vocab={model_info['vocab_size']}")

    # Write binary file
    bin_path = output_path / "weights.bin"
    print(f"💾 Writing {fmt.upper()} weights to {bin_path}...")

    offsets = {}
    with open(bin_path, 'wb') as f:
        write_header(f, model_info, fmt)
        header_size = f.tell()

        for name, tensor in tqdm(weights.items(), desc="Quantizing"):
            offset = f.tell()
            offsets[name] = offset

            # Embeddings and norms stay FP16
            if any(skip in name for skip in ['embed_tokens', 'norm', 'lm_head']):
                data = tensor.half().cpu().numpy().tobytes()
                f.write(data)
            elif fmt == 'nvfp4':
                packed, scales = quantize_to_nvfp4(tensor)
                f.write(packed.tobytes())
                offsets[name + '.scale'] = f.tell()
                f.write(scales.tobytes())
            elif fmt == 'fp8':
                quantized, scale = quantize_to_fp8(tensor)
                f.write(quantized.tobytes())
                offsets[name + '.scale'] = f.tell()
                f.write(struct.pack('<f', float(scale)))
            else:  # fp16
                data = tensor.half().cpu().numpy().tobytes()
                f.write(data)

        total_size = f.tell()

        # Patch total_size in header
        f.seek(header_size - 40)  # Position of total_size field
        f.write(struct.pack('<Q', total_size))

    # Generate model_config.h
    config_path = output_path / "model_config.h"
    generate_config_header(config_path, model_info, offsets)

    # Write manifest
    manifest = {
        'created': datetime.now().isoformat(),
        'source_model': str(model_path),
        'format': fmt,
        'architecture': model_info,
        'file_size_bytes': total_size,
        'file_size_gb': round(total_size / (1024**3), 3),
        'num_tensors': len(weights),
        'sha256': hashlib.sha256(open(bin_path, 'rb').read()).hexdigest(),
    }

    manifest_path = output_path / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    # Summary
    original_size = sum(t.numel() * 2 for t in weights.values())  # FP16 baseline
    compression = original_size / total_size if total_size > 0 else 1.0

    print(f"""
✅ Quantization complete!

📊 Statistics:
   Format:      {fmt.upper()}
   Total size:  {total_size / (1024**3):.3f} GB
   Compression: {compression:.2f}x vs FP16
   Tensors:     {len(weights)}

📁 Output:
   {bin_path}
   {config_path}
   {manifest_path}
""")


def generate_config_header(path: Path, model_info: dict, offsets: dict):
    """Generate C header with model configuration."""
    header = f"""// Auto-generated by prepare_weights.py — DO NOT EDIT
// Generated: {datetime.now().isoformat()}

#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#include <cstdint>

namespace ModelConfig {{

constexpr int NUM_LAYERS       = {model_info['num_layers']};
constexpr int HIDDEN_DIM       = {model_info['hidden_dim']};
constexpr int INTERMEDIATE_DIM = {model_info['intermediate_dim']};
constexpr int NUM_HEADS        = {model_info['num_heads']};
constexpr int NUM_KV_HEADS     = {model_info['num_kv_heads']};
constexpr int HEAD_DIM         = {model_info['head_dim']};
constexpr int VOCAB_SIZE       = {model_info['vocab_size']};
constexpr int MAX_SEQ_LEN      = {model_info['max_seq_len']};

constexpr int    NVFP4_BLOCK_SIZE = 128;
constexpr uint32_t WEIGHT_MAGIC   = 0x4E564650;
constexpr uint32_t WEIGHT_VERSION = 2;

constexpr float ROPE_THETA    = 10000.0f;
constexpr float RMS_NORM_EPS  = 1e-6f;

}} // namespace ModelConfig

#endif // MODEL_CONFIG_H
"""
    with open(path, 'w') as f:
        f.write(header)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert HuggingFace LLM weights to raw binary format')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to HuggingFace model directory')
    parser.add_argument('--output', type=str, default='./weights_out',
                        help='Output directory')
    parser.add_argument('--format', type=str, default='nvfp4',
                        choices=['nvfp4', 'fp8', 'fp16'],
                        help='Quantization format (default: nvfp4)')

    args = parser.parse_args()
    process_model(args.model, args.output, args.format)
