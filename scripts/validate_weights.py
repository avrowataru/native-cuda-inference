#!/usr/bin/env python3
"""
Weight file validation script.

Validates:
  - File header (magic, version)
  - File integrity (size matches header)
  - Basic sanity checks on dimensions
"""

import struct
import argparse
import json
from pathlib import Path

WEIGHT_MAGIC   = 0x4E564650
WEIGHT_VERSION = 2
HEADER_SIZE    = 96

FORMAT_NAMES = {1: 'NVFP4', 2: 'FP8', 3: 'FP16', 4: 'BF16'}


def validate_weights(weights_path: str, config_path: str = None):
    """Validate a binary weight file."""
    path = Path(weights_path)

    if not path.exists():
        print(f"❌ File not found: {path}")
        return False

    file_size = path.stat().st_size
    print(f"📂 Validating: {path}")
    print(f"   File size: {file_size / (1024**3):.3f} GB ({file_size:,} bytes)")

    with open(path, 'rb') as f:
        # Read header
        if file_size < HEADER_SIZE:
            print(f"❌ File too small (< {HEADER_SIZE} bytes)")
            return False

        magic, version = struct.unpack('<II', f.read(8))

        if magic != WEIGHT_MAGIC:
            print(f"❌ Invalid magic: 0x{magic:08X} (expected 0x{WEIGHT_MAGIC:08X})")
            return False
        print(f"   ✓ Magic: 0x{magic:08X}")

        if version != WEIGHT_VERSION:
            print(f"⚠️  Version mismatch: {version} (expected {WEIGHT_VERSION})")

        fmt = struct.unpack('<I', f.read(4))[0]
        print(f"   ✓ Format: {FORMAT_NAMES.get(fmt, 'Unknown')} ({fmt})")

        num_layers = struct.unpack('<I', f.read(4))[0]
        hidden_dim = struct.unpack('<I', f.read(4))[0]
        num_heads = struct.unpack('<I', f.read(4))[0]
        num_kv_heads = struct.unpack('<I', f.read(4))[0]
        head_dim = struct.unpack('<I', f.read(4))[0]
        intermediate_dim = struct.unpack('<I', f.read(4))[0]
        vocab_size = struct.unpack('<I', f.read(4))[0]
        max_seq_len = struct.unpack('<I', f.read(4))[0]
        block_size = struct.unpack('<I', f.read(4))[0]
        total_size = struct.unpack('<Q', f.read(8))[0]

        print(f"   ✓ Layers: {num_layers}")
        print(f"   ✓ Hidden dim: {hidden_dim}")
        print(f"   ✓ Heads: {num_heads} (KV: {num_kv_heads})")
        print(f"   ✓ Head dim: {head_dim}")
        print(f"   ✓ Intermediate: {intermediate_dim}")
        print(f"   ✓ Vocab: {vocab_size}")
        print(f"   ✓ Max seq: {max_seq_len}")
        print(f"   ✓ Block size: {block_size}")

        # Sanity checks
        checks_passed = True

        if hidden_dim % num_heads != 0:
            print(f"⚠️  hidden_dim ({hidden_dim}) not divisible by num_heads ({num_heads})")
            checks_passed = False

        if head_dim != hidden_dim // num_heads:
            print(f"⚠️  head_dim mismatch: {head_dim} != {hidden_dim // num_heads}")
            checks_passed = False

        if total_size > 0 and total_size != file_size:
            print(f"⚠️  Size mismatch: header says {total_size}, file is {file_size}")

        if num_layers < 1 or num_layers > 200:
            print(f"⚠️  Unusual layer count: {num_layers}")

        if checks_passed:
            print(f"\n✅ Validation passed!")
        else:
            print(f"\n⚠️  Validation passed with warnings")

    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate binary weight file')
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to weights.bin file')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to model_config.h (optional)')

    args = parser.parse_args()
    validate_weights(args.weights, args.config)
