"""Safetensors loading utilities (no torch dependency)."""

import json
import os
import struct

import numpy as np


def load_safetensors_tensor(path, name):
    """Load a single tensor from a safetensors file."""
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
        data_offset = 8 + header_size
        info = header[name]
        dtype_str, shape = info['dtype'], info['shape']
        start, end = info['data_offsets']
        dtype_map = {'F16': np.float16, 'F32': np.float32, 'BF16': None}
        f.seek(data_offset + start)
        raw = f.read(end - start)
        if dtype_str == 'BF16':
            bf16 = np.frombuffer(raw, dtype=np.uint16)
            return (bf16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return np.frombuffer(raw, dtype=dtype_map[dtype_str]).reshape(shape)


def build_weight_index(model_dir):
    """Map tensor names to safetensors file paths."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    return {name: os.path.join(model_dir, fname)
            for name, fname in index['weight_map'].items()}
