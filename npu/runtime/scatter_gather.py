# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scatter/gather functions for NPU feature layouts.

All functions operate on flat numpy arrays (FP16 for scatter, FP16/FP32 for
gather).  Callers obtain the array from either a DMA ``Buffer`` (executor)
or a ``_BufferView`` / ``np.frombuffer`` (compiled model).

Three implementations are provided (fastest first):
- NEON fast path: C extension with ARM SIMD (7-9x faster than numpy)
- Numpy fast path: reshape + transpose (no fancy indexing)
- Fallback: feature_index fancy indexing (for edge cases)
"""

import os
import numpy as np
import sys

sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
from rknpu.layout import feature_index

C2 = 8  # FP16 channel group size (used by all scatter/gather functions)

# Try to load NEON C extension
try:
    from .npu_transpose import (
        gather_spatial_neon, scatter_spatial_neon, gather_conv_output_neon,
        scatter_feature_neon)
    _HAS_NEON = True
except (ImportError, OSError):
    _HAS_NEON = False


# ---------------------------------------------------------------------------
# Scatter helpers (CPU → NPU layout)
# ---------------------------------------------------------------------------

def scatter_conv2d_feature(buf_np, data_fp16, C, H, W, C_al):
    """Scatter [H, W, C] FP16 data into NPU spatial [C_al/8, S, 8] layout.

    Each 8-channel surface holds S = pad_m(H*W) positions, matching the
    layout conv outputs are written in (see AbstractConv2DTask).
    """
    M = H * W
    S = ((M + 3) // 4) * 4 if M > 1 else M
    G = C_al // 8
    full = np.zeros((M, C_al), dtype=np.float16)
    full[:, :C] = data_fp16.reshape(M, C)
    padded = np.zeros((G, S, 8), dtype=np.float16)
    padded[:, :M, :] = full.reshape(M, G, 8).transpose(1, 0, 2)
    np.copyto(buf_np[:padded.size], padded.ravel())


def scatter_conv2d_residual(buf_np, data_fp16, N, H_out, W_out, N_al, M_pad):
    """Scatter [H_out, W_out, N] FP16 residual into NPU feature layout.

    NPU layout: [N_al/8, M_pad, 1, 8] where M = H_out * W_out.
    """
    M = H_out * W_out
    data = data_fp16.reshape(H_out, W_out, N).reshape(M, N)
    # Pad N to N_al and M to M_pad
    padded = np.zeros((M_pad, N_al), dtype=np.float16)
    padded[:M, :N] = data
    # [M_pad, N_al] → [M_pad, N_al//8, 8] → [N_al//8, M_pad, 8]
    tiled = padded.reshape(M_pad, N_al // 8, 8).transpose(1, 0, 2)
    np.copyto(buf_np[:tiled.size], np.ascontiguousarray(tiled).ravel())


def scatter_elementwise(buf_np, data_fp16, H, C, C_al, Mp):
    """Scatter [H, C] FP16 data into NPU matmul-style [C_al/8, Mp, 1, 8] layout."""
    if _HAS_NEON:
        G = C_al // 8
        result = scatter_feature_neon(data_fp16, H, C, G, Mp)
        np.copyto(buf_np[:result.size], result)
        return

    padded = np.zeros((Mp, C_al), dtype=np.float16)
    padded[:H, :C] = data_fp16.reshape(H, C)
    tiled = padded.reshape(Mp, C_al // 8, 8).transpose(1, 0, 2)
    np.copyto(buf_np[:tiled.size], np.ascontiguousarray(tiled).ravel())


# ---------------------------------------------------------------------------
# Gather helpers (NPU layout → CPU)
# ---------------------------------------------------------------------------

def gather_conv2d_output(npu_data, N, H_out, W_out, N_al, M_pad):
    """Gather NPU feature layout [N_al/8, M_pad, 1, 8] into [H_out, W_out, N] FP16."""
    M = H_out * W_out
    G = N_al // 8
    if _HAS_NEON:
        flat = gather_conv_output_neon(npu_data, G, M, N, M_pad)
        return flat.reshape(H_out, W_out, N)

    tiled = npu_data[:G * M_pad * 8].reshape(G, M_pad, 8)
    linear = np.ascontiguousarray(tiled.transpose(1, 0, 2)).reshape(M_pad, N_al)
    return linear[:M, :N].reshape(H_out, W_out, N).copy()


def gather_pool_output(npu_data, C, H_out, W_out, C_al):
    """Gather NPU spatial [C_al/8, H_out, W_out, 8] layout into [H_out, W_out, C] FP16."""
    G = C_al // 8
    if _HAS_NEON:
        full = gather_spatial_neon(npu_data, G, H_out, W_out)
        return full[:, :, :C].copy() if C < C_al else full

    tiled = npu_data[:G * H_out * W_out * 8].reshape(G, H_out, W_out, 8)
    linear = np.ascontiguousarray(tiled.transpose(1, 2, 0, 3)).reshape(H_out, W_out, C_al)
    return linear[:, :, :C].copy()


def gather_elementwise(npu_data, H, C, C_al, Mp):
    """Gather NPU matmul-style [C_al/8, Mp, 1, 8] layout into [H, C] float32."""
    G = C_al // 8
    if _HAS_NEON:
        flat = gather_conv_output_neon(npu_data, G, H, C, Mp)
        return flat.astype(np.float32)

    tiled = npu_data[:G * Mp * 8].reshape(G, Mp, 8)
    linear = np.ascontiguousarray(tiled.transpose(1, 0, 2)).reshape(Mp, C_al)
    return linear[:H, :C].astype(np.float32)


# ---------------------------------------------------------------------------
# NPU-layout passthrough helpers (Phase 3)
# ---------------------------------------------------------------------------

def npu_layout_resize_2x(npu_data, C_al, H, W):
    """Nearest-neighbor 2x upscale directly on tiled data.

    [C_al/8, H, W, 8] → [C_al/8, 2H, 2W, 8] in tiled layout.
    """
    tiled = npu_data.reshape(C_al // 8, H, W, 8)
    return np.repeat(np.repeat(tiled, 2, axis=1), 2, axis=2)


def npu_layout_concat(parts):
    """Concat [C_i/8, H, W, 8] arrays along channel groups (axis 0).

    All parts must have the same H, W, and group size 8.
    """
    return np.concatenate(parts, axis=0)
