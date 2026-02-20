# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scatter/gather functions for NPU feature layouts.

All functions operate on flat numpy arrays (FP16 for scatter, FP16/FP32 for
gather).  Callers obtain the array from either a DMA ``Buffer`` (executor)
or a ``_BufferView`` / ``np.frombuffer`` (compiled model).

Two implementations are provided:
- NEON fast path: C extension with ARM SIMD (7-9x faster for FP16)
- Numpy fast path: reshape + transpose (for INT8/INT32 and conv2d residual)
"""

import numpy as np

from .npu_transpose import (
    gather_spatial_neon, scatter_spatial_neon, gather_conv_output_neon,
    scatter_feature_neon)


# ---------------------------------------------------------------------------
# Generic scatter/gather (numpy, any C2 / dtype)
# ---------------------------------------------------------------------------

def scatter_feature(buf_np, src, M, K, K_al, Mp, C2):
    """Scatter [M, K] into tiled [K_al/C2, Mp, C2] layout (any dtype/C2).

    Used for INT8 inputs (C2=16) and other non-FP16 scatter cases.
    For FP16, prefer scatter_feature_neon which is 7-9x faster.
    """
    buf_np[:] = 0
    padded = np.zeros((Mp, K_al), dtype=src.dtype)
    padded[:M, :K] = src.reshape(M, K)
    G = K_al // C2
    tiled = padded.reshape(Mp, G, C2).transpose(1, 0, 2)
    buf_np[:tiled.size] = np.ascontiguousarray(tiled).ravel()


def gather_feature(src, M, N, N_al, Mp, C2):
    """Gather tiled [N_al/C2, Mp, C2] → [M, N] (any dtype/C2).

    Used for INT32 outputs (C2=4) and other non-FP16 gather cases.
    For FP16, prefer gather_conv_output_neon which is 7-9x faster.
    """
    G = N_al // C2
    tiled = src[:G * Mp * C2].reshape(G, Mp, C2)
    linear = np.ascontiguousarray(tiled.transpose(1, 0, 2)).reshape(Mp, N_al)
    return linear[:M, :N].copy()


# ---------------------------------------------------------------------------
# Scatter helpers (CPU → NPU layout)
# ---------------------------------------------------------------------------

def scatter_conv2d_feature(buf_np, data_fp16, C, H, W, C_al):
    """Scatter [H, W, C] FP16 data into NPU spatial [C_al/8, S, 8] layout.

    Each 8-channel surface holds S = pad_m(H*W) positions, matching the
    layout conv outputs are written in (see AbstractConv2DTask).
    """
    from ..backend.alignment import pad_m
    G = C_al // 8
    result = scatter_spatial_neon(data_fp16.reshape(H, W, C), C, H, W, G)
    S = pad_m(H * W)
    if S != H * W:
        padded = np.zeros((G, S, 8), dtype=np.float16)
        padded[:, :H * W, :] = result.reshape(G, H * W, 8)
        result = padded.ravel()
    np.copyto(buf_np[:result.size], result)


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
    G = C_al // 8
    result = scatter_feature_neon(data_fp16, H, C, G, Mp)
    np.copyto(buf_np[:result.size], result)


# ---------------------------------------------------------------------------
# Gather helpers (NPU layout → CPU)
# ---------------------------------------------------------------------------

def gather_conv2d_output(npu_data, N, H_out, W_out, N_al, M_pad):
    """Gather NPU feature layout [N_al/8, M_pad, 1, 8] into [H_out, W_out, N] FP16."""
    M = H_out * W_out
    G = N_al // 8
    flat = gather_conv_output_neon(npu_data, G, M, N, M_pad)
    return flat.reshape(H_out, W_out, N)


def gather_pool_output(npu_data, C, H_out, W_out, C_al):
    """Gather NPU spatial [C_al/8, H_out, W_out, 8] layout into [H_out, W_out, C] FP16."""
    G = C_al // 8
    full = gather_spatial_neon(npu_data, G, H_out, W_out)
    return full[:, :, :C].copy() if C < C_al else full


def gather_elementwise(npu_data, H, C, C_al, Mp):
    """Gather NPU matmul-style [C_al/8, Mp, 1, 8] layout into [H, C] float32."""
    G = C_al // 8
    flat = gather_conv_output_neon(npu_data, G, H, C, Mp)
    return flat.astype(np.float32)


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
