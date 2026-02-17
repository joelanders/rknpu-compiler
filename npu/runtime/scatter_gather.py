# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scatter/gather functions for NPU feature layouts.

All functions operate on flat numpy arrays (FP16 for scatter, FP16/FP32 for
gather).  Callers obtain the array from either a DMA ``Buffer`` (executor)
or a ``_BufferView`` / ``np.frombuffer`` (compiled model).

Two implementations are provided:
- Fast path: reshape + transpose (no fancy indexing, ~10x faster)
- Fallback: feature_index fancy indexing (for edge cases)
"""

import os
import numpy as np
import sys

sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
from rknpu.layout import feature_index

C2 = 8  # FP16 channel group size (used by all scatter/gather functions)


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


def scatter_elementwise(buf_np, data_fp16, H, C, H_al):
    """Scatter [H, C] FP16 data into NPU transposed [H_al/8, 1, C, 8] layout."""
    buf_np[:] = 0
    h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
    c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
    idx = feature_index(H_al, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
    buf_np[idx] = data_fp16.ravel()


# ---------------------------------------------------------------------------
# Gather helpers (NPU layout → CPU)
# ---------------------------------------------------------------------------

def gather_conv2d_output(npu_data, N, H_out, W_out, N_al, M_pad):
    """Gather NPU feature layout [N_al/8, M_pad, 1, 8] into [H_out, W_out, N] FP16.

    Returns float16 to avoid the expensive fp16→fp32 conversion (~70ms for
    large tensors on ARM).  Callers should convert to fp32 only when needed.
    """
    M = H_out * W_out
    # [N_al//8, M_pad, 8] → [M_pad, N_al//8, 8] → [M_pad, N_al]
    tiled = npu_data[:N_al // 8 * M_pad * 8].reshape(N_al // 8, M_pad, 8)
    linear = np.ascontiguousarray(tiled.transpose(1, 0, 2)).reshape(M_pad, N_al)
    return linear[:M, :N].reshape(H_out, W_out, N).copy()


def gather_pool_output(npu_data, C, H_out, W_out, C_al):
    """Gather NPU spatial [C_al/8, H_out, W_out, 8] layout into [H_out, W_out, C] FP16.

    Returns float16 for efficiency.
    """
    # [C_al//8, H_out, W_out, 8] → [H_out, W_out, C_al//8, 8] → [H_out, W_out, C_al]
    tiled = npu_data[:C_al // 8 * H_out * W_out * 8].reshape(
        C_al // 8, H_out, W_out, 8)
    linear = np.ascontiguousarray(tiled.transpose(1, 2, 0, 3)).reshape(H_out, W_out, C_al)
    return linear[:, :, :C].copy()


def gather_elementwise(npu_data, H, C, H_al):
    """Gather NPU transposed [H_al/8, 1, C, 8] layout into [H, C] float32."""
    h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
    c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
    idx = feature_index(H_al, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
    return npu_data[idx].reshape(H, C).astype(np.float32)
