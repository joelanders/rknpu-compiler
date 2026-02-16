# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scatter/gather functions for NPU feature layouts.

All functions operate on flat numpy arrays (FP16 for scatter, FP16/FP32 for
gather).  Callers obtain the array from either a DMA ``Buffer`` (executor)
or a ``_BufferView`` / ``np.frombuffer`` (compiled model).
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
    """Scatter [H_out, W_out, N] FP16 residual into NPU feature layout."""
    buf_np[:] = 0
    h_vals = np.arange(H_out, dtype=np.intp).reshape(H_out, 1, 1)
    w_vals = np.arange(W_out, dtype=np.intp).reshape(1, W_out, 1)
    m_vals = h_vals * W_out + w_vals  # [H_out, W_out, 1]
    n_vals = np.arange(N, dtype=np.intp).reshape(1, 1, N)
    idx = feature_index(N_al, M_pad, 1, C2, n_vals + 1, m_vals + 1, 1)
    buf_np[idx.ravel()] = data_fp16.ravel()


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
    """Gather NPU feature layout into [H_out, W_out, N] float32 array."""
    h_vals = np.arange(H_out, dtype=np.intp).reshape(H_out, 1, 1)
    w_vals = np.arange(W_out, dtype=np.intp).reshape(1, W_out, 1)
    m_vals = h_vals * W_out + w_vals  # [H_out, W_out, 1]
    n_vals = np.arange(N, dtype=np.intp).reshape(1, 1, N)
    idx = feature_index(N_al, M_pad, 1, C2, n_vals + 1, m_vals + 1, 1)
    return npu_data[idx.ravel()].reshape(H_out, W_out, N).astype(np.float32)


def gather_elementwise(npu_data, H, C, H_al):
    """Gather NPU transposed [H_al/8, 1, C, 8] layout into [H, C] float32."""
    h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
    c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
    idx = feature_index(H_al, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
    return npu_data[idx].reshape(H, C).astype(np.float32)
