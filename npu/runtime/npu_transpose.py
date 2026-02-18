# SPDX-License-Identifier: GPL-3.0-or-later
"""Ctypes wrappers for NEON-accelerated NPU transpose operations."""

import ctypes
import os
import numpy as np

def _build_shared_lib(src, so, flags):
    """Compile src into so with gcc if so is missing or older than src."""
    if os.path.exists(so) and os.path.getmtime(so) >= os.path.getmtime(src):
        return
    import subprocess
    subprocess.check_call(['gcc', *flags, '-shared', '-fPIC', '-o', so, src])


_so_path = os.path.join(os.path.dirname(__file__), 'libnpu_transpose.so')
_build_shared_lib(os.path.join(os.path.dirname(__file__), 'npu_transpose.c'),
                  _so_path, ['-O2', '-march=armv8-a+fp16'])
_lib = ctypes.CDLL(_so_path)

_u16p = ctypes.POINTER(ctypes.c_uint16)

_lib.npu_gather_spatial.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_gather_spatial.restype = None

_lib.npu_scatter_spatial.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_scatter_spatial.restype = None

_lib.npu_scatter_feature.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_scatter_feature.restype = None

_lib.npu_gather_conv_output.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_gather_conv_output.restype = None


def _as_u16p(arr):
    return arr.ctypes.data_as(_u16p)


def gather_spatial_neon(npu_data, G, H, W):
    """[G, H, W, 8] fp16 → [H, W, G*8] fp16."""
    src = np.ascontiguousarray(npu_data[:G * H * W * 8].view(np.uint16))
    dst = np.empty(H * W * G * 8, dtype=np.uint16)
    _lib.npu_gather_spatial(_as_u16p(src), _as_u16p(dst), G, H, W)
    return dst.view(np.float16).reshape(H, W, G * 8)


def scatter_feature_neon(data_fp16, M, K, G, Mp):
    """[M, K] fp16 → [G, Mp, 8] fp16 flat."""
    src = np.ascontiguousarray(data_fp16.ravel().view(np.uint16))
    dst = np.empty(G * Mp * 8, dtype=np.uint16)
    _lib.npu_scatter_feature(_as_u16p(src), _as_u16p(dst), M, K, G, Mp)
    return dst.view(np.float16)


def scatter_spatial_neon(data_fp16, C, H, W, G):
    """[H, W, C] fp16 → [G, H, W, 8] fp16 flat."""
    src = np.ascontiguousarray(data_fp16.ravel().view(np.uint16))
    dst = np.empty(G * H * W * 8, dtype=np.uint16)
    _lib.npu_scatter_spatial(_as_u16p(src), _as_u16p(dst), C, H, W, G)
    return dst.view(np.float16)


def gather_conv_output_neon(npu_data, G, M, N, M_pad):
    """[G, M_pad, 8] fp16 → [M, N] fp16."""
    src = np.ascontiguousarray(npu_data[:G * M_pad * 8].view(np.uint16))
    dst = np.empty(M * N, dtype=np.uint16)
    _lib.npu_gather_conv_output(_as_u16p(src), _as_u16p(dst), G, M, N, M_pad)
    return dst.view(np.float16).reshape(M, N)
