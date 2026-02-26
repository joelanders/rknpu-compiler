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
_s8p = ctypes.POINTER(ctypes.c_int8)
_s32p = ctypes.POINTER(ctypes.c_int32)

_lib.npu_gather_spatial.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_gather_spatial.restype = None

_lib.npu_scatter_spatial.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_scatter_spatial.restype = None

_lib.npu_scatter_feature.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_scatter_feature.restype = None

_lib.npu_gather_conv_output.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_gather_conv_output.restype = None

_lib.npu_scatter_feature_int8.argtypes = [_s8p, _s8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_scatter_feature_int8.restype = None

_lib.npu_gather_feature_int32.argtypes = [_s32p, _s32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_gather_feature_int32.restype = None

_lib.npu_pack_weights_fp16.argtypes = [_u16p, _u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.npu_pack_weights_fp16.restype = None

_i64p = ctypes.POINTER(ctypes.c_int64)

_lib.npu_sdpa_pack_k_all.argtypes = [
    _u16p, _u16p, _i64p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_int, ctypes.c_int]
_lib.npu_sdpa_pack_k_all.restype = None

_lib.npu_sdpa_pack_v_all.argtypes = [
    _u16p, _u16p, _i64p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int]
_lib.npu_sdpa_pack_v_all.restype = None

_lib.npu_sdpa_slice_q_all.argtypes = [
    _u16p, _u16p, _i64p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int]
_lib.npu_sdpa_slice_q_all.restype = None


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


def _as_s8p(arr):
    return arr.ctypes.data_as(_s8p)


def _as_s32p(arr):
    return arr.ctypes.data_as(_s32p)


def scatter_feature_int8_neon(data_int8, M, K, G, Mp):
    """[M, K] int8 → [G, Mp, 16] int8 flat."""
    src = np.ascontiguousarray(data_int8.ravel())
    dst = np.empty(G * Mp * 16, dtype=np.int8)
    _lib.npu_scatter_feature_int8(_as_s8p(src), _as_s8p(dst), M, K, G, Mp)
    return dst


def gather_feature_int32_neon(npu_data, G, M, N, Mp):
    """[G, Mp, 4] int32 → [M, N] int32."""
    src = np.ascontiguousarray(npu_data[:G * Mp * 4])
    dst = np.empty(M * N, dtype=np.int32)
    N_al = G * 4
    _lib.npu_gather_feature_int32(_as_s32p(src), _as_s32p(dst), M, N, N_al, Mp)
    return dst.reshape(M, N)


def pack_weights_fp16_neon(src_fp16, K, N, K_al, N_al):
    """[K, N] fp16 → tiled [N_al/16, K_al/32, 16, 32] fp16 flat."""
    src = np.ascontiguousarray(src_fp16.ravel().view(np.uint16))
    dst = np.empty(K_al * N_al, dtype=np.uint16)
    _lib.npu_pack_weights_fp16(_as_u16p(src), _as_u16p(dst), K, N, K_al, N_al)
    return dst.view(np.float16)


def _as_i64p(arr):
    return arr.ctypes.data_as(_i64p)


def sdpa_pack_k_all_neon(src_fp16, dst_mmap, dst_byte_offsets,
                          S_k, D, kv_num_heads, scale, K_al, N_al):
    """Fused SDPA K packing: [S_k, kv_H*D] → all groups tiled directly in mmap."""
    src = np.ascontiguousarray(src_fp16.ravel().view(np.uint16))
    dst_base = np.frombuffer(dst_mmap, dtype=np.uint16)
    offsets = np.ascontiguousarray(np.array(dst_byte_offsets, dtype=np.int64))
    _lib.npu_sdpa_pack_k_all(
        _as_u16p(src), _as_u16p(dst_base), _as_i64p(offsets),
        S_k, D, kv_num_heads, scale, K_al, N_al)


def sdpa_pack_v_all_neon(src_fp16, dst_mmap, dst_byte_offsets,
                          S_k, D, kv_num_heads, K_al, N_al):
    """Fused SDPA V packing: [S_k, kv_H*D] → all groups tiled directly in mmap."""
    src = np.ascontiguousarray(src_fp16.ravel().view(np.uint16))
    dst_base = np.frombuffer(dst_mmap, dtype=np.uint16)
    offsets = np.ascontiguousarray(np.array(dst_byte_offsets, dtype=np.int64))
    _lib.npu_sdpa_pack_v_all(
        _as_u16p(src), _as_u16p(dst_base), _as_i64p(offsets),
        S_k, D, kv_num_heads, K_al, N_al)


def sdpa_slice_q_all_neon(src_fp16, dst_mmap, dst_byte_offsets,
                           S, D, num_heads, kv_num_heads, rep, G, Mp):
    """Fused SDPA Q slice+scatter: [S, H*D] → all groups as features in mmap."""
    src = np.ascontiguousarray(src_fp16.ravel().view(np.uint16))
    dst_base = np.frombuffer(dst_mmap, dtype=np.uint16)
    offsets = np.ascontiguousarray(np.array(dst_byte_offsets, dtype=np.int64))
    _lib.npu_sdpa_slice_q_all(
        _as_u16p(src), _as_u16p(dst_base), _as_i64p(offsets),
        S, D, num_heads, kv_num_heads, rep, G, Mp)
