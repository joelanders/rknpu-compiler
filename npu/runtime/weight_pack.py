# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared weight packing for NPU conv2d and matmul.

All packing functions write into a *buf* object that supports
``buf.as_np(dtype, count=...)`` — either a DMA ``Buffer`` (executor) or
a ``_BufferView`` (compiled model).

Weight tiling layouts (per reverse-engineered NPU register specs):
  FP16:  16 kernels × 32 channels per tile (1024 bytes)
  INT8:  32 kernels × 32 channels per tile (1024 bytes)
"""

import numpy as np

from ..backend.alignment import align_up

# NEON-accelerated weight packing (preferred) with pure-numpy fallback
try:
    from .npu_transpose import pack_weights_fp16_neon as _pack_neon
    _HAS_NEON_PACK = True
except (ImportError, OSError):
    _HAS_NEON_PACK = False


# ---------------------------------------------------------------------------
# Weight index / tiling — local reimplementations
# ---------------------------------------------------------------------------

def pack_weights_fp16(buf, src_fp16, K, N):
    """Pack FP16 matmul weights [K, N] into NPU tiled layout.

    Tile: 16 kernels × 32 channels.  K aligned to 32, N aligned to 16.
    Layout: [N_al/16, K_al/32, 16, 32] in row-major order.
    """
    K_al = align_up(K, 32)
    N_al = align_up(N, 16)
    dst = buf.as_np(np.float16, count=K_al * N_al)

    if _HAS_NEON_PACK:
        result = _pack_neon(src_fp16, K, N, K_al, N_al)
        np.copyto(dst[:result.size], result)
    else:
        dst[:] = 0
        padded = np.zeros((K_al, N_al), dtype=np.float16)
        padded[:K, :N] = src_fp16.reshape(K, N)
        # [K_al/32, 32, N_al/16, 16] → transpose(2,0,3,1) → [N_al/16, K_al/32, 16, 32]
        tiled = padded.reshape(K_al // 32, 32, N_al // 16, 16).transpose(2, 0, 3, 1)
        dst[:tiled.size] = tiled.ravel()


def pack_weights_int8(buf, src_int8, K, N):
    """Pack INT8 matmul weights [K, N] into NPU tiled layout.

    Tile: 32 kernels × 32 channels.  K aligned to 64, N aligned to 32.
    Layout: [N_al/32, K_al/32, 32, 32] in row-major order.
    """
    K_al = align_up(K, 64)
    N_al = align_up(N, 32)
    dst = buf.as_np(np.int8, count=K_al * N_al)
    dst[:] = 0

    padded = np.zeros((K_al, N_al), dtype=np.int8)
    padded[:K, :N] = src_int8.reshape(K, N)
    # [K_al/32, 32, N_al/32, 32] → transpose(2,0,3,1) → [N_al/32, K_al/32, 32, 32]
    tiled = padded.reshape(K_al // 32, 32, N_al // 32, 32).transpose(2, 0, 3, 1)
    dst[:tiled.size] = tiled.ravel()


def pack_conv2d_weights_mode6_fp16(buf, src_fp16, C_in, kH, kW, N):
    """Pack FP16 conv2d weights [N, C_in, kH, kW] into mode 6 layout.

    Mode 6 layout: [kpos, N_al, C_al8] where kpos = kh * kW + kw.
    C_in aligned to 8, N aligned to 16.
    """
    C_al = align_up(C_in, 8)
    N_al = align_up(N, 16)
    total = kH * kW * N_al * C_al

    dst = buf.as_np(np.float16, count=total)
    dst[:] = 0

    src = np.asarray(src_fp16, dtype=np.float16).reshape(N, C_in, kH, kW)
    # src[n, c, kh, kw] → transpose to [kH*kW, N, C_in] → pad → flatten
    src_transposed = src.reshape(N, C_in, kH * kW).transpose(2, 0, 1)
    padded = np.zeros((kH * kW, N_al, C_al), dtype=np.float16)
    padded[:, :N, :C_in] = src_transposed
    dst[:total] = padded.ravel()


# ---------------------------------------------------------------------------
# High-level packing API
# ---------------------------------------------------------------------------

def pack_conv2d_weights(buf, wdata_fp16: np.ndarray, meta: tuple) -> str:
    """Pack conv2d weight tensor into *buf* using the correct layout.

    Parameters
    ----------
    buf : buffer-like
        Target buffer (has ``.as_np()``).
    wdata_fp16 : ndarray
        Weight data in float16.
    meta : tuple
        ``(C, kH, kW, N, mode, is_depthwise, conv_mode)``

    Returns
    -------
    str
        Short description of what was packed (for trace logging).
    """
    C_in, kH, kW, N_conv = meta[0], meta[1], meta[2], meta[3]
    mode = meta[4] if len(meta) > 4 else 6
    is_dw = meta[5] if len(meta) > 5 else False
    conv_mode = meta[6] if len(meta) > 6 else 0

    if mode == 0 and conv_mode == 3:
        return _pack_mode3_weights(buf, wdata_fp16, C_in, N_conv)
    elif mode == 0:
        if is_dw:
            return _pack_dw_weights(buf, wdata_fp16, C_in, kH, kW)
        else:
            return _pack_mode0_weights(buf, wdata_fp16, C_in, kH, kW, N_conv)
    else:
        pack_conv2d_weights_mode6_fp16(buf, wdata_fp16, C_in, kH, kW, N_conv)
        return f"conv2d mode6 C={C_in} k={kH}x{kW} N={N_conv}"


def pack_matmul_weights(buf, wdata_fp16: np.ndarray, K: int, N: int) -> str:
    """Pack matmul weight tensor [K, N] into *buf*.

    Returns
    -------
    str
        Short description of what was packed.
    """
    pack_weights_fp16(buf, wdata_fp16, K, N)
    return f"weights {K}x{N} FP16"


def pack_matmul_weights_int8(buf, wdata_int8: np.ndarray, K: int, N: int) -> str:
    """Pack INT8 matmul weight tensor [K, N] into *buf*.

    Returns
    -------
    str
        Short description of what was packed.
    """
    pack_weights_int8(buf, wdata_int8, K, N)
    return f"weights {K}x{N} INT8"


def pack_weight(buf, wdata: np.ndarray, name: str,
                conv2d_weight_meta: dict,
                conv2d_bias_meta: dict | None = None,
                shape: tuple | None = None,
                precision: str = "float16") -> str | None:
    """Dispatch weight packing based on metadata.

    Tries conv2d weight → conv2d bias → matmul (2D shape) in order.

    Returns
    -------
    str or None
        Description of what was packed, or None if *name* did not match
        any known weight type.
    """
    if name in conv2d_weight_meta:
        wdata_fp16 = wdata.astype(np.float16)
        return pack_conv2d_weights(buf, wdata_fp16, conv2d_weight_meta[name])
    if conv2d_bias_meta and name in conv2d_bias_meta:
        N_conv, N_al = conv2d_bias_meta[name]
        return pack_bias(buf, wdata, N_conv, N_al)
    if shape is not None and len(shape) == 2:
        K, N = shape
        if precision == "int8":
            wdata_int8 = wdata.astype(np.int8)
            return pack_matmul_weights_int8(buf, wdata_int8, K, N)
        else:
            wdata_fp16 = wdata.astype(np.float16)
            return pack_matmul_weights(buf, wdata_fp16, K, N)
    return None


def pack_bias(buf, wdata: np.ndarray, N: int, N_al: int) -> str:
    """Pack per-channel bias tensor into *buf* as FP32 zero-padded to N_aligned.

    Returns
    -------
    str
        Short description of what was packed.
    """
    bias_fp32 = np.zeros(N_al, dtype=np.float32)
    bias_fp32[:N] = wdata.flatten()[:N].astype(np.float32)
    buf_np = buf.as_np(dtype=np.float32, count=N_al)
    buf_np[:N_al] = bias_fp32
    return f"bias N={N} N_al={N_al} FP32"


# ---------------------------------------------------------------------------
# Per-layout helpers
# ---------------------------------------------------------------------------

def mode0_weight_channels(C_in):
    """Channels per kernel tap in the mode-0 weight layout (C_wt).

    Must agree with the CNA descriptor: weight_bytes_per_kernel is
    C_wt * kH * kW * 2.
    """
    return align_up(C_in, 8) if 0 < (C_in % 32) <= 8 else align_up(C_in, 16)


def _pack_mode0_weights(buf, wdata_fp16, C_in, kH, kW, N_conv):
    """Mode 0 (direct conv) weight layout.

    Kernels are stored in groups of 16, the last group at its real size
    (N % 16).  Within a group the channels of every tap are split into
    32-wide blocks, the last block at its real width (C_wt % 32), and the
    blocks are ordered channel-block-major:

        for each group of up to 16 kernels:
          for each 32-channel block cb:
            for each tap (kh, kw):
              kernels-in-group x width(cb) values

    For a 1x1 kernel with C a multiple of 32 this is the matmul layout
    ([N/16, K/32, 16, 32]).  Verified on hardware for C = 3..96 with 1x1,
    3x3 and 5x5 kernels.
    """
    C_wt = mode0_weight_channels(C_in)
    taps = kH * kW
    # [N, taps, C_wt], zero-padded in C
    w = np.zeros((N_conv, taps, C_wt), dtype=np.float16)
    w[:, :, :C_in] = wdata_fp16.reshape(N_conv, C_in, taps).transpose(0, 2, 1)
    parts = []
    for n0 in range(0, N_conv, 16):
        grp = w[n0:n0 + 16]                        # last group may be short
        for c0 in range(0, C_wt, 32):
            parts.append(grp[:, :, c0:c0 + 32].transpose(1, 0, 2).ravel())
    flat = np.concatenate(parts)
    dst = buf.as_np(np.float16, count=flat.size)
    dst[:] = flat
    return f"conv2d mode0 C_wt={C_wt} k={kH}x{kW} N={N_conv}"


def _pack_dw_weights(buf, wdata_fp16, C_in, kH, kW):
    """Depthwise conv_mode=3: group-of-32 position-major flat layout.

    Weight is a flat FP16 buffer (weight_kernels=1, no NK tiling).
    Layout: hw[g*G*kH*kW + pos*G + c_local] = kernel[g*G+c_local, pos]

    C_in is padded up to the next multiple of 32 because DW mode 3
    requires 32-aligned channel groups in the CNA.
    """
    G = 32
    C_al32 = align_up(C_in, G)
    K_eff_dw = C_al32 * kH * kW
    K_eff_al = align_up(K_eff_dw, 32)
    flat = np.zeros(K_eff_al, dtype=np.float16)
    n_groups = (C_in + G - 1) // G
    for g in range(n_groups):
        for pos in range(kH * kW):
            kh_i = pos // kW
            kw_i = pos % kW
            for c_local in range(G):
                c = g * G + c_local
                flat_idx = g * G * kH * kW + pos * G + c_local
                if c < C_in and flat_idx < K_eff_al:
                    flat[flat_idx] = wdata_fp16[c, 0, kh_i, kw_i]
    buf_np = buf.as_np(dtype=np.float16, count=K_eff_al)
    buf_np[:K_eff_al] = flat
    return f"DW mode3 C={C_in} k={kH}x{kW} K_eff={K_eff_dw}"


def _pack_mode3_weights(buf, wdata_fp16, C_in, N_conv):
    """Mode 3 (CHANNEL_EXT): virtual 3x3 center-tap packing.

    Each output channel n has a 3x3 virtual kernel of C FP16 values.
    Only the center tap (position [1][1]) has actual weight data;
    the other 8 positions are zero-padded.
    Layout: N consecutive blocks of [9 x C] FP16 values.
    """
    total_elems = N_conv * C_in * 9
    buf_np = buf.as_np(dtype=np.float16, count=total_elems)
    buf_np[:] = 0
    center_pos = 4  # Position [1][1] in row-major 3x3 = index 4
    for n in range(N_conv):
        base = n * C_in * 9
        for c in range(C_in):
            buf_np[base + center_pos * C_in + c] = wdata_fp16[n, c, 0, 0]
    return f"conv2d mode3 C={C_in} N={N_conv} virtual 3x3"
