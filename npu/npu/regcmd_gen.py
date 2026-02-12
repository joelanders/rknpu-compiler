# SPDX-License-Identifier: GPL-3.0-or-later
"""NPU register command generation, ported from rknpu-py.

This module contains the register generation logic for the Rockchip NPU.
Hardware register offsets and constants are imported from hardware.py;
this module defines the encoding functions and descriptor filling logic.

Ported from: ~/code/rknpu-py/rknpu/regcmd.py
"""

import os
from dataclasses import dataclass
import numpy as np
from typing import TYPE_CHECKING

from ..hardware import (
    # Task constants
    REGCMD_COUNT, REGCFG_AMOUNT,
    TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR,
    REGCMD_COUNT_EW, REGCFG_AMOUNT_EW,
    TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR,
    REGCMD_COUNT_MODE6, REGCFG_AMOUNT_MODE6,
    TASK_ENABLE_MASK_MODE6, TASK_INT_MASK_MODE6, TASK_INT_CLEAR_MODE6,
    # Hardware limits
    NPU_MAX_N_PER_SUBMIT, NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS,
    NPU_MAX_DPU_DIM, NPU_MAX_CNA_DIM,
    # PC registers
    PC_OPERATION_ENABLE, PC_BASE_ADDRESS, PC_REGISTER_AMOUNTS,
    # CNA registers
    CNA_CONV_CON1, CNA_CONV_CON2, CNA_CONV_CON3,
    CNA_DATA_SIZE0, CNA_DATA_SIZE1, CNA_DATA_SIZE2, CNA_DATA_SIZE3,
    CNA_WEIGHT_SIZE0, CNA_WEIGHT_SIZE1, CNA_WEIGHT_SIZE2,
    CNA_CBUF_CON0, CNA_CBUF_CON1,
    CNA_CVT_CON0, CNA_CVT_CON1, CNA_CVT_CON2, CNA_CVT_CON3, CNA_CVT_CON4, CNA_CVT_CON5,
    CNA_FC_CON0, CNA_FC_CON1, CNA_FC_CON2,
    CNA_PAD_CON0, CNA_PAD_CON1,
    CNA_FEATURE_DATA_ADDR,
    CNA_DMA_CON0, CNA_DMA_CON1, CNA_DMA_CON2,
    CNA_FC_DATA_SIZE0, CNA_FC_DATA_SIZE1,
    CNA_DCOMP_CTRL, CNA_DCOMP_REGNUM, CNA_DCOMP_ADDR0,
    CNA_DCOMP_AMOUNT, CNA_DCOMP_AMOUNT15,
    # CORE registers
    CORE_MISC_CFG, CORE_DATAOUT_SIZE_0, CORE_DATAOUT_SIZE_1,
    CORE_CLIP_TRUNCATE, CORE_3030,
    # DPU registers
    DPU_S_POINTER, DPU_FEATURE_MODE_CFG, DPU_DATA_FORMAT, DPU_OFFSET_PEND,
    DPU_DST_BASE_ADD, DPU_DST_SURF_STRIDE,
    DPU_DATA_CUBE_WIDTH, DPU_DATA_CUBE_HEIGHT, DPU_DATA_CUBE_NOTCH, DPU_DATA_CUBE_CHANNEL,
    DPU_BS_CFG, DPU_BS_ALU_CFG, DPU_BS_MUL_CFG, DPU_BS_RELUX_CMP,
    DPU_BS_OW_CFG, DPU_BS_OW_OP,
    DPU_WDMA_SIZE_0, DPU_WDMA_SIZE_1,
    DPU_BN_CFG, DPU_BN_ALU_CFG, DPU_BN_MUL_CFG, DPU_BN_RELUX_CMP,
    DPU_EW_CFG, DPU_EW_CVT_OFFSET, DPU_EW_CVT_SCALE, DPU_EW_RELUX_CMP,
    DPU_OUT_CVT_OFFSET, DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SHIFT,
    DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7,
    DPU_SURFACE_ADD, DPU_40C4,
    DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_DATA, DPU_LUT_CFG, DPU_LUT_INFO,
    DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
    DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
    DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
    # DPU_RDMA registers
    DPU_RDMA_S_POINTER, DPU_RDMA_500C, DPU_RDMA_5010, DPU_RDMA_5014,
    DPU_RDMA_SRC_A_ADDR, DPU_RDMA_501C, DPU_RDMA_5020,
    DPU_RDMA_5028, DPU_RDMA_502C, DPU_RDMA_5034,
    DPU_RDMA_EW_SRC_ADDR, DPU_RDMA_EW_SURF_STRIDE,
    DPU_RDMA_LINE_STRIDE, DPU_RDMA_SURF_STRIDE,
    DPU_RDMA_504C, DPU_RDMA_5064, DPU_RDMA_BURST_CFG, DPU_RDMA_506C,
    # Types
    BlockType, RegCmd, Task, pack_regcmds,
)

if TYPE_CHECKING:
    from .handles import TensorHandle


_TASK_MASKS = {
    'standard': (TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR),
    'mode6':    (TASK_ENABLE_MASK_MODE6, TASK_INT_MASK_MODE6, TASK_INT_CLEAR_MODE6),
    'ew':       (TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR),
}


def _make_task(regcmds, mode='standard'):
    en, im, ic = _TASK_MASKS[mode]
    return Task(regcmds=regcmds, enable_mask=en, int_mask=im, int_clear=ic)


def _emit_task(n_cmds: int, kind: str, fill_fn) -> Task:
    """Allocate ops array, call fill_fn(ops), convert to Task."""
    ops = np.zeros(n_cmds, dtype=np.uint64)
    fill_fn(ops)
    return _make_task(_numpy_to_regcmds(ops, n_cmds), kind)


# =============================================================================
# Block IDs and Op Codes
# =============================================================================

BLOCK_PC = 0x0100
BLOCK_CNA = 0x0200
BLOCK_CORE = 0x0800
BLOCK_DPU = 0x1000
BLOCK_DPU_RDMA = 0x2000
BLOCK_PPU = 0x4000
BLOCK_PPU_RDMA = 0x8000

OP_01 = 0x01
OP_40 = 0x41       # bit 6 + bit 0
OP_ENABLE = 0x81   # bit 7 + bit 0
OP_NONE = 0x0000

OP_REG_PC = BLOCK_PC | OP_01
OP_REG_CNA = BLOCK_CNA | OP_01
OP_REG_CORE = BLOCK_CORE | OP_01
OP_REG_DPU = BLOCK_DPU | OP_01
OP_REG_DPU_RDMA = BLOCK_DPU_RDMA | OP_01
OP_REG_PPU = BLOCK_PPU | OP_01
OP_REG_PPU_RDMA = BLOCK_PPU_RDMA | OP_01

# PC_OPERATION_ENABLE flags
PC_ENABLE = 0x01
PC_ENABLE_CNA = 0x04
PC_ENABLE_DPU = 0x08


# =============================================================================
# Precision Codes
# =============================================================================

PREC_INT8 = 0
PREC_INT16 = 1
PREC_FLOAT16 = 2
PREC_BFLOAT16 = 3
PREC_INT32 = 4
PREC_FLOAT32 = 5

DIRECT_CONV = 0


# =============================================================================
# Precision Configuration
# =============================================================================

@dataclass
class PrecisionConfig:
    cna_precision: int
    out_precision: int
    elem_size: int      # bytes per element (2 for FP16, 1 for INT8)
    k_align: int        # K alignment (32 for FP16, 64 for INT8)
    n_align: int        # N alignment (16 for FP16, 32 for INT8)
    c2_divisor: int     # for data_entries (32 for FP16, 64 for INT8)
    core_qd_en: int     # quantize-disable (1 for FP16, 0 for INT8)
    size_e: int         # output element code (3=FP32, 7=INT32, 1=FP16)
    surf_multiplier: int  # 4 for FP32 out, 2 for FP16, 8 for INT32


PREC_FP16_CFG = PrecisionConfig(
    cna_precision=PREC_FLOAT16, out_precision=PREC_FLOAT32,
    elem_size=2, k_align=32, n_align=16, c2_divisor=32,
    core_qd_en=1, size_e=3, surf_multiplier=4,
)

PREC_I8_CFG = PrecisionConfig(
    cna_precision=PREC_INT8, out_precision=PREC_INT32,
    elem_size=1, k_align=64, n_align=32, c2_divisor=64,
    core_qd_en=0, size_e=7, surf_multiplier=8,
)

PREC_BF16_CFG = PrecisionConfig(
    cna_precision=PREC_BFLOAT16, out_precision=PREC_FLOAT32,
    elem_size=2, k_align=32, n_align=16, c2_divisor=32,
    core_qd_en=1, size_e=3, surf_multiplier=4,
)

PREC_INT16_CFG = PrecisionConfig(
    cna_precision=PREC_INT16, out_precision=PREC_FLOAT32,
    elem_size=2, k_align=32, n_align=16, c2_divisor=32,
    core_qd_en=1, size_e=3, surf_multiplier=4,
)


# =============================================================================
# Internal Descriptors
# =============================================================================
#
# All fields are required (no defaults) so that forgetting a field raises
# TypeError at construction time.  Constant fields that were always the same
# across all call sites have been removed and hardcoded in the register encoder.

@dataclass
class CnaDesc:
    conv_mode: int
    in_precision: int
    proc_precision: int
    kernel_groups: int
    feature_grains: int
    conv_x_stride: int
    conv_y_stride: int
    datain_width: int
    datain_height: int
    datain_channel: int
    dataout_width: int
    dataout_height: int
    dataout_atomics: int
    weight_bytes: int
    weight_bytes_per_kernel: int
    weight_width: int
    weight_height: int
    weight_kernels: int
    weight_bank: int
    data_bank: int
    data_entries: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    feature_base_addr: int
    line_stride: int
    surf_stride: int
    dma_width: int
    dma_height: int
    dma_channel: int
    decompress_addr0: int
    datain_channel_upper: int | None = None  # Override upper bits of CNA_DATA_SIZE1 (mode 3)


@dataclass
class CoreDesc:
    proc_precision: int
    qd_en: int
    dw_flag: int  # bit 1 of CORE_MISC_CFG: set for conv_mode=3 DW
    dataout_height: int
    dataout_width: int
    dataout_channel: int


@dataclass
class DpuDesc:
    conv_mode: int
    out_precision: int
    in_precision: int
    proc_precision: int
    dst_base_addr: int
    dst_surf_stride: int
    width: int
    height: int
    channel: int
    bs_bypass: int
    bs_alu_bypass: int
    bs_mul_bypass: int
    bs_relu_bypass: int
    size_e_2: int
    size_e_1: int
    size_e_0: int
    channel_wdma: int
    height_wdma: int
    width_wdma: int
    bn_relu_bypass: int
    bn_relux_compare_en: int
    bn_mul_bypass: int
    bn_alu_bypass: int
    bn_bypass: int
    bn_relux_cmp: int
    fp32tofp16_en: int
    surf_add: int
    ew_cfg_override: int | None = None
    bn_dw_mode: bool = False  # DW Mode B: bit7 set, bit17 NOT set in BN_CFG


# =============================================================================
# Helper Functions
# =============================================================================

def npuop(op: int, value: int, reg: int) -> int:
    """Encode a 64-bit NPU register command.

    Format: [op:16][value:32][reg:16]
    """
    return (
        ((op & 0xFFFF) << 48)
        | ((value & 0xFFFFFFFF) << 16)
        | (reg & 0xFFFF)
    )


from .alignment import align_up, pad_m  # noqa: E402 — shared utilities


def _bs_stage_flags(*, has_bias: bool = False, relu_only: bool = False) -> dict:
    """Return BS stage field values."""
    if relu_only:
        return dict(bs_bypass=0, bs_alu_bypass=1, bs_mul_bypass=1, bs_relu_bypass=0)
    elif has_bias:
        return dict(bs_bypass=0, bs_alu_bypass=0, bs_mul_bypass=1, bs_relu_bypass=1)
    return dict(bs_bypass=1, bs_alu_bypass=1, bs_mul_bypass=1, bs_relu_bypass=1)


def _bn_stage_flags(*, relu: bool = False, clip_max: float = 0.0,
                    dw_mode: bool = False,
                    force_clip6: bool = False) -> dict:
    """Return BN stage field values."""
    bn_dw_mode = dw_mode
    if force_clip6:
        return dict(bn_bypass=0, bn_relu_bypass=0, bn_relux_compare_en=1,
                    bn_mul_bypass=1, bn_alu_bypass=1,
                    bn_relux_cmp=0x40c00000, bn_dw_mode=bn_dw_mode)  # float32(6.0)
    elif relu or clip_max > 0:
        bn_relux_compare_en = 1 if clip_max > 0 else 0
        bn_relux_cmp = (_struct.unpack('<I', _struct.pack('<f', clip_max))[0]
                        if clip_max > 0 else 0)
        return dict(bn_bypass=0, bn_relu_bypass=0, bn_mul_bypass=1,
                    bn_alu_bypass=1, bn_relux_compare_en=bn_relux_compare_en,
                    bn_relux_cmp=bn_relux_cmp, bn_dw_mode=bn_dw_mode)
    return dict(bn_bypass=1, bn_relu_bypass=1, bn_mul_bypass=1,
                bn_alu_bypass=1, bn_relux_compare_en=0,
                bn_relux_cmp=0, bn_dw_mode=bn_dw_mode)


def _ew_override(*, has_residual: bool = False) -> int | None:
    """Return ew_cfg_override value or None."""
    return 0x108202C0 if has_residual else None


def _write_pc_tail(ops: np.ndarray, idx: int, enable_mask: int) -> None:
    """Write the 4-command PC control tail starting at ops[idx].

    Every NPU task ends with this identical tail: a placeholder, PC amounts,
    an OP_40 marker, and the PC_OPERATION_ENABLE with the task's enable mask.
    """
    ops[idx]     = npuop(OP_NONE, 0, 0)
    ops[idx + 1] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS)
    ops[idx + 2] = npuop(OP_40, 0, 0)
    ops[idx + 3] = npuop(OP_ENABLE, enable_mask, PC_OPERATION_ENABLE)


# LUT register list shared between gen_cna_dpu_regcmds and gen_ew_op.
_LUT_REGS = [
    DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_DATA, DPU_LUT_CFG, DPU_LUT_INFO,
    DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
    DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
    DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
]


def _allocate_cbuf(fd_bytes: int, wbpk: int, N: int,
                   fixed_groups: int | None = None,
                   dbl_buf_K: int = 0) -> tuple[int, int, int]:
    """Allocate CBUF banks between feature data and weights.

    Feature-driven: compute data banks from *fd_bytes*, give the rest
    to weights, then determine how many kernel groups are needed.

    Parameters
    ----------
    fd_bytes : int
        Feature data bytes (determines data_banks).
    wbpk : int
        Weight bytes per kernel (weight_bytes_per_kernel).
    N : int
        Number of output kernels (for kernel group calculation).
    fixed_groups : int or None
        If not None, use this value for kernel_groups directly
        (skip kernel-group and double-buffering checks).
    dbl_buf_K : int
        K dimension (element count) for double-buffering check.
        ``32 * dbl_buf_K + BANK_SIZE/2`` must fit in weight banks.
        Only checked when *fixed_groups* is ``None``.

    Returns
    -------
    (data_banks, weight_banks, kernel_groups)

    Raises
    ------
    ValueError
        On CBUF overflow, zero kernels per group, or double-buffering
        constraint violations.
    """
    fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if fd_banks > NPU_CBUF_BANKS - 1:
        raise ValueError(
            f"Feature data needs {fd_banks} banks, max is {NPU_CBUF_BANKS - 1}"
        )

    weight_banks = NPU_CBUF_BANKS - fd_banks

    if fixed_groups is not None:
        return fd_banks, weight_banks, fixed_groups

    if wbpk > NPU_CBUF_BANK_SIZE:
        raise ValueError("Weight bytes per kernel exceeds one CBUF bank")

    weight_capacity = weight_banks * NPU_CBUF_BANK_SIZE
    kernels_per_group = weight_capacity // wbpk
    if kernels_per_group == 0:
        raise ValueError("Zero kernels per group — N too large for CBUF")
    num_groups = (N + kernels_per_group - 1) // kernels_per_group
    kernel_groups = num_groups - 1

    if num_groups > 1:
        if 32 * dbl_buf_K + NPU_CBUF_BANK_SIZE / 2 > weight_banks * NPU_CBUF_BANK_SIZE:
            raise ValueError("Multi-pass double-buffering constraint violated")

    return fd_banks, weight_banks, kernel_groups


# =============================================================================
# fill_matmul_descriptors
# =============================================================================

def fill_matmul_descriptors(M: int, K: int, N: int,
                            input_dma: int, weights_dma: int, output_dma: int,
                            relu: bool, pc: PrecisionConfig,
                            output_fp16: bool = False):
    """Compute CNA/CORE/DPU descriptors for a matmul task.

    Returns (cna, core, dpu) or raises ValueError on CBUF overflow.
    """
    Mp = pad_m(M)

    # feature_grains is encoded in 10 bits (& 0x3FF), max value 1023
    if Mp + 1 > 1023:
        raise ValueError(
            f"M_padded={Mp}: feature_grains={Mp+1} exceeds 10-bit register max "
            f"(1023)"
        )

    wbpk = K * pc.elem_size
    fd_bytes = Mp * K * pc.elem_size
    data_bank, weight_bank, kernel_groups = _allocate_cbuf(
        fd_bytes, wbpk, N, dbl_buf_K=K)

    surf = 1 * 4 * (Mp // 4 - 1)
    if surf < 0:
        surf += 1

    cna = CnaDesc(
        conv_mode=DIRECT_CONV,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        feature_grains=Mp + 1,
        conv_x_stride=1,
        conv_y_stride=1,
        datain_width=1,
        datain_height=Mp,
        datain_channel=K,
        dataout_width=1,
        dataout_height=Mp,
        dataout_atomics=1 * Mp,
        weight_width=1,
        weight_height=1,
        weight_kernels=N,
        weight_bytes_per_kernel=wbpk,
        weight_bytes=wbpk * N,
        data_bank=data_bank,
        weight_bank=weight_bank,
        kernel_groups=kernel_groups,
        data_entries=(K + pc.c2_divisor - 1) // pc.c2_divisor,
        pad_left=0, pad_top=0, pad_right=0, pad_bottom=0,
        feature_base_addr=input_dma,
        line_stride=1 * 4,
        surf_stride=surf,
        dma_width=1,
        dma_height=Mp,
        dma_channel=K,
        decompress_addr0=weights_dma,
    )

    core = CoreDesc(
        proc_precision=pc.cna_precision,
        qd_en=pc.core_qd_en,
        dw_flag=0,
        dataout_height=Mp - 1,
        dataout_width=0,
        dataout_channel=N - 1,
    )

    dst_surf_stride = Mp * 1
    if output_fp16:
        out_prec = PREC_FLOAT16
        fp16_en = 1
        se = 1
        surf_add = dst_surf_stride * 2
    else:
        out_prec = pc.out_precision
        fp16_en = 0
        se = pc.size_e
        surf_add = dst_surf_stride * pc.surf_multiplier

    dpu = DpuDesc(
        conv_mode=DIRECT_CONV,
        out_precision=out_prec,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        dst_base_addr=output_dma,
        dst_surf_stride=dst_surf_stride,
        width=core.dataout_width,
        height=core.dataout_height,
        channel=core.dataout_channel,
        **_bs_stage_flags(relu_only=relu),
        size_e_2=se, size_e_1=se, size_e_0=se,
        channel_wdma=core.dataout_channel,
        height_wdma=core.dataout_height,
        width_wdma=core.dataout_width,
        **_bn_stage_flags(),
        fp32tofp16_en=fp16_en,
        surf_add=surf_add,
    )

    return cna, core, dpu


# =============================================================================
# Depthwise conv_mode=3 descriptors
# =============================================================================

import struct as _struct

DW_MODE3 = 3  # Hardware conv_mode for depthwise convolution


def _feature_grains(H_in, kH, pad_top, data_entries, data_bank):
    """CNA feature_grains: input rows held in CBUF (shared by mode 0 and DW).

    Depthwise needs the real row count too: a small constant such as C/32
    only works while the whole input fits the default line buffering
    (roughly 12x12).
    """
    fg_max = H_in + kH + pad_top
    if data_bank <= 1 or fg_max * data_entries <= 768:
        fg = fg_max
    else:
        fg = min(fg_max - 1, max(9, -(-1120 // data_entries)))
    return min(fg, 1023)


def _fill_dw_mode3_descriptors(
    C: int, H: int, W: int, N: int,
    kH: int, kW: int, stride: int,
    pad_top: int, pad_bottom: int, pad_left: int, pad_right: int,
    input_dma: int, weights_dma: int, output_dma: int,
    relu: bool = False, clip_max: float = 0.0,
    has_bias: bool = False, bias_dma: int = 0,
    H_tile_out: int | None = None,
    m_offset: int = 0,
):
    """Compute CNA/CORE/DPU descriptors for depthwise conv_mode=3."""
    pc = PREC_FP16_CFG
    elem_size = pc.elem_size

    assert N == C, f"Depthwise requires N==C, got N={N}, C={C}"

    H_out = (H + pad_top + pad_bottom - kH) // stride + 1
    W_out = (W + pad_left + pad_right - kW) // stride + 1
    M_padded_full = pad_m(H_out * W_out)
    N_aligned = align_up(N, 16)

    K_eff = C * kH * kW
    wbpk = K_eff * elem_size

    fd_bytes = H * W * C * elem_size
    data_bank, weight_bank, kernel_groups = _allocate_cbuf(
        fd_bytes, wbpk, 1, fixed_groups=0)

    line_stride = W * 4
    surf_stride = (H * W - 4 * W) & 0xFFFFFFF   # S - 4*W, S = H*W (as mode 0)

    cna = CnaDesc(
        conv_mode=DW_MODE3,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        datain_width=W,
        datain_height=H,
        datain_channel=C,
        datain_channel_upper=min(C - 1, 63) if C > 64 else None,
        dataout_width=W_out,
        dataout_height=H_out,
        dataout_atomics=H_out * W_out,
        weight_width=kW,
        weight_height=kH,
        weight_kernels=1,
        weight_bytes_per_kernel=wbpk,
        weight_bytes=wbpk,
        conv_x_stride=stride,
        conv_y_stride=stride,
        pad_left=pad_left, pad_top=pad_top,
        pad_right=pad_right, pad_bottom=pad_bottom,
        feature_grains=_feature_grains(H, kH, pad_top, W * ((C + 31) // 32), data_bank),
        data_bank=data_bank,
        weight_bank=weight_bank,
        kernel_groups=kernel_groups,
        data_entries=W * ((C + 31) // 32),
        feature_base_addr=input_dma,
        line_stride=line_stride,
        surf_stride=surf_stride,
        dma_width=W,
        dma_height=H,
        dma_channel=C,
        decompress_addr0=weights_dma,
    )

    core = CoreDesc(
        proc_precision=pc.cna_precision,
        qd_en=0,
        dw_flag=1,
        dataout_height=H_out - 1,
        dataout_width=W_out - 1,
        dataout_channel=N_aligned - 1,
    )

    dpu = DpuDesc(
        conv_mode=DW_MODE3,
        out_precision=PREC_FLOAT16,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        fp32tofp16_en=1,
        dst_base_addr=output_dma,
        dst_surf_stride=M_padded_full,
        width=W_out - 1,
        height=H_out - 1,
        channel=N_aligned - 1,
        size_e_2=3, size_e_1=3, size_e_0=3,
        surf_add=M_padded_full * 4,
        width_wdma=core.dataout_width,
        height_wdma=core.dataout_height,
        channel_wdma=core.dataout_channel,
        **_bn_stage_flags(relu=relu, clip_max=clip_max, dw_mode=True),
        **_bs_stage_flags(has_bias=has_bias),
    )

    return cna, core, dpu


# =============================================================================
# fill_conv_mode0_descriptors (and mode 3 helper)
# =============================================================================

def _fill_conv_mode3_descriptors(
    C: int, H: int, W: int, N: int,
    stride: int,
    input_dma: int, weights_dma: int, output_dma: int,
    relu: bool, clip_max: float,
    has_bias: bool, bias_dma: int,
    has_residual: bool,
    H_tile_out: int | None,
    m_offset: int,
    mode3_n_idx: int,
):
    """Compute CNA/CORE/DPU descriptors for Mode 3 (CHANNEL_EXT) convolution."""
    pc = PREC_FP16_CFG
    elem_size = pc.elem_size
    C2 = 8

    H_out = (H + 1 + 0 - 3) // stride + 1
    W_out = (W + 1 + 0 - 3) // stride + 1
    M_padded_full = pad_m(H_out * W_out)
    H_out_eff = H_tile_out if H_tile_out is not None else H_out

    wbpk = C * elem_size * 9
    wt_banks = max(1, (wbpk + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE)

    line_stride = W * 4
    surf = line_stride * (H // 4 - 1)
    if surf < 0:
        surf += 1

    cna = CnaDesc(
        conv_mode=3,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        datain_width=W,
        datain_height=H,
        datain_channel=C,
        datain_channel_upper=min(C, 64) - 1,
        dataout_width=W_out,
        dataout_height=H_out_eff,
        dataout_atomics=H_out_eff * W_out,
        weight_width=3,
        weight_height=3,
        weight_kernels=1,
        weight_bytes_per_kernel=wbpk,
        weight_bytes=wbpk,
        conv_x_stride=stride,
        conv_y_stride=stride,
        pad_left=1, pad_top=1, pad_right=0, pad_bottom=0,
        feature_grains=N - 1,
        data_bank=NPU_CBUF_BANKS - wt_banks,
        weight_bank=wt_banks,
        kernel_groups=0,
        data_entries=W * (C // 32),
        feature_base_addr=input_dma + m_offset * C2 * elem_size,
        line_stride=line_stride,
        surf_stride=surf,
        dma_width=W,
        dma_height=H,
        dma_channel=align_up(C, 32),
        decompress_addr0=weights_dma + mode3_n_idx * C * elem_size * 9,
    )

    core = CoreDesc(
        proc_precision=pc.cna_precision,
        qd_en=0,
        dw_flag=0,
        dataout_channel=C - 1,
        dataout_height=H_out_eff - 1,
        dataout_width=W_out - 1,
    )

    dpu = DpuDesc(
        conv_mode=3,
        out_precision=PREC_FLOAT16,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        fp32tofp16_en=1,
        dst_base_addr=output_dma + m_offset * C2 * elem_size,
        dst_surf_stride=M_padded_full,
        width=W_out - 1,
        height=H_out_eff - 1,
        channel=C - 1,
        size_e_2=3, size_e_1=3, size_e_0=3,
        surf_add=M_padded_full,
        channel_wdma=C - 1,
        width_wdma=W_out - 1,
        height_wdma=H_out_eff - 1,
        **_bn_stage_flags(relu=relu, clip_max=clip_max, force_clip6=True),
        **_bs_stage_flags(has_bias=has_bias),
        ew_cfg_override=_ew_override(has_residual=has_residual),
    )

    return cna, core, dpu


def fill_conv_mode0_descriptors(
    C: int, H: int, W: int, N: int,
    kH: int, kW: int, stride: int,
    pad_top: int, pad_bottom: int, pad_left: int, pad_right: int,
    input_dma: int, weights_dma: int, output_dma: int,
    relu: bool = False, clip_max: float = 0.0,
    has_bias: bool = False, bias_dma: int = 0,
    has_residual: bool = False,
    groups: int = 1,
    H_tile_out: int | None = None,
    m_offset: int = 0,
    is_depthwise: bool = False,
    conv_mode: int = 0,
    mode3_n_idx: int = 0,
):
    """Compute CNA/CORE/DPU descriptors for Mode 0 or Mode 3 convolution.

    Mode 0 uses the same 112-regcmd template as matmul (gen_cna_dpu_regcmds).
    The CNA performs im2col internally based on spatial dimension registers.

    For depthwise (is_depthwise=True), delegates to conv_mode=3 native DW
    where the CNA does depthwise im2col with weight_kernels=1 and K_eff=C*kH*kW.

    Mode 3 (CHANNEL_EXT) uses a virtual 3x3 kernel over channel-extended
    spatial positions, with weight_kernels=1 and FP32 DPU pipeline.
    mode3_n_idx selects which output channel this task computes.

    Returns (cna, core, dpu) or raises ValueError on CBUF overflow.
    """
    pc = PREC_FP16_CFG
    elem_size = pc.elem_size  # 2 for FP16

    if is_depthwise:
        return _fill_dw_mode3_descriptors(
            C=C, H=H, W=W, N=N,
            kH=kH, kW=kW, stride=stride,
            pad_top=pad_top, pad_bottom=pad_bottom,
            pad_left=pad_left, pad_right=pad_right,
            input_dma=input_dma, weights_dma=weights_dma, output_dma=output_dma,
            relu=relu, clip_max=clip_max,
            has_bias=has_bias, bias_dma=bias_dma,
            H_tile_out=H_tile_out, m_offset=m_offset,
        )

    if conv_mode == 3:
        return _fill_conv_mode3_descriptors(
            C=C, H=H, W=W, N=N, stride=stride,
            input_dma=input_dma, weights_dma=weights_dma, output_dma=output_dma,
            relu=relu, clip_max=clip_max,
            has_bias=has_bias, bias_dma=bias_dma,
            has_residual=has_residual,
            H_tile_out=H_tile_out, m_offset=m_offset,
            mode3_n_idx=mode3_n_idx,
        )

    C2 = 8  # FP16 channel group size
    C_aligned = align_up(C, 32)
    N_aligned = align_up(N, 16)

    H_out = (H + pad_top + pad_bottom - kH) // stride + 1
    W_out = (W + pad_left + pad_right - kW) // stride + 1
    M_padded_full = pad_m(H_out * W_out)

    H_out_eff = H_tile_out if H_tile_out is not None else H_out
    M = H_out_eff * W_out
    Mp = pad_m(M)

    if kH == 1 and kW == 1:
        K_eff = C_aligned
    else:
        K_eff = C_aligned * kH * kW
    K_eff_al32 = align_up(K_eff, 32)

    if Mp + 1 > 1023:
        raise ValueError(
            f"Mode 0: M_padded={Mp}, feature_grains={Mp+1} exceeds 10-bit max (1023). "
            f"Need spatial tiling for H_out={H_out}×W_out={W_out}."
        )

    wbpk = K_eff_al32 * elem_size
    fd_bytes = Mp * K_eff_al32 * elem_size
    data_bank, weight_bank, kernel_groups = _allocate_cbuf(
        fd_bytes, wbpk, N, dbl_buf_K=K_eff_al32)

    if kH > 1 or kW > 1:
        data_entries = W
    else:
        data_entries = (K_eff_al32 + pc.c2_divisor - 1) // pc.c2_divisor

    H_in_eff = H_tile_out if (H_tile_out is not None and kH == 1 and kW == 1) else H
    line_stride = W * 4
    surf = line_stride * (H // 4 - 1)
    if surf < 0:
        surf += 1

    cna = CnaDesc(
        conv_mode=0,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        datain_width=W,
        datain_height=H_in_eff,
        datain_channel=C_aligned,
        dataout_width=W_out,
        dataout_height=H_out_eff,
        dataout_atomics=M,
        weight_width=kW,
        weight_height=kH,
        weight_kernels=N,
        weight_bytes_per_kernel=wbpk,
        weight_bytes=wbpk * N,
        conv_x_stride=stride,
        conv_y_stride=stride,
        pad_left=pad_left, pad_top=pad_top,
        pad_right=pad_right, pad_bottom=pad_bottom,
        feature_grains=Mp + 1,
        data_bank=data_bank,
        weight_bank=weight_bank,
        kernel_groups=kernel_groups,
        data_entries=data_entries,
        feature_base_addr=input_dma + m_offset * C2 * elem_size,
        line_stride=line_stride,
        surf_stride=surf,
        dma_width=W,
        dma_height=H_in_eff,
        dma_channel=C_aligned,
        decompress_addr0=weights_dma,
    )

    core = CoreDesc(
        proc_precision=pc.cna_precision,
        qd_en=pc.core_qd_en,
        dw_flag=0,
        dataout_channel=N_aligned - 1,
        dataout_height=H_out_eff - 1,
        dataout_width=W_out - 1,
    )

    dpu = DpuDesc(
        conv_mode=0,
        out_precision=PREC_FLOAT16,
        in_precision=pc.cna_precision,
        proc_precision=pc.cna_precision,
        fp32tofp16_en=1,
        dst_base_addr=output_dma + m_offset * C2 * elem_size,
        dst_surf_stride=M_padded_full,
        width=W_out - 1,
        height=H_out_eff - 1,
        channel=N_aligned - 1,
        size_e_2=1, size_e_1=1, size_e_0=1,
        surf_add=M_padded_full * 2,
        channel_wdma=core.dataout_channel,
        width_wdma=core.dataout_width,
        height_wdma=core.dataout_height,
        **_bn_stage_flags(relu=relu, clip_max=clip_max),
        **_bs_stage_flags(has_bias=has_bias),
        ew_cfg_override=_ew_override(has_residual=has_residual),
    )

    return cna, core, dpu


# =============================================================================
# gen_cna_dpu_regcmds
# =============================================================================

def gen_cna_dpu_regcmds(ops: np.ndarray, cna: CnaDesc, core: CoreDesc, dpu: DpuDesc):
    """Write 112 register commands for CNA + CORE + DPU into ops array.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT (112)
    cna : CnaDesc
    core : CoreDesc
    dpu : DpuDesc

    Constant fields removed from descriptors are hardcoded here:
    - CNA: CVT_CON0=0x0B, CVT_CON1-4=0x00010000, CVT_CON5=0,
      FC_CON0=0, FC_CON1=0, FC_CON2=0, DMA_CON0=0x000F000F
    - CORE: CLIP_TRUNCATE=0
    - DPU: FEATURE_MODE_CFG hardcodes burst_len=0xF, output_mode=2,
      flying_mode=0; BS_OW_CFG hardcodes od_bypass=1;
      EW_CFG=0x383 (all bypass) unless overridden; S_POINTER=0x0E;
      OUT_CVT offset=0, scale uses fp32tofp16_en|1, shift=0;
      LUT regs all zero.
    """
    # ---- CNA preamble (ops[0..3]) ----
    v = ((cna.weight_bank & 0xF) << 4) | (cna.data_bank & 0xF)
    ops[0] = npuop(OP_REG_CNA, v, CNA_CBUF_CON0)
    ops[1] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)
    ops[2] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)
    v = ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xF)
    ops[3] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

    # ---- DPU pointer (ops[4]) ----
    ops[4] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER)

    # ---- CNA configuration (ops[5..52]) ----
    v = ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xF)
    ops[5] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

    v = ((cna.kernel_groups & 0xFF) << 16) | ((cna.feature_grains & 0x3FF) << 4)
    ops[6] = npuop(OP_REG_CNA, v, CNA_CONV_CON2)

    v = ((cna.conv_y_stride & 0x7) << 3) | (cna.conv_x_stride & 0x7)
    ops[7] = npuop(OP_REG_CNA, v, CNA_CONV_CON3)

    v = ((cna.datain_width & 0x7FF) << 16) | (cna.datain_height & 0x7FF)
    ops[8] = npuop(OP_REG_CNA, v, CNA_DATA_SIZE0)

    upper = cna.datain_channel_upper if cna.datain_channel_upper is not None else (cna.datain_channel - 1)
    v = ((upper & 0xFFFF) << 16) | (cna.datain_channel & 0xFFFF)
    ops[9] = npuop(OP_REG_CNA, v, CNA_DATA_SIZE1)

    ops[10] = npuop(OP_REG_CNA, cna.dataout_width & 0x7FF, CNA_DATA_SIZE2)
    ops[11] = npuop(OP_REG_CNA, cna.dataout_atomics & 0x3FFFF, CNA_DATA_SIZE3)
    ops[12] = npuop(OP_REG_CNA, cna.weight_bytes & 0xFFFFFFFF, CNA_WEIGHT_SIZE0)
    ops[13] = npuop(OP_REG_CNA, cna.weight_bytes_per_kernel & 0x7FFFF, CNA_WEIGHT_SIZE1)

    v = ((cna.weight_width & 0x1F) << 24) | ((cna.weight_height & 0x1F) << 16) | (cna.weight_kernels & 0x3FFF)
    ops[14] = npuop(OP_REG_CNA, v, CNA_WEIGHT_SIZE2)

    v = ((cna.weight_bank & 0xF) << 4) | (cna.data_bank & 0xF)
    ops[15] = npuop(OP_REG_CNA, v, CNA_CBUF_CON0)

    ops[16] = npuop(OP_REG_CNA, cna.data_entries & 0x1FFF, CNA_CBUF_CON1)

    # Hardcoded: data_sign=1, cvt_type=1, cvt_bypass=1, cvt_truncate=0
    ops[17] = npuop(OP_REG_CNA, 0x0B, CNA_CVT_CON0)

    # Hardcoded: scale=1, offset=0 for all 4 CVT channels
    ops[18] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON1)
    ops[19] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON2)
    ops[20] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON3)
    ops[21] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON4)

    # Hardcoded: fc_skip_en=0, data_offset=0
    ops[22] = npuop(OP_REG_CNA, 0, CNA_FC_CON0)
    ops[23] = npuop(OP_REG_CNA, 0, CNA_FC_CON1)

    v = ((cna.pad_left & 0xF) << 4) | (cna.pad_top & 0xF)
    ops[24] = npuop(OP_REG_CNA, v, CNA_PAD_CON0)

    ops[25] = npuop(OP_REG_CNA, cna.feature_base_addr & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)
    # Hardcoded: weight_offset=0
    ops[26] = npuop(OP_REG_CNA, 0, CNA_FC_CON2)

    # Hardcoded: weight_burst_len=0xF, data_burst_len=0xF
    ops[27] = npuop(OP_REG_CNA, 0x000F000F, CNA_DMA_CON0)

    ops[28] = npuop(OP_REG_CNA, cna.line_stride & 0xFFFFFFF, CNA_DMA_CON1)
    ops[29] = npuop(OP_REG_CNA, cna.surf_stride & 0xFFFFFFF, CNA_DMA_CON2)

    v = ((cna.dma_width & 0x7FF) << 16) | (cna.dma_height & 0x7FF)
    ops[30] = npuop(OP_REG_CNA, v, CNA_FC_DATA_SIZE0)

    ops[31] = npuop(OP_REG_CNA, cna.dma_channel & 0xFFFF, CNA_FC_DATA_SIZE1)

    # Weight decompression (unused — all zeros)
    ops[32] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)
    ops[33] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)
    ops[34] = npuop(OP_REG_CNA, cna.decompress_addr0 & 0xFFFFFFFF, CNA_DCOMP_ADDR0)
    for i, reg in enumerate(range(CNA_DCOMP_AMOUNT, CNA_DCOMP_AMOUNT15 + 4, 4)):
        ops[35 + i] = npuop(OP_REG_CNA, 0, reg)
    # Hardcoded: cvt_truncate=0
    ops[51] = npuop(OP_REG_CNA, 0, CNA_CVT_CON5)

    v = ((cna.pad_right & 0xF) << 4) | (cna.pad_bottom & 0xF)
    ops[52] = npuop(OP_REG_CNA, v, CNA_PAD_CON1)

    # ---- CORE configuration (ops[53..57]) ----
    v = ((core.proc_precision & 0x7) << 8) | ((core.dw_flag & 0x1) << 1) | (core.qd_en & 0x1)
    if cna.conv_mode == 3:
        v |= (1 << 1)  # CHANNEL_EXT flag for conv_mode 3
    ops[53] = npuop(OP_REG_CORE, v, CORE_MISC_CFG)

    v = ((core.dataout_height & 0xFFFF) << 16) | (core.dataout_width & 0xFFFF)
    ops[54] = npuop(OP_REG_CORE, v, CORE_DATAOUT_SIZE_0)

    ops[55] = npuop(OP_REG_CORE, core.dataout_channel & 0xFFFF, CORE_DATAOUT_SIZE_1)
    # Hardcoded: clip_truncate=0, clip_round_type=0
    ops[56] = npuop(OP_REG_CORE, 0, CORE_CLIP_TRUNCATE)
    ops[57] = npuop(OP_REG_CORE, 0, CORE_3030)

    # ---- DPU configuration (ops[58..107]) ----
    # Hardcoded: burst_len=0xF, output_mode=2, flying_mode=0
    v = 0x1E4 | ((dpu.conv_mode & 0x3) << 3)
    ops[58] = npuop(OP_REG_DPU, v, DPU_FEATURE_MODE_CFG)

    v = ((dpu.out_precision & 0x7) << 29) | ((dpu.in_precision & 0x7) << 26) | (dpu.proc_precision & 0x7)
    ops[59] = npuop(OP_REG_DPU, v, DPU_DATA_FORMAT)

    ops[60] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND)
    ops[61] = npuop(OP_REG_DPU, dpu.dst_base_addr & 0xFFFFFFFF, DPU_DST_BASE_ADD)

    ops[62] = npuop(OP_REG_DPU, (dpu.dst_surf_stride & 0xFFFFFFF) << 4, DPU_DST_SURF_STRIDE)

    ops[63] = npuop(OP_REG_DPU, dpu.width & 0x1FFF, DPU_DATA_CUBE_WIDTH)
    ops[64] = npuop(OP_REG_DPU, dpu.height & 0x1FFF, DPU_DATA_CUBE_HEIGHT)
    ops[65] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH)

    v = ((dpu.channel & 0x1FFF) << 16) | (dpu.channel & 0x1FFF)
    ops[66] = npuop(OP_REG_DPU, v, DPU_DATA_CUBE_CHANNEL)

    # BS (Batch Scale) — configurable for bias addition
    v = ((dpu.bs_relu_bypass & 0x1) << 6) | ((dpu.bs_mul_bypass & 0x1) << 4) | ((dpu.bs_alu_bypass & 0x1) << 1) | (dpu.bs_bypass & 0x1)
    if not dpu.bs_bypass:
        v |= (1 << 8) | (1 << 17)  # per-element data type + per-channel mode
    ops[67] = npuop(OP_REG_DPU, v, DPU_BS_CFG)
    ops[68] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG)
    ops[69] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG)
    ops[70] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP)

    # Hardcoded: od_bypass=1
    v = ((dpu.size_e_2 & 0x7) << 8) | ((dpu.size_e_1 & 0x7) << 5) | ((dpu.size_e_0 & 0x7) << 2) | (1 << 1)
    ops[71] = npuop(OP_REG_DPU, v, DPU_BS_OW_CFG)
    ops[72] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP)

    ops[73] = npuop(OP_REG_DPU, dpu.channel_wdma & 0x1FFF, DPU_WDMA_SIZE_0)

    v = ((dpu.height_wdma & 0x1FFF) << 16) | (dpu.width_wdma & 0x1FFF)
    ops[74] = npuop(OP_REG_DPU, v, DPU_WDMA_SIZE_1)

    # BN (Batch Norm) — bypassed unless clip/relu activation is fused
    v = (
        ((dpu.bn_relux_compare_en & 0x1) << 7)
        | ((dpu.bn_relu_bypass & 0x1) << 6)
        | ((dpu.bn_mul_bypass & 0x1) << 4)
        | ((dpu.bn_alu_bypass & 0x1) << 1)
        | (dpu.bn_bypass & 0x1)
    )
    if dpu.bn_dw_mode:
        v |= 0x80  # bit 7: DW mode flag
    ops[75] = npuop(OP_REG_DPU, v, DPU_BN_CFG)
    ops[76] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG)
    ops[77] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG)
    ops[78] = npuop(OP_REG_DPU, dpu.bn_relux_cmp & 0xFFFFFFFF, DPU_BN_RELUX_CMP)

    # EW (Element-Wise) — hardcoded 0x383 (all bypass) unless overridden
    ops[79] = npuop(OP_REG_DPU, dpu.ew_cfg_override or 0x383, DPU_EW_CFG)
    ops[80] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET)
    ops[81] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE)
    ops[82] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP)

    # Output conversion — hardcoded: offset=0, scale=1 (with fp32tofp16 flag), shift=0
    ops[83] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET)
    v = ((dpu.fp32tofp16_en & 0x1) << 16) | 1
    ops[84] = npuop(OP_REG_DPU, v, DPU_OUT_CVT_SCALE)
    ops[85] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT)

    # EW operand values (all zero)
    for i, reg in enumerate(range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4)):
        ops[86 + i] = npuop(OP_REG_DPU, 0, reg)

    ops[94] = npuop(OP_REG_DPU, (dpu.surf_add & 0xFFFFFFF) << 4, DPU_SURFACE_ADD)
    ops[95] = npuop(OP_REG_DPU, 0, DPU_40C4)

    # LUT configuration — all zero (hardcoded)
    for i, reg in enumerate(_LUT_REGS):
        ops[96 + i] = npuop(OP_REG_DPU, 0, reg)

    # ---- PC control tail (ops[108..111]) ----
    _write_pc_tail(ops, 108, PC_ENABLE_DPU | PC_ENABLE_CNA | PC_ENABLE)


# =============================================================================
# PC Chaining and Tiling
# =============================================================================

def patch_pc_chain(ops: np.ndarray, next_dma_addr: int, next_n_cmds: int = REGCMD_COUNT) -> None:
    """Patch PC tail of a CNA+DPU task to chain to the next task.

    The PC_BASE_ADDRESS regcmd (ops[108]) directly updates the hardware's
    PC data fetch address — it must be an absolute DMA address.
    PC_REGISTER_AMOUNTS (ops[109]) encodes the command count as
    next_n_cmds // 2 - 1 (matching kernel PC_DATA_AMOUNT formula).

    Parameters
    ----------
    ops : numpy uint64 array (length REGCMD_COUNT)
        Register commands for this task (already generated).
    next_dma_addr : int
        Absolute DMA address of the next task's regcmd blob.
    next_n_cmds : int
        Number of 64-bit register commands in the next task (default 112).
    """
    ops[108] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[109] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


def compute_m_tile(K_aligned: int, Mp: int | None = None) -> int:
    """Compute maximum M_tile that fits in CBUF for given K_aligned (FP16).

    This uses the hardware-specific formula from the reverse-engineered driver.
    M-tiling is needed when the batch/sequence dimension (M) is too large to
    fit in the NPU's Coefficient Buffer (CBUF) simultaneously.

    Parameters
    ----------
    K_aligned : int
        K dimension aligned to 32.
    Mp : int, optional
        Padded M dimension (M if M<=1, else next multiple of 4).
        If None, returned tile_size is not capped.

    Returns
    -------
    int
        Maximum tile size for M dimension (multiple of 4).

    Formula
    -------
    The CBUF has 12 banks of 32KB each. Feature data (input) needs:
        fd_bytes = Mp * K_aligned * 2 (FP16)
        fd_banks = ceil(fd_bytes / 32768)

    We reserve at least 1 bank for weights (min_wb), so:
        max_fd_banks = NPU_CBUF_BANKS - min_wb
        max_pad_m = (max_fd_banks * NPU_CBUF_BANK_SIZE) // (K_aligned * 2)
        m_tile = floor(max_pad_m / 4) * 4  # Must be multiple of 4
    """
    # Minimum weight banks (32 * K_aligned is the weight read stride)
    min_wb = ((32 * K_aligned + NPU_CBUF_BANK_SIZE // 2)
              + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if min_wb < 1:
        min_wb = 1

    # Max feature data banks
    max_fd_banks = NPU_CBUF_BANKS - min_wb
    if max_fd_banks > NPU_CBUF_BANKS - 1:
        max_fd_banks = NPU_CBUF_BANKS - 1
    if max_fd_banks < 1:
        max_fd_banks = 1

    # Max padded M that fits in available banks
    max_pad_m = (max_fd_banks * NPU_CBUF_BANK_SIZE) // (K_aligned * 2)

    # Round down to multiple of 4
    m_tile = (max_pad_m // 4) * 4
    if m_tile < 4:
        m_tile = 4

    # Cap at Mp if provided
    if Mp is not None and m_tile > Mp:
        m_tile = Mp

    return m_tile


def compute_n_tile(N: int) -> int:
    """Compute N tile size for output channel dimension.

    N-tiling is needed when N > NPU_MAX_N_PER_SUBMIT (8192).
    Each tile can have at most 8192 output channels.

    Parameters
    ----------
    N : int
        Total N dimension (output channels).

    Returns
    -------
    int
        Tile size for N dimension (min(N, 8192)).
    """
    return min(N, NPU_MAX_N_PER_SUBMIT)


# =============================================================================
# EW (Elementwise) Operations
# =============================================================================

# EW operation configuration table (from codebook RE and RKNN-Lite probes)
_EW_OP_TABLE = {
    'add': {
        'feature_mode_cfg': 0x000001E5,
        'data_format': 0x48000002,
        'ew_cfg': 0x108202C0,
        'out_cvt_scale': 0x00010001,
        'rdma_5034': 0x40000008,
    },
    'mul': {
        'feature_mode_cfg': 0x000001E5,
        'data_format': 0x48000002,
        'ew_cfg': 0x108003C4,
        'out_cvt_scale': 0x00010001,
        'rdma_5034': 0x40000008,
    },
}

# PC enable flag for elementwise (DPU_RDMA block)
PC_ENABLE_DPU_RDMA = 0x10


def gen_ew_op(
    ops: np.ndarray,
    op: str,
    cube_w: int,
    cube_h: int,
    cube_c: int,
    src_a_dma: int,
    src_b_dma: int,
    dst_dma: int,
    surf_stride: int,
) -> None:
    """Generate 73 register commands for DPU+DPU_RDMA elementwise operation.

    Parameters
    ----------
    ops : numpy uint64 array of length REGCMD_COUNT_EW
    op : str
        'add' or 'mul'.
    cube_w, cube_h, cube_c : int
        0-based cube dimensions (value-1). E.g. width=C means cube_w=C-1.
    src_a_dma, src_b_dma, dst_dma : int
        DMA addresses for the two inputs and the output.
    surf_stride : int
        Bytes between channel surfaces.
    """
    if op not in _EW_OP_TABLE:
        raise ValueError(f"Unknown op '{op}', expected 'add' or 'mul'")
    cfg = _EW_OP_TABLE[op]

    i = 0

    # ---- S_POINTERs ----
    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

    # ---- DPU configuration ----
    ops[i] = npuop(OP_REG_DPU, cfg['feature_mode_cfg'], DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['data_format'], DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dst_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_DST_SURF_STRIDE); i += 1

    # Cube dimensions (0-based)
    ops[i] = npuop(OP_REG_DPU, cube_w & 0x1FFF, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_h & 0x1FFF, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    cube_channel = ((cube_c & 0x1FFF) << 16) | (cube_c & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, cube_channel, DPU_DATA_CUBE_CHANNEL); i += 1

    # BS — bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

    # WDMA size: size_0 = channels, size_1 = height<<16 | width
    ops[i] = npuop(OP_REG_DPU, cube_c & 0xFFFF, DPU_WDMA_SIZE_0); i += 1
    wdma_1 = ((cube_h & 0x1FFF) << 16) | (cube_w & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, wdma_1, DPU_WDMA_SIZE_1); i += 1

    # BN — bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

    # EW — ACTIVE
    ops[i] = npuop(OP_REG_DPU, cfg['ew_cfg'], DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

    # Output conversion
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['out_cvt_scale'], DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT); i += 1

    # EW operand values (all zero)
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # Surface address
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

    # LUT (unused)
    for reg in _LUT_REGS:
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # ---- DPU_RDMA configuration (17 registers) ----
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_w & 0x1FFF, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_h & 0x1FFF, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_c & 0x1FFF, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_a_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cfg['rdma_5034'], DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_b_dma & 0xFFFFFFFF, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, surf_stride & 0xFFFFFFFF, DPU_RDMA_EW_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x17849, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

    # ---- PC control tail (4 commands) ----
    _write_pc_tail(ops, i, TASK_EW_ENABLE_MASK)
    i += 4

    assert i == REGCMD_COUNT_EW, f"Expected {REGCMD_COUNT_EW} commands, wrote {i}"


# =============================================================================
# Conv2D Mode 6 (Direct Spatial Convolution)
# =============================================================================

def gen_conv_fp16_mode6(ops, M, K, N, input_dma, weights_dma, output_dma,
                        kH, kW, stride, H_out, W_out, H_in=32, W_in=32,
                        rdma_dma=None, relu=False):
    """Generate 130 register commands for FP16 conv using RKNN's mode 6.

    Mode 6 is the direct spatial convolution path used by RKNN.  Register
    formulas were decoded by comparing 5 conv traces with varying kH, kW,
    N, and stride (all with C=3, H_in=W_in=32).

    Parameters
    ----------
    M : int — H_out * W_out
    K : int — C_aligned * kH * kW (aligned to 32)
    N : int — output channels
    input_dma, weights_dma, output_dma : int — DMA addresses
    kH, kW : int — kernel size
    stride : int — stride (both H and W)
    H_out, W_out : int — output spatial dims
    H_in, W_in : int — input spatial dims
    rdma_dma : int | None — DPU_RDMA source address (defaults to output_dma)
    relu : bool — whether to apply ReLU
    """
    import math
    N_aligned = align_up(N, 16)
    M_padded = pad_m(M)

    # Decoded formulas (verified against 5 RKNN traces)
    conv_con2 = 0x200 | (math.ceil(kH / stride) << 4)
    conv_con3 = 9 * stride
    data_size0 = (H_in << 16) | (H_in - stride + 1 if stride > 1 else H_in)
    cbuf_con1 = W_in * (W_in - stride + 1)

    # CNA registers
    ops[0] = npuop(OP_REG_CNA, 0xB1, CNA_CBUF_CON0)                  # trace-frozen
    ops[1] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)
    ops[2] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)
    ops[3] = npuop(OP_REG_CNA, 0x6000A120, CNA_CONV_CON1)            # lower bits: C=32, mode=0; upper 0x6000 from trace
    ops[4] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER)
    ops[5] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER)
    ops[6] = npuop(OP_REG_CNA, 0x6000A120, CNA_CONV_CON1)            # repeat
    ops[7] = npuop(OP_REG_CNA, conv_con2, CNA_CONV_CON2)
    ops[8] = npuop(OP_REG_CNA, conv_con3, CNA_CONV_CON3)
    ops[9] = npuop(OP_REG_CNA, data_size0, CNA_DATA_SIZE0)
    ops[10] = npuop(OP_REG_CNA, 0x00020008, CNA_DATA_SIZE1)           # constant for C_aligned=32
    ops[11] = npuop(OP_REG_CNA, H_out, CNA_DATA_SIZE2)
    ops[12] = npuop(OP_REG_CNA, M, CNA_DATA_SIZE3)
    ops[13] = npuop(OP_REG_CNA, N * K // 2, CNA_WEIGHT_SIZE0)
    ops[14] = npuop(OP_REG_CNA, K // 2, CNA_WEIGHT_SIZE1)
    ops[15] = npuop(OP_REG_CNA, (kH << 24) | (kW << 16) | N, CNA_WEIGHT_SIZE2)
    ops[16] = npuop(OP_REG_CNA, 0xB1, CNA_CBUF_CON0)                 # repeat
    ops[17] = npuop(OP_REG_CNA, cbuf_con1, CNA_CBUF_CON1)
    ops[18] = npuop(OP_REG_CNA, 0x0B, CNA_CVT_CON0)                  # data_sign=1, cvt_type=1, cvt_bypass=1
    ops[19] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON1)             # scale=1, offset=0
    ops[20] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON2)
    ops[21] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON3)
    ops[22] = npuop(OP_REG_CNA, 0x00010000, CNA_CVT_CON4)
    ops[23] = npuop(OP_REG_CNA, 0, CNA_FC_CON0)
    ops[24] = npuop(OP_REG_CNA, 0, CNA_FC_CON1)
    ops[25] = npuop(OP_REG_CNA, 0, CNA_PAD_CON0)                     # no padding for mode 6
    ops[26] = npuop(OP_REG_CNA, input_dma & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)
    ops[27] = npuop(OP_REG_CNA, 0, CNA_FC_CON2)
    ops[28] = npuop(OP_REG_CNA, 0x000F000F, CNA_DMA_CON0)            # burst_len=15
    ops[29] = npuop(OP_REG_CNA, 0x20, CNA_DMA_CON1)                  # trace-frozen: line stride
    ops[30] = npuop(OP_REG_CNA, 0x3E0, CNA_DMA_CON2)                 # trace-frozen: surf stride
    ops[31] = npuop(OP_REG_CNA, data_size0, CNA_FC_DATA_SIZE0)        # mirrors DATA_SIZE0
    ops[32] = npuop(OP_REG_CNA, 0x08, CNA_FC_DATA_SIZE1)              # trace-frozen: channel=8
    ops[33] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)                    # repeat
    ops[34] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)                  # repeat
    ops[35] = npuop(OP_REG_CNA, weights_dma & 0xFFFFFFFF, CNA_DCOMP_ADDR0)
    for i in range(36, 52):
        ops[i] = npuop(OP_REG_CNA, 0, CNA_DCOMP_AMOUNT + (i - 36) * 4)
    ops[52] = npuop(OP_REG_CNA, 0, CNA_CVT_CON5)
    ops[53] = npuop(OP_REG_CNA, 0, CNA_PAD_CON1)

    # CORE registers
    ops[54] = npuop(OP_REG_CORE, 0x200, CORE_MISC_CFG)                # trace-frozen: mode 6 core config
    ops[55] = npuop(OP_REG_CORE, ((H_out - 1) << 16) | (H_out - 1), CORE_DATAOUT_SIZE_0)
    ops[56] = npuop(OP_REG_CORE, N_aligned - 1, CORE_DATAOUT_SIZE_1)
    ops[57] = npuop(OP_REG_CORE, 0, CORE_CLIP_TRUNCATE)
    ops[58] = npuop(OP_REG_CORE, 0, CORE_3030)

    # DPU registers
    ops[59] = npuop(OP_REG_DPU, 0x1E4, DPU_FEATURE_MODE_CFG)         # conv_mode=0, flying=1, output_mode=2, fp16
    ops[60] = npuop(OP_REG_DPU, 0x48000002, DPU_DATA_FORMAT)          # FP16 output format
    ops[61] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND)
    ops[62] = npuop(OP_REG_DPU, output_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD)
    ops[63] = npuop(OP_REG_DPU, M_padded * 16, DPU_DST_SURF_STRIDE)
    ops[64] = npuop(OP_REG_DPU, W_out - 1, DPU_DATA_CUBE_WIDTH)
    ops[65] = npuop(OP_REG_DPU, H_out - 1, DPU_DATA_CUBE_HEIGHT)
    ops[66] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH)
    ops[67] = npuop(OP_REG_DPU, ((N - 1) << 16) | (N_aligned - 1), DPU_DATA_CUBE_CHANNEL)

    # BS config — ReLU fusion
    if relu:
        ops[68] = npuop(OP_REG_DPU, 0x00020110, DPU_BS_CFG)          # BS active + ReLU
    else:
        ops[68] = npuop(OP_REG_DPU, 0x00020150, DPU_BS_CFG)          # BS bypassed

    ops[69] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG)
    ops[70] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG)
    ops[71] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP)
    ops[72] = npuop(OP_REG_DPU, 0x126, DPU_BS_OW_CFG)                # trace-frozen: size_e + od_bypass
    ops[73] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP)
    ops[74] = npuop(OP_REG_DPU, N_aligned - 1, DPU_WDMA_SIZE_0)
    ops[75] = npuop(OP_REG_DPU, ((H_out - 1) << 16) | (H_out - 1), DPU_WDMA_SIZE_1)
    ops[76] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG)                    # BN bypassed
    ops[77] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG)
    ops[78] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG)
    ops[79] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP)
    ops[80] = npuop(OP_REG_DPU, 0x383, DPU_EW_CFG)                   # EW bypassed
    ops[81] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET)
    ops[82] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE)
    ops[83] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP)
    ops[84] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET)
    ops[85] = npuop(OP_REG_DPU, 0x00010001, DPU_OUT_CVT_SCALE)       # fp32tofp16_en=1, scale=1
    ops[86] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT)
    # EW operand values (all zero)
    for i, reg in enumerate(range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4)):
        ops[87 + i] = npuop(OP_REG_DPU, 0, reg)
    ops[95] = npuop(OP_REG_DPU, M_padded * 32, DPU_SURFACE_ADD)      # C_aligned=32
    ops[96] = npuop(OP_REG_DPU, 0, DPU_40C4)
    # LUT configuration (all zero)
    for i, reg in enumerate(_LUT_REGS):
        ops[97 + i] = npuop(OP_REG_DPU, 0, reg)

    # DPU_RDMA registers
    ops[109] = npuop(OP_REG_DPU_RDMA, W_out - 1, DPU_RDMA_500C)
    ops[110] = npuop(OP_REG_DPU_RDMA, H_out - 1, DPU_RDMA_5010)
    ops[111] = npuop(OP_REG_DPU_RDMA, N_aligned - 1, DPU_RDMA_5014)
    ops[112] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SRC_A_ADDR)
    ops[113] = npuop(OP_REG_DPU_RDMA, 0x02, DPU_RDMA_501C)
    _rdma = (rdma_dma if rdma_dma is not None else output_dma) & 0xFFFFFFFF
    ops[114] = npuop(OP_REG_DPU_RDMA, _rdma, DPU_RDMA_5020)
    ops[115] = npuop(OP_REG_DPU_RDMA, M_padded * 16, DPU_RDMA_5028)  # line stride
    ops[116] = npuop(OP_REG_DPU_RDMA, M_padded * 16, DPU_RDMA_502C)  # surf stride
    ops[117] = npuop(OP_REG_DPU_RDMA, 0x01, DPU_RDMA_5034)           # trace-frozen
    ops[118] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SRC_ADDR)
    ops[119] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SURF_STRIDE)
    ops[120] = npuop(OP_REG_DPU_RDMA, 0x17850, DPU_RDMA_LINE_STRIDE) # trace-frozen
    ops[121] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE)
    ops[122] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C)
    ops[123] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064)
    ops[124] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG)
    ops[125] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C)

    # PC control tail
    _write_pc_tail(ops, 126, TASK_ENABLE_MASK_MODE6)


def patch_pc_chain_mode6(ops: np.ndarray, next_dma_addr: int, next_n_cmds: int = REGCMD_COUNT_MODE6) -> None:
    """Patch PC tail of a Mode 6 task to chain to the next task.

    Mode 6 tasks have 130 regcmds with PC tail at ops[126..129].
    """
    ops[126] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[127] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


# =============================================================================
# RegCmdGenerator
# =============================================================================

from .abstract import AbstractMatmulTask, AbstractElementwiseTask, AbstractConv2DTask


def _numpy_to_regcmds(ops: np.ndarray, count: int) -> list:
    """Convert numpy uint64 register command array to list of RegCmd objects.

    Shared helper for all generate_* methods to avoid duplicated decode logic.
    """
    regcmds = []
    for i in range(count):
        op_val = int(ops[i])
        op = (op_val >> 48) & 0xFFFF
        value = (op_val >> 16) & 0xFFFFFFFF
        reg = op_val & 0xFFFF

        if op == OP_REG_CNA:
            block = BlockType.CNA
        elif op == OP_REG_CORE:
            block = BlockType.CORE
        elif op == OP_REG_DPU:
            block = BlockType.DPU
        elif op == OP_REG_DPU_RDMA:
            block = BlockType.DPU_RDMA
        elif op == OP_REG_PC:
            block = BlockType.PC
        elif op == OP_NONE or op == OP_40 or op == OP_ENABLE:
            block = op
        else:
            block = BlockType(op & 0xFF00)

        regcmds.append(RegCmd(block, value, reg))
    return regcmds


def gen_bias_rdma_block(ops, start_idx, W_out, H_out, N_aligned,
                        bias_dma=0, has_bias=True,
                        has_residual=False, residual_dma=0, ew_surf_stride=0,
                        conv_mode: int = 0):
    """Write 17 DPU_RDMA registers for bias and/or fused residual reading.

    Configures the DPU_RDMA block to:
    - Read FP32 bias data via BS ALU (when has_bias)
    - Read FP16 residual data via EW pipeline (when has_residual)
    """
    # RDMA_5034: 0x01 for bias-only, 0x40000008 when EW residual is active
    rdma_5034 = 0x40000008 if has_residual else 0x01

    i = start_idx
    ops[i] = npuop(OP_REG_DPU_RDMA, W_out - 1, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, H_out - 1, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, N_aligned - 1, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x02 if has_bias else 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, bias_dma if has_bias else 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, rdma_5034, DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, residual_dma if has_residual else 0, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, ew_surf_stride if has_residual else 0, DPU_RDMA_EW_SURF_STRIDE); i += 1
    rdma_line_stride = 0x17856 if conv_mode == 3 else 0x17850
    ops[i] = npuop(OP_REG_DPU_RDMA, rdma_line_stride, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, ew_surf_stride if has_residual else 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, ew_surf_stride if has_residual else 0, DPU_RDMA_506C); i += 1
    return i


@dataclass
class RegCmdGenerator:
    """Generate RegCmds for AbstractTasks using real NPU register format.

    This is the correct implementation ported from rknpu-py.
    """
    base_addr: int = 0x10000000

    def generate_conv_mode0(
        self,
        task: AbstractConv2DTask,
        input_handle: 'TensorHandle',
        weight_handle: 'TensorHandle',
        output_handle: 'TensorHandle',
        bias_handle: 'TensorHandle | None' = None,
        residual_handle: 'TensorHandle | None' = None,
    ) -> Task:
        """Generate RegCmds for conv2d Mode 0 (im2col + MAC).

        Uses the same 112-regcmd template as matmul (gen_cna_dpu_regcmds).
        The CNA performs im2col internally based on the spatial dimension registers.

        When bias or residual is present, uses the 130-regcmd template with
        DPU_RDMA block for BS (bias) and/or EW (residual) pipelines.

        Args:
            task: AbstractConv2DTask with mode=0
            input_handle: Input tensor (shape: [H, W, C])
            weight_handle: Weight tensor (packed as matmul weights)
            output_handle: Output tensor (shape: [H_out, W_out, N])
            bias_handle: Optional bias tensor (per-channel)
            residual_handle: Optional residual tensor (fused EW add)

        Returns:
            Task with 112 or 130 RegCmds programmed
        """
        input_dma = input_handle.dma_addr
        weights_dma = weight_handle.dma_addr
        output_dma = output_handle.dma_addr
        bias_dma = bias_handle.dma_addr if bias_handle else 0
        residual_dma = residual_handle.dma_addr if residual_handle else 0

        cna, core, dpu = fill_conv_mode0_descriptors(
            C=task.C, H=task.H, W=task.W, N=task.N,
            kH=task.kH, kW=task.kW, stride=task.stride,
            pad_top=task.pad_top, pad_bottom=task.pad_bottom,
            pad_left=task.pad_left, pad_right=task.pad_right,
            input_dma=input_dma,
            weights_dma=weights_dma,
            output_dma=output_dma,
            relu=task.relu,
            clip_max=task.clip_max,
            has_bias=task.has_bias,
            bias_dma=bias_dma,
            has_residual=task.has_residual,
            groups=task.groups,
            H_tile_out=task.H_tile_out if task.is_mtile else None,
            m_offset=task.m_offset if task.is_mtile else 0,
            is_depthwise=task.is_depthwise,
            conv_mode=task.conv_mode,
            mode3_n_idx=getattr(task, 'mode3_n_idx', 0),
        )

        has_bias = task.has_bias and bias_handle is not None
        has_residual = task.has_residual and residual_handle is not None

        # 130-regcmd template for bias/residual (DPU_RDMA block carries LINE_STRIDE)
        # Mode 3 without bias uses 112-regcmd template (DPU_RDMA LINE_STRIDE not needed)
        if has_bias or has_residual:
            H_out_eff = task.H_tile_out if task.is_mtile and task.H_tile_out else task.H_out
            W_out = task.W_out
            N_aligned = align_up(task.N, 16)
            H_out = task.H_out
            Mp = pad_m(H_out * W_out)
            ew_surf_stride = Mp * 16  # 8 channels × 2 bytes per FP16 surface atom

            def fill_130(ops):
                # Generate 112-regcmd template first
                temp_ops = np.zeros(REGCMD_COUNT, dtype=np.uint64)
                gen_cna_dpu_regcmds(temp_ops, cna, core, dpu)

                # Build 130-regcmd array: insert DPU_RDMA S_POINTER at [5]
                # Layout: [0..4] preamble, [5] RDMA S_PTR, [6..108] CNA/CORE/DPU,
                # [109..125] RDMA block, [126..129] PC tail.
                ops[0:5] = temp_ops[0:5]
                ops[5] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER)
                ops[6:109] = temp_ops[5:108]

                # Apply EW_CFG override at ops[80] (position 79+1 due to RDMA S_PTR insertion)
                if has_residual and dpu.ew_cfg_override is not None:
                    ops[80] = npuop(OP_REG_DPU, dpu.ew_cfg_override, DPU_EW_CFG)

                gen_bias_rdma_block(ops, 109, W_out, H_out_eff, N_aligned,
                                    bias_dma=bias_dma, has_bias=has_bias,
                                    has_residual=has_residual,
                                    residual_dma=residual_dma,
                                    ew_surf_stride=ew_surf_stride,
                                    conv_mode=task.conv_mode)

                _write_pc_tail(ops, 126, TASK_ENABLE_MASK_MODE6)

            return _emit_task(REGCMD_COUNT_MODE6, 'mode6', fill_130)
        else:
            # No bias or residual: existing 112-regcmd path
            def fill_112(ops):
                gen_cna_dpu_regcmds(ops, cna, core, dpu)
            return _emit_task(REGCMD_COUNT, 'standard', fill_112)

    def generate_matmul(
        self,
        task: AbstractMatmulTask,
        input_a: 'TensorHandle',
        input_b: 'TensorHandle',
        output_c: 'TensorHandle',
    ) -> Task:
        """Generate RegCmds for matrix multiplication.

        Args:
            task: AbstractMatmulTask with dimensions (M, K, N)
            input_a: Left operand tensor (shape: [M, K])
            input_b: Right operand tensor (shape: [K, N])
            output_c: Output tensor (shape: [M, N])

        Returns:
            Task with RegCmds programmed
        """
        # Map precision to PrecisionConfig
        precision_map = {
            "float16": PREC_FP16_CFG,
            "int8": PREC_I8_CFG,
            "bfloat16": PREC_BF16_CFG,
            "int16": PREC_INT16_CFG,
        }
        pc = precision_map.get(task.precision, PREC_FP16_CFG)

        # Get DMA addresses from tensor handles
        input_dma = input_a.dma_addr
        weights_dma = input_b.dma_addr
        output_dma = output_c.dma_addr

        # Compute aligned dimensions (like rknpu-py does)
        # NPU requires K aligned to 32, N aligned to 16 for FP16
        M_actual = task.M_tile if task.is_mtile else task.M
        N_actual = task.N_tile if task.is_ntile else task.N

        # Align K and N for hardware (M is padded via pad_m in fill_matmul_descriptors)
        K_aligned = align_up(task.K, 32)
        N_aligned = align_up(N_actual, 16)

        # For N-tiling, add weight offset to read correct slice of weight matrix
        # Weight matrix [K, N] is packed as [K/16, N/32, 16, 32] by pack_weights_fp16
        # weight_index_fp16(C, k, c) returns packed index where C=K_aligned, k=n+1, c=k_idx+1
        if task.is_ntile and task.n_offset > 0:
            import sys
            sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
            from rknpu.layout import weight_index_fp16

            # Get packed index of weight [k=0, n=n_offset] (first row, first column of this tile)
            # This gives us the byte offset into the packed weight buffer
            weight_offset_idx = weight_index_fp16(K_aligned, task.n_offset + 1, 1)

            print(f"[DEBUG N-TILING] task={task.op_name}, n_offset={task.n_offset}")
            print(f"[DEBUG N-TILING] K_aligned={K_aligned}, weight_offset_idx={weight_offset_idx}")
            print(f"[DEBUG N-TILING] weights_dma before: 0x{weights_dma:x}")
            print(f"[DEBUG N-TILING] adding offset: {weight_offset_idx * 2} bytes")

            weights_dma = weights_dma + weight_offset_idx * 2  # Convert index to bytes

            print(f"[DEBUG N-TILING] weights_dma after: 0x{weights_dma:x}")

        # Fill descriptors with ALIGNED dimensions (critical for hardware correctness)
        cna, core, dpu = fill_matmul_descriptors(
            M_actual, K_aligned, N_aligned,
            input_dma, weights_dma, output_dma,
            task.relu, pc,
            output_fp16=getattr(task, 'output_fp16', False),
        )

        # Debug: Print key descriptor fields for N-tiled tasks
        if task.is_ntile:
            print(f"[DEBUG] Tile {task.op_name}:")
            print(f"  M_actual={M_actual}, K_aligned={K_aligned}, N_aligned={N_aligned}")
            print(f"  CNA: weight_kernels={cna.weight_kernels}, weight_bytes={cna.weight_bytes}")
            print(f"       weight_bytes_per_kernel={cna.weight_bytes_per_kernel}")
            print(f"       decompress_addr=0x{cna.decompress_addr0:x}")
            print(f"  CORE: dataout_channel={core.dataout_channel}")
            print(f"  DPU: channel={dpu.channel}, dst_base_addr=0x{dpu.dst_base_addr:x}")

        # Generate register commands
        def fill(ops):
            gen_cna_dpu_regcmds(ops, cna, core, dpu)
        return _emit_task(REGCMD_COUNT, 'standard', fill)

    def generate_elementwise(
        self,
        task: 'AbstractElementwiseTask',
        input_a: 'TensorHandle',
        input_b: 'TensorHandle',
        output: 'TensorHandle',
    ) -> Task:
        """Generate RegCmds for elementwise operation (e.g., Add, Mul).

        Args:
            task: AbstractElementwiseTask with operation type and shape
            input_a: First input tensor
            input_b: Second input tensor (for binary ops)
            output: Output tensor

        Returns:
            Task with RegCmds programmed
        """
        # Get DMA addresses
        src_a_dma = input_a.dma_addr
        src_b_dma = input_b.dma_addr
        dst_dma = output.dma_addr

        # Compute cube dimensions from shape
        # Elementwise uses [H_aligned/8, 1, C, 8] transposed layout
        # where H becomes channels and C becomes width
        shape = task.shape
        if len(shape) == 2:
            H, C = shape
        elif len(shape) == 1:
            H, C = 1, shape[0]
        else:
            raise ValueError(f"Elementwise expects 1D or 2D tensor, got shape {shape}")

        # H must be aligned to 8
        H_aligned = align_up(H, 8)
        if H_aligned > NPU_MAX_DPU_DIM:
            raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")

        # Cube dimensions are 0-based (value - 1)
        cube_w = C - 1      # width = C
        cube_h = 0          # height = 1
        cube_c = H_aligned - 1  # channels = H_aligned

        # Surface stride: C * 8 (C2) * 2 (FP16 bytes) = C * 16
        C2 = 8  # FP16 channel group
        surf_stride = C * C2 * 2

        # Map op_type to EW operation
        op_type = task.op_type.lower()
        if op_type not in ('add', 'mul'):
            raise ValueError(f"Unsupported elementwise op '{task.op_type}', expected 'Add' or 'Mul'")

        # Generate register commands
        def fill(ops):
            gen_ew_op(ops, op_type, cube_w, cube_h, cube_c,
                      src_a_dma, src_b_dma, dst_dma, surf_stride)
        return _emit_task(REGCMD_COUNT_EW, 'ew', fill)

    def generate_conv2d(
        self,
        task: AbstractConv2DTask,
        input_handle: 'TensorHandle',
        weight_handle: 'TensorHandle',
        output_handle: 'TensorHandle',
    ) -> Task:
        """Generate RegCmds for conv2d Mode 6 (direct spatial convolution).

        Args:
            task: AbstractConv2DTask with convolution dimensions
            input_handle: Input tensor (shape: [H, W, C])
            weight_handle: Weight tensor (shape: [N, C, kH, kW])
            output_handle: Output tensor (shape: [H_out, W_out, N])

        Returns:
            Task with 130 RegCmds programmed
        """
        input_dma = input_handle.dma_addr
        weights_dma = weight_handle.dma_addr
        output_dma = output_handle.dma_addr

        # Compute aligned dimensions
        C_aligned = task.C_aligned     # align_up(C, 32)
        K_eff = task.K_eff             # C_aligned * kH * kW
        N_aligned = task.N_aligned     # align_up(N, 16)
        M = task.M                     # H_out * W_out
        M_padded = task.M_padded

        # Generate 130 register commands
        def fill(ops):
            gen_conv_fp16_mode6(
                ops, M=M, K=K_eff, N=task.N,
                input_dma=input_dma, weights_dma=weights_dma,
                output_dma=output_dma,
                kH=task.kH, kW=task.kW, stride=task.stride,
                H_out=task.H_out, W_out=task.W_out,
                H_in=task.H, W_in=task.W, relu=task.relu,
            )
        return _emit_task(REGCMD_COUNT_MODE6, 'mode6', fill)
