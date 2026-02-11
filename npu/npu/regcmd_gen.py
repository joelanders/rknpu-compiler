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

@dataclass
class CnaDesc:
    conv_mode: int = 0
    in_precision: int = 0
    proc_precision: int = 0
    kernel_groups: int = 0
    feature_grains: int = 0
    conv_x_stride: int = 1
    conv_y_stride: int = 1
    datain_width: int = 0
    datain_height: int = 0
    datain_channel: int = 0
    dataout_width: int = 0
    dataout_height: int = 0
    dataout_atomics: int = 0
    weight_bytes: int = 0
    weight_bytes_per_kernel: int = 0
    weight_width: int = 1
    weight_height: int = 1
    weight_kernels: int = 0
    weight_bank: int = 0
    data_bank: int = 0
    data_entries: int = 0
    data_sign: int = 0
    cvt_type: int = 0
    cvt_bypass: int = 0
    cvt_scale0: int = 0
    cvt_scale1: int = 0
    cvt_scale2: int = 0
    cvt_scale3: int = 0
    cvt_offset0: int = 0
    cvt_offset1: int = 0
    cvt_offset2: int = 0
    cvt_offset3: int = 0
    cvt_truncate: int = 0
    fc_skip_en: int = 0
    data_offset: int = 0
    pad_left: int = 0
    pad_top: int = 0
    pad_right: int = 0
    pad_bottom: int = 0
    feature_base_addr: int = 0
    weight_offset: int = 0
    weight_burst_len: int = 0
    data_burst_len: int = 0
    line_stride: int = 0
    surf_stride: int = 0
    dma_width: int = 0
    dma_height: int = 0
    dma_channel: int = 0
    decompress_addr0: int = 0
    datain_channel_upper: int | None = None  # Override upper bits of CNA_DATA_SIZE1 (mode 3)


@dataclass
class CoreDesc:
    proc_precision: int = 0
    qd_en: int = 0
    dw_flag: int = 0  # bit 1 of CORE_MISC_CFG: set for conv_mode=3 DW
    dataout_height: int = 0
    dataout_width: int = 0
    dataout_channel: int = 0
    clip_truncate: int = 0
    clip_round_type: int = 0


@dataclass
class DpuDesc:
    burst_len: int = 0
    conv_mode: int = 0
    output_mode: int = 0
    flying_mode: int = 0
    out_precision: int = 0
    in_precision: int = 0
    proc_precision: int = 0
    dst_base_addr: int = 0
    dst_surf_stride: int = 0
    width: int = 0
    height: int = 0
    channel: int = 0
    bs_bypass: int = 1
    bs_alu_bypass: int = 1
    bs_mul_bypass: int = 1
    bs_relu_bypass: int = 1
    od_bypass: int = 1
    size_e_2: int = 0
    size_e_1: int = 0
    size_e_0: int = 0
    channel_wdma: int = 0
    height_wdma: int = 0
    width_wdma: int = 0
    bn_relu_bypass: int = 1
    bn_relux_compare_en: int = 0   # bit 7: enable relux compare (Clip/ReLU6 mode)
    bn_mul_bypass: int = 1
    bn_alu_bypass: int = 1
    bn_bypass: int = 1
    bn_per_channel: int = 0        # bit 17: per-channel data from memory
    bn_mul_cfg: int = 0
    bn_alu_cfg: int = 0
    bn_relux_cmp: int = 0
    ew_bypass: int = 1
    ew_op_bypass: int = 1
    ew_lut_bypass: int = 1
    ew_op_cvt_bypass: int = 1
    ew_relu_bypass: int = 1
    fp32tofp16_en: int = 0
    out_cvt_offset: int = 0
    out_cvt_scale: int = 1
    out_cvt_shift: int = 0
    out_cvt_type: int = 0
    surf_add: int = 0
    lut_cfg: int = 0
    lut_info: int = 0
    lut_le_start: int = 0
    lut_le_end: int = 0
    lut_lo_start: int = 0
    lut_lo_end: int = 0
    lut_le_slope_scale: int = 0
    lut_le_slope_shift: int = 0
    lut_lo_slope_scale: int = 0
    lut_lo_slope_shift: int = 0
    ew_cfg_override: int | None = None
    s_pointer: int = 0x0E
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


def pad_m(M: int) -> int:
    """Pad M to the next multiple of 4 (NPU processes height in groups of 4)."""
    if M <= 1:
        return M
    return ((M + 3) // 4) * 4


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

    cna = CnaDesc()
    cna.conv_mode = DIRECT_CONV
    cna.in_precision = pc.cna_precision
    cna.proc_precision = pc.cna_precision

    # feature_grains is encoded in 10 bits (& 0x3FF), max value 1023
    if Mp + 1 > 1023:
        raise ValueError(
            f"M_padded={Mp}: feature_grains={Mp+1} exceeds 10-bit register max "
            f"(1023)"
        )
    cna.feature_grains = Mp + 1
    cna.conv_x_stride = 1
    cna.conv_y_stride = 1
    cna.datain_width = 1
    cna.datain_height = Mp
    cna.datain_channel = K
    cna.dataout_width = 1
    cna.dataout_height = Mp
    cna.dataout_atomics = 1 * Mp
    cna.weight_width = 1
    cna.weight_height = 1
    cna.weight_kernels = N
    cna.weight_bytes_per_kernel = K * pc.elem_size
    cna.weight_bytes = cna.weight_bytes_per_kernel * N

    # CBUF bank allocation
    fd_bytes = Mp * K * pc.elem_size
    fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if fd_banks > NPU_CBUF_BANKS - 1:
        raise ValueError(
            f"Feature data needs {fd_banks} banks, max is {NPU_CBUF_BANKS - 1}"
        )
    if cna.weight_bytes_per_kernel > NPU_CBUF_BANK_SIZE:
        raise ValueError("Weight bytes per kernel exceeds one CBUF bank")
    weight_banks = NPU_CBUF_BANKS - fd_banks

    cna.weight_bank = weight_banks
    cna.data_bank = fd_banks

    # kernel_groups: how many weight passes
    weight_capacity = weight_banks * NPU_CBUF_BANK_SIZE
    kernels_per_group = weight_capacity // cna.weight_bytes_per_kernel
    if kernels_per_group == 0:
        raise ValueError("Zero kernels per group — N too large for CBUF")
    num_groups = (N + kernels_per_group - 1) // kernels_per_group
    cna.kernel_groups = num_groups - 1

    # Multi-pass double-buffering constraint
    if num_groups > 1:
        if 32 * K + NPU_CBUF_BANK_SIZE / 2 > weight_banks * NPU_CBUF_BANK_SIZE:
            raise ValueError("Multi-pass double-buffering constraint violated")

    cna.data_entries = (K + pc.c2_divisor - 1) // pc.c2_divisor
    cna.data_sign = 1
    cna.cvt_type = 1
    cna.cvt_bypass = 1
    cna.cvt_scale0 = 1
    cna.cvt_scale1 = 1
    cna.cvt_scale2 = 1
    cna.cvt_scale3 = 1
    cna.fc_skip_en = 0
    cna.feature_base_addr = input_dma
    cna.weight_burst_len = 0xF
    cna.data_burst_len = 0xF
    cna.line_stride = 1 * 4  # datain_width * 4
    surf = cna.line_stride * (Mp // 4 - 1)
    if surf < 0:
        surf += 1
    cna.surf_stride = surf
    cna.dma_width = 1
    cna.dma_height = Mp
    cna.dma_channel = K
    cna.decompress_addr0 = weights_dma

    core = CoreDesc()
    core.proc_precision = pc.cna_precision
    core.qd_en = pc.core_qd_en
    core.dataout_height = Mp - 1
    core.dataout_width = 0   # 1 - 1
    core.dataout_channel = N - 1

    dpu = DpuDesc()
    dpu.burst_len = 0xF
    dpu.conv_mode = DIRECT_CONV
    dpu.output_mode = 2
    dpu.out_precision = pc.out_precision
    dpu.in_precision = pc.cna_precision
    dpu.proc_precision = pc.cna_precision
    dpu.dst_base_addr = output_dma
    dpu.dst_surf_stride = Mp * 1  # dataout_height * dataout_width
    dpu.width = core.dataout_width
    dpu.height = core.dataout_height
    dpu.channel = core.dataout_channel

    dpu.bs_bypass = 0 if relu else 1
    dpu.bs_alu_bypass = 1
    dpu.bs_mul_bypass = 1
    dpu.bs_relu_bypass = 0 if relu else 1
    dpu.out_cvt_scale = 1

    if output_fp16:
        # DPU converts FP32 accumulation to FP16 before DRAM write.
        # out_precision must reflect the actual DRAM format (FP16),
        # size_e=1 (2 bytes/elem), surf_multiplier=2 (FP16 surface stride).
        dpu.out_precision = PREC_FLOAT16
        dpu.fp32tofp16_en = 1
        dpu.size_e_2 = 1   # FP16: element_size - 1 = 2 - 1 = 1
        dpu.size_e_1 = 1
        dpu.size_e_0 = 1
        dpu.surf_add = dpu.dst_surf_stride * 2  # FP16 surf multiplier
    else:
        dpu.size_e_2 = pc.size_e
        dpu.size_e_1 = pc.size_e
        dpu.size_e_0 = pc.size_e
        dpu.surf_add = dpu.dst_surf_stride * pc.surf_multiplier
    dpu.width_wdma = core.dataout_width
    dpu.height_wdma = core.dataout_height
    dpu.channel_wdma = core.dataout_channel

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
    """Compute CNA/CORE/DPU descriptors for depthwise conv_mode=3.

    conv_mode=3 is the native DW mode: CNA performs im2col on the depthwise
    input (weight_width=kW, weight_height=kH, weight_kernels=1) and the MAC
    array processes all channels of a single output pixel simultaneously.

    Key formulas (verified against official MobileNetV2 hardware trace):
    - K_eff = C * kH * kW (no alignment!)
    - wbpk = K_eff * 2 (FP16)
    - weight_kernels = 1 (always)
    - datain_channel = C (exact channel count, not aligned)
    - data_entries = W * ceil(C / 32)
    - feature_grains = input rows held in CBUF (as mode 0)
    - CBUF: fd_banks = ceil(H * W * C * 2 / BANK_SIZE)
    - BS pipeline uses FP32 (size_e=3), surf_add = M_padded * 4
    - CORE_MISC_CFG bit 1 = 1 (DW flag)

    Currently supports C >= 192 (large C mode). Small C (< 192) uses
    din_ch=32 spatial rearrangement which is not yet implemented.
    """
    pc = PREC_FP16_CFG
    elem_size = pc.elem_size  # 2 for FP16

    # DW: N must equal C
    assert N == C, f"Depthwise requires N==C, got N={N}, C={C}"

    # Output spatial dimensions
    H_out = (H + pad_top + pad_bottom - kH) // stride + 1
    W_out = (W + pad_left + pad_right - kW) // stride + 1
    M_full = H_out * W_out
    M_padded_full = pad_m(M_full)

    N_aligned = ((N + 15) // 16) * 16

    # K_eff: exact C * kernel_size (no alignment for mode 3)
    K_eff = C * kH * kW
    wbpk = K_eff * elem_size  # weight bytes per kernel

    # ---- CNA Descriptor ----
    cna = CnaDesc()
    cna.conv_mode = DW_MODE3
    cna.in_precision = pc.cna_precision
    cna.proc_precision = pc.cna_precision

    # Input dimensions (real spatial, no rearrangement for large C)
    cna.datain_width = W
    cna.datain_height = H
    cna.datain_channel = C  # Exact channel count (NOT C_aligned)
    # Upper half of CNA_DATA_SIZE1: capped to 6-bit max for mode 3
    if C > 64:
        cna.datain_channel_upper = min(C - 1, 63)

    # Output dimensions
    cna.dataout_width = W_out
    cna.dataout_height = H_out
    cna.dataout_atomics = H_out * W_out

    # Weight: mode 3 uses real kernel dimensions, kernels=1
    cna.weight_width = kW
    cna.weight_height = kH
    cna.weight_kernels = 1
    cna.weight_bytes_per_kernel = wbpk
    cna.weight_bytes = wbpk  # kernels=1, so total = per_kernel

    # Stride and padding (real values, CNA does im2col)
    cna.conv_x_stride = stride
    cna.conv_y_stride = stride
    cna.pad_left = pad_left
    cna.pad_top = pad_top
    cna.pad_right = pad_right
    cna.pad_bottom = pad_bottom

    # Feature grains: C/32 for large C (verified against trace)

    # CBUF bank allocation: fd_banks = ceil(H * W * C * 2 / BANK_SIZE)
    fd_bytes = H * W * C * elem_size
    fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if fd_banks > NPU_CBUF_BANKS - 1:
        raise ValueError(
            f"DW mode 3: feature data needs {fd_banks} banks, "
            f"max is {NPU_CBUF_BANKS - 1}. C={C}, H={H}, W={W}")
    weight_banks = NPU_CBUF_BANKS - fd_banks

    cna.data_bank = fd_banks
    cna.weight_bank = weight_banks

    # Kernel groups: always 0 for mode 3 (weight_kernels=1)
    cna.kernel_groups = 0

    # Data entries: W * ceil(C / 32)
    cna.data_entries = W * ((C + 31) // 32)
    cna.feature_grains = _feature_grains(H, kH, pad_top, cna.data_entries, cna.data_bank)
    cna.data_sign = 1
    cna.cvt_type = 1
    cna.cvt_bypass = 1
    cna.cvt_scale0 = 1
    cna.cvt_scale1 = 1
    cna.cvt_scale2 = 1
    cna.cvt_scale3 = 1
    cna.fc_skip_en = 0

    # Input DMA address
    cna.feature_base_addr = input_dma

    # DMA burst lengths
    cna.weight_burst_len = 0xF
    cna.data_burst_len = 0xF

    # DMA strides: line_stride = W * C2 * elem_size / 4 = W * 4
    cna.line_stride = W * 4
    cna.surf_stride = (H * W - 4 * W) & 0xFFFFFFF   # S - 4*W, S = H*W (as mode 0)

    # DMA dimensions
    cna.dma_width = W
    cna.dma_height = H
    cna.dma_channel = C  # Exact (not aligned — C is multiple of 32 for large C)

    # Weight address
    cna.decompress_addr0 = weights_dma

    # ---- CORE Descriptor ----
    core = CoreDesc()
    core.proc_precision = pc.cna_precision
    core.qd_en = 0  # Mode 3 DW: qd_en=0 (differs from mode 0 FP16 which uses 1)
    core.dw_flag = 1  # Mode 3 DW: bit 1 set in CORE_MISC_CFG
    core.dataout_height = H_out - 1
    core.dataout_width = W_out - 1
    core.dataout_channel = N_aligned - 1

    # ---- DPU Descriptor ----
    dpu = DpuDesc()
    dpu.burst_len = 0xF
    dpu.conv_mode = DW_MODE3  # DPU also uses conv_mode=3
    dpu.output_mode = 2
    dpu.out_precision = PREC_FLOAT16
    dpu.in_precision = pc.cna_precision
    dpu.proc_precision = pc.cna_precision
    dpu.fp32tofp16_en = 1

    # Output DMA address
    dpu.dst_base_addr = output_dma
    dpu.dst_surf_stride = M_padded_full

    # DPU data cube dimensions
    dpu.width = W_out - 1
    dpu.height = H_out - 1
    dpu.channel = N_aligned - 1

    # Mode 3 DW: BS pipeline processes in FP32 (size_e=3)
    dpu.size_e_2 = 3
    dpu.size_e_1 = 3
    dpu.size_e_0 = 3

    # Surface stride: FP32 multiplier (4 bytes) for mode 3 DW
    dpu.surf_add = M_padded_full * 4

    dpu.out_cvt_scale = 1

    # WDMA dimensions
    dpu.width_wdma = core.dataout_width
    dpu.height_wdma = core.dataout_height
    dpu.channel_wdma = core.dataout_channel

    # ---- Activation via BN stage ----
    # Mode 3 DW: bit 7 in BN_CFG (DW mode flag)
    dpu.bn_dw_mode = True
    if relu or clip_max > 0:
        dpu.bn_bypass = 0
        dpu.bn_relu_bypass = 0
        dpu.bn_mul_bypass = 1
        dpu.bn_alu_bypass = 1
        if clip_max > 0:
            dpu.bn_relux_cmp = _struct.unpack('<I', _struct.pack('<f', clip_max))[0]
    else:
        dpu.bn_bypass = 1
        dpu.bn_relu_bypass = 1
        dpu.bn_mul_bypass = 1
        dpu.bn_alu_bypass = 1

    # BS stage: bias addition
    if has_bias:
        dpu.bs_bypass = 0
        dpu.bs_alu_bypass = 0
        dpu.bs_mul_bypass = 1
        dpu.bs_relu_bypass = 1
    else:
        dpu.bs_bypass = 1
        dpu.bs_alu_bypass = 1
        dpu.bs_mul_bypass = 1
        dpu.bs_relu_bypass = 1

    return cna, core, dpu


# =============================================================================
# fill_conv_mode0_descriptors
# =============================================================================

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

    Mode 3 (CHANNEL_EXT) uses a virtual 3×3 kernel over channel-extended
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
    C2 = 8  # FP16 channel group size

    # Aligned dimensions
    C_aligned = ((C + 31) // 32) * 32
    C_aligned8 = ((C + 7) // 8) * 8
    N_aligned = ((N + 15) // 16) * 16

    # Output spatial dimensions (with padding)
    H_out = (H + pad_top + pad_bottom - kH) // stride + 1
    W_out = (W + pad_left + pad_right - kW) // stride + 1
    M_full = H_out * W_out
    M_padded_full = pad_m(M_full)

    # M-tiling: use tile dimensions for this submission
    H_out_eff = H_tile_out if H_tile_out is not None else H_out
    M = H_out_eff * W_out
    Mp = pad_m(M)

    # Effective K dimension for weight packing
    # The CNA processes channels in groups of c2_divisor (32 for FP16).
    # For spatial conv, K_eff must use C_aligned (align32) as the channel stride
    # within each kernel position, since the CNA's im2col pads channels to 32.
    if kH == 1 and kW == 1:
        K_eff = C_aligned  # 1x1: same as matmul K
    else:
        K_eff = C_aligned * kH * kW  # Spatial: C_aligned32 per kernel position

    # K_eff aligned to 32 — must match pack_weights_fp16 K alignment
    K_eff_al32 = ((K_eff + 31) // 32) * 32

    # ---- CNA Descriptor ----
    cna = CnaDesc()
    cna.conv_mode = conv_mode  # 0=standard, 3=CHANNEL_EXT (projection pw1x1)
    cna.in_precision = pc.cna_precision
    cna.proc_precision = pc.cna_precision

    # Spatial input dimensions (differs from matmul which uses width=1, height=Mp)
    # For M-tiling with 1x1 conv, CNA reads only tile rows of input
    H_in_eff = H_tile_out if (H_tile_out is not None and kH == 1 and kW == 1) else H
    cna.datain_width = W
    cna.datain_height = H_in_eff
    if conv_mode == 3:
        cna.datain_channel = C  # Mode 3: unaligned C
        cna.datain_channel_upper = min(C, 64) - 1  # Clamped at 63 for C > 32
    else:
        cna.datain_channel = C_aligned  # Must be aligned to 32 (CNA processes in 32-channel groups)

    # Spatial output dimensions (use tile dimensions)
    cna.dataout_width = W_out
    cna.dataout_height = H_out_eff
    cna.dataout_atomics = M

    # Kernel/weight configuration
    if conv_mode == 3:
        # Mode 3 (CHANNEL_EXT): virtual 3×3 kernel, one output channel per kernel pass
        cna.weight_width = 3
        cna.weight_height = 3
        cna.weight_kernels = 1
        cna.weight_bytes_per_kernel = C * elem_size * 9  # 3×3 × C channels
        cna.weight_bytes = cna.weight_bytes_per_kernel    # × 1 kernel
    else:
        cna.weight_width = kW
        cna.weight_height = kH
        cna.weight_kernels = N
        cna.weight_bytes_per_kernel = K_eff_al32 * elem_size
        cna.weight_bytes = cna.weight_bytes_per_kernel * N

    # Strides (for spatial convolution)
    cna.conv_x_stride = stride
    cna.conv_y_stride = stride

    # Padding
    if conv_mode == 3:
        # Mode 3: virtual 3×3 padding (PAD_CON0 = 0x11)
        cna.pad_left = 1
        cna.pad_top = 1
        cna.pad_right = 0
        cna.pad_bottom = 0
    else:
        cna.pad_left = pad_left
        cna.pad_top = pad_top
        cna.pad_right = pad_right
        cna.pad_bottom = pad_bottom

    # feature_grains: controls CNA processing iterations
    if conv_mode == 3:
        # Mode 3 (CHANNEL_EXT): feature_grains = N - 1 (iterate over output channels)
        cna.feature_grains = N - 1
    else:
        # Mode 0: feature_grains = Mp + 1 (spatial positions)
        if Mp + 1 > 1023:
            raise ValueError(
                f"Mode 0: M_padded={Mp}, feature_grains={Mp+1} exceeds 10-bit max (1023). "
                f"Need spatial tiling for H_out={H_out}×W_out={W_out}."
            )
        cna.feature_grains = Mp + 1

    # CBUF bank allocation
    if conv_mode == 3:
        # Mode 3: single kernel pass (kernel_groups=0), virtual 3×3 weight
        wt_bytes = cna.weight_bytes_per_kernel  # C * elem_size * 9
        wt_banks = max(1, (wt_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE)
        data_banks = NPU_CBUF_BANKS - wt_banks
        cna.weight_bank = wt_banks
        cna.data_bank = data_banks
        cna.kernel_groups = 0  # single pass
    else:
        # Mode 0: use K_eff_al32 to match packed weight layout
        fd_bytes = Mp * K_eff_al32 * elem_size
        fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
        if fd_banks > NPU_CBUF_BANKS - 1:
            raise ValueError(
                f"Mode 0: feature data needs {fd_banks} banks, max is {NPU_CBUF_BANKS - 1}"
            )
        if cna.weight_bytes_per_kernel > NPU_CBUF_BANK_SIZE:
            raise ValueError("Mode 0: weight bytes per kernel exceeds one CBUF bank")
        weight_banks = NPU_CBUF_BANKS - fd_banks

        cna.weight_bank = weight_banks
        cna.data_bank = fd_banks

        # kernel_groups: how many weight passes for N
        weight_capacity = weight_banks * NPU_CBUF_BANK_SIZE
        kernels_per_group = weight_capacity // cna.weight_bytes_per_kernel
        if kernels_per_group == 0:
            raise ValueError("Mode 0: zero kernels per group — N too large for CBUF")
        num_groups = (N + kernels_per_group - 1) // kernels_per_group
        cna.kernel_groups = num_groups - 1

        # Multi-pass double-buffering constraint
        if num_groups > 1:
            if 32 * K_eff_al32 + NPU_CBUF_BANK_SIZE / 2 > weight_banks * NPU_CBUF_BANK_SIZE:
                raise ValueError("Mode 0: multi-pass double-buffering constraint violated")

    # data_entries: CBUF data slices — also determines the im2col row stride.
    # The CNA's im2col computes row_stride = data_entries * C2 elements.
    # For spatial conv (kH>1 or kW>1), data_entries must equal W so that
    # row_stride = W * C2, matching the [C/C2, H, W, C2] feature layout.
    # For mode 3 (CHANNEL_EXT), data_entries = W * (C/32) — channel-extended spatial.
    # For mode 0 1×1 PW, use K_eff_al32 / c2_divisor (same as matmul).
    if conv_mode == 3:
        cna.data_entries = W * (C // 32)
    elif kH > 1 or kW > 1:
        cna.data_entries = W
    else:
        cna.data_entries = (K_eff_al32 + pc.c2_divisor - 1) // pc.c2_divisor
    cna.data_sign = 1
    cna.cvt_type = 1
    cna.cvt_bypass = 1
    cna.cvt_scale0 = 1
    cna.cvt_scale1 = 1
    cna.cvt_scale2 = 1
    cna.cvt_scale3 = 1
    cna.fc_skip_en = 0

    # Input DMA address (offset for M-tiling)
    cna.feature_base_addr = input_dma + m_offset * C2 * elem_size

    # DMA burst lengths
    cna.weight_burst_len = 0xF
    cna.data_burst_len = 0xF

    # DMA strides for spatial [C/8, H, W, 8] layout
    # line_stride: between consecutive rows (in register units = bytes / 4)
    # For spatial: one row = W pixels × C2 channels × elem_size bytes
    cna.line_stride = W * 4  # W * C2 * elem_size / 4 = W * 8 * 2 / 4 = W * 4
    # surf_stride: between channel surfaces
    surf = cna.line_stride * (H // 4 - 1)
    if surf < 0:
        surf += 1
    cna.surf_stride = surf

    # DMA dimensions (match datain dimensions)
    cna.dma_width = W
    cna.dma_height = H_in_eff
    cna.dma_channel = C_aligned

    # Weight address (decompress channel used as weight DMA)
    if conv_mode == 3:
        # Mode 3 multi-task: offset to this output channel's virtual 3×3 weights
        cna.decompress_addr0 = weights_dma + mode3_n_idx * C * elem_size * 9
    else:
        cna.decompress_addr0 = weights_dma

    # ---- CORE Descriptor ----
    core = CoreDesc()
    core.proc_precision = pc.cna_precision
    if conv_mode == 3:
        core.qd_en = 0  # Mode 3: quantize-disable off (FP32 DPU pipeline)
        core.dataout_channel = C - 1  # Channel dim = input channels, not output
    else:
        core.qd_en = pc.core_qd_en
        core.dataout_channel = N_aligned - 1
    core.dataout_height = H_out_eff - 1
    core.dataout_width = W_out - 1

    # ---- DPU Descriptor ----
    dpu = DpuDesc()
    dpu.burst_len = 0xF
    dpu.conv_mode = conv_mode  # 0=standard, 3=CHANNEL_EXT
    dpu.output_mode = 2
    # Mode 0 always outputs FP16 (DPU converts fp32 accumulation to fp16)
    dpu.out_precision = PREC_FLOAT16
    dpu.in_precision = pc.cna_precision
    dpu.proc_precision = pc.cna_precision
    dpu.fp32tofp16_en = 1

    # Output DMA address (offset for M-tiling)
    dpu.dst_base_addr = output_dma + m_offset * C2 * elem_size
    # surf_stride uses FULL M so output N-groups are spaced correctly in shared buffer
    dpu.dst_surf_stride = M_padded_full

    # DPU data cube dimensions (0-based, use tile height)
    dpu.width = W_out - 1
    dpu.height = H_out_eff - 1

    if conv_mode == 3:
        # Mode 3: channel dim = C (input channels), FP32 pipeline, half surface stride
        dpu.channel = C - 1
        dpu.size_e_2 = 3  # FP32: element_size - 1 = 4 - 1 = 3
        dpu.size_e_1 = 3
        dpu.size_e_0 = 3
        dpu.surf_add = M_padded_full  # Half stride (FP32→FP16 internal)
        dpu.channel_wdma = C - 1
    else:
        # Mode 0: channel dim = N, FP16 output
        dpu.channel = N_aligned - 1
        dpu.size_e_2 = 1  # FP16: elem_size - 1 = 2 - 1 = 1
        dpu.size_e_1 = 1
        dpu.size_e_0 = 1
        dpu.surf_add = M_padded_full * 2  # FP16 surface stride
        dpu.channel_wdma = core.dataout_channel

    dpu.out_cvt_scale = 1

    # WDMA dimensions (use tile height)
    dpu.width_wdma = core.dataout_width
    dpu.height_wdma = core.dataout_height

    # ---- Activation via BN stage ----
    if conv_mode == 3:
        # Mode 3: BN always active with Clip(0,6) for FP32→FP16 conversion
        dpu.bn_bypass = 0
        dpu.bn_relu_bypass = 0
        dpu.bn_relux_compare_en = 1  # bit 7: clip mode (not simple ReLU)
        dpu.bn_mul_bypass = 1
        dpu.bn_alu_bypass = 1
        dpu.bn_relux_cmp = 0x40c00000  # float32(6.0)
    elif relu or clip_max > 0:
        # Mode 0: BN stage handles ReLU and Clip(0,6)
        dpu.bn_bypass = 0
        dpu.bn_relu_bypass = 0
        dpu.bn_mul_bypass = 1
        dpu.bn_alu_bypass = 1
        # BN_RELUX_CMP: float32 bit pattern for clip max value
        # 0x40C00000 = float32(6.0) for Clip(0,6)
        if clip_max > 0:
            dpu.bn_relux_compare_en = 1  # clip mode
            dpu.bn_relux_cmp = _struct.unpack('<I', _struct.pack('<f', clip_max))[0]
    else:
        dpu.bn_bypass = 1
        dpu.bn_relu_bypass = 1
        dpu.bn_mul_bypass = 1
        dpu.bn_alu_bypass = 1

    # BS stage: ALU performs per-channel bias addition when bias is present
    if has_bias:
        dpu.bs_bypass = 0
        dpu.bs_alu_bypass = 0      # ALU does bias addition
        dpu.bs_mul_bypass = 1      # MUL bypassed
        dpu.bs_relu_bypass = 1     # ReLU not in BS stage
        # Keep FP16 element size (size_e=1) for conv_mode=0 BS pipeline
        # (size_e already set to 1 at line 635; no override needed)
    else:
        dpu.bs_bypass = 1
        dpu.bs_alu_bypass = 1
        dpu.bs_mul_bypass = 1
        dpu.bs_relu_bypass = 1

    # EW stage: fused residual addition
    if has_residual:
        dpu.ew_cfg_override = 0x108202C0  # Same as standalone EW add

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
    """
    # ---- CNA preamble (ops[0..3]) ----
    v = ((cna.weight_bank & 0xF) << 4) | (cna.data_bank & 0xF)
    ops[0] = npuop(OP_REG_CNA, v, CNA_CBUF_CON0)
    ops[1] = npuop(OP_REG_CNA, 0, CNA_DCOMP_REGNUM)
    ops[2] = npuop(OP_REG_CNA, 0, CNA_DCOMP_CTRL)
    v = ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xF)
    ops[3] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

    # ---- DPU pointer (ops[4]) ----
    ops[4] = npuop(OP_REG_DPU, dpu.s_pointer, DPU_S_POINTER)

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

    v = (((cna.cvt_truncate & 0x3F) << 4)
         | ((cna.data_sign & 0x1) << 3)
         | ((cna.cvt_type & 0x1) << 1)
         | (cna.cvt_bypass & 0x1))
    ops[17] = npuop(OP_REG_CNA, v, CNA_CVT_CON0)

    ops[18] = npuop(OP_REG_CNA, ((cna.cvt_scale0 & 0xFFFF) << 16) | (cna.cvt_offset0 & 0xFFFF), CNA_CVT_CON1)
    ops[19] = npuop(OP_REG_CNA, ((cna.cvt_scale1 & 0xFFFF) << 16) | (cna.cvt_offset1 & 0xFFFF), CNA_CVT_CON2)
    ops[20] = npuop(OP_REG_CNA, ((cna.cvt_scale2 & 0xFFFF) << 16) | (cna.cvt_offset2 & 0xFFFF), CNA_CVT_CON3)
    ops[21] = npuop(OP_REG_CNA, ((cna.cvt_scale3 & 0xFFFF) << 16) | (cna.cvt_offset3 & 0xFFFF), CNA_CVT_CON4)

    ops[22] = npuop(OP_REG_CNA, cna.fc_skip_en & 0x1, CNA_FC_CON0)
    ops[23] = npuop(OP_REG_CNA, cna.data_offset & 0x1FFFF, CNA_FC_CON1)

    v = ((cna.pad_left & 0xF) << 4) | (cna.pad_top & 0xF)
    ops[24] = npuop(OP_REG_CNA, v, CNA_PAD_CON0)

    ops[25] = npuop(OP_REG_CNA, cna.feature_base_addr & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)
    ops[26] = npuop(OP_REG_CNA, cna.weight_offset & 0x1FFFF, CNA_FC_CON2)

    v = ((cna.weight_burst_len & 0xF) << 16) | (cna.data_burst_len & 0xF)
    ops[27] = npuop(OP_REG_CNA, v, CNA_DMA_CON0)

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
    v = ((core.clip_round_type & 0x1) << 6) | (core.clip_truncate & 0x1F)
    ops[56] = npuop(OP_REG_CORE, v, CORE_CLIP_TRUNCATE)
    ops[57] = npuop(OP_REG_CORE, 0, CORE_3030)

    # ---- DPU configuration (ops[58..107]) ----
    v = ((dpu.burst_len & 0xF) << 5) | ((dpu.conv_mode & 0x3) << 3) | ((dpu.output_mode & 0x3) << 1) | (dpu.flying_mode & 0x1)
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

    v = ((dpu.size_e_2 & 0x7) << 8) | ((dpu.size_e_1 & 0x7) << 5) | ((dpu.size_e_0 & 0x7) << 2) | ((dpu.od_bypass & 0x1) << 1)
    ops[71] = npuop(OP_REG_DPU, v, DPU_BS_OW_CFG)
    ops[72] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP)

    ops[73] = npuop(OP_REG_DPU, dpu.channel_wdma & 0x1FFF, DPU_WDMA_SIZE_0)

    v = ((dpu.height_wdma & 0x1FFF) << 16) | (dpu.width_wdma & 0x1FFF)
    ops[74] = npuop(OP_REG_DPU, v, DPU_WDMA_SIZE_1)

    # BN (Batch Norm) — bypassed unless clip/relu activation is fused
    v = (
        ((dpu.bn_relux_compare_en & 0x1) << 7)  # bit 7: relux compare enable (clip mode)
        | ((dpu.bn_relu_bypass & 0x1) << 6)
        | ((dpu.bn_mul_bypass & 0x1) << 4)
        | ((dpu.bn_alu_bypass & 0x1) << 1)
        | (dpu.bn_bypass & 0x1)
    )
    if dpu.bn_dw_mode:
        v |= 0x80  # bit 7: DW mode flag (same bit as relux_compare_en)
    if dpu.bn_per_channel:
        v |= 0x00020000  # bit 17: per-channel data from memory
    ops[75] = npuop(OP_REG_DPU, v, DPU_BN_CFG)
    ops[76] = npuop(OP_REG_DPU, dpu.bn_alu_cfg, DPU_BN_ALU_CFG)
    ops[77] = npuop(OP_REG_DPU, dpu.bn_mul_cfg, DPU_BN_MUL_CFG)
    ops[78] = npuop(OP_REG_DPU, dpu.bn_relux_cmp & 0xFFFFFFFF, DPU_BN_RELUX_CMP)

    # EW (Element-Wise) — bypassed unless ew_cfg_override is set (fused residual)
    if dpu.ew_cfg_override is not None:
        v = dpu.ew_cfg_override
    else:
        v = (
            ((dpu.ew_relu_bypass & 0x1) << 9) | ((dpu.ew_op_cvt_bypass & 0x1) << 8)
            | ((dpu.ew_lut_bypass & 0x1) << 7) | ((dpu.ew_op_bypass & 0x1) << 1)
            | (dpu.ew_bypass & 0x1)
        )
    ops[79] = npuop(OP_REG_DPU, v, DPU_EW_CFG)
    ops[80] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET)
    ops[81] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE)
    ops[82] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP)

    # Output conversion
    ops[83] = npuop(OP_REG_DPU, dpu.out_cvt_offset & 0xFFFFFFFF, DPU_OUT_CVT_OFFSET)
    v = ((dpu.fp32tofp16_en & 0x1) << 16) | (dpu.out_cvt_scale & 0xFFFF)
    ops[84] = npuop(OP_REG_DPU, v, DPU_OUT_CVT_SCALE)
    ops[85] = npuop(OP_REG_DPU, dpu.out_cvt_shift & 0xFFFF, DPU_OUT_CVT_SHIFT)

    # EW operand values (all zero)
    for i, reg in enumerate(range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4)):
        ops[86 + i] = npuop(OP_REG_DPU, 0, reg)

    ops[94] = npuop(OP_REG_DPU, (dpu.surf_add & 0xFFFFFFF) << 4, DPU_SURFACE_ADD)
    ops[95] = npuop(OP_REG_DPU, 0, DPU_40C4)

    # LUT configuration
    ops[96] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_CFG)
    ops[97] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_DATA)
    ops[98] = npuop(OP_REG_DPU, dpu.lut_cfg, DPU_LUT_CFG)
    ops[99] = npuop(OP_REG_DPU, dpu.lut_info, DPU_LUT_INFO)
    ops[100] = npuop(OP_REG_DPU, dpu.lut_le_start, DPU_LUT_LE_START)
    ops[101] = npuop(OP_REG_DPU, dpu.lut_le_end, DPU_LUT_LE_END)
    ops[102] = npuop(OP_REG_DPU, dpu.lut_lo_start, DPU_LUT_LO_START)
    ops[103] = npuop(OP_REG_DPU, dpu.lut_lo_end, DPU_LUT_LO_END)
    ops[104] = npuop(OP_REG_DPU, dpu.lut_le_slope_scale, DPU_LUT_LE_SLOPE_SCALE)
    ops[105] = npuop(OP_REG_DPU, dpu.lut_le_slope_shift, DPU_LUT_LE_SLOPE_SHIFT)
    ops[106] = npuop(OP_REG_DPU, dpu.lut_lo_slope_scale, DPU_LUT_LO_SLOPE_SCALE)
    ops[107] = npuop(OP_REG_DPU, dpu.lut_lo_slope_shift, DPU_LUT_LO_SLOPE_SHIFT)

    # ---- PC control tail (ops[108..111]) ----
    ops[108] = npuop(OP_NONE, 0, 0)
    ops[109] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS)
    ops[110] = npuop(OP_40, 0, 0)
    ops[111] = npuop(OP_ENABLE, PC_ENABLE_DPU | PC_ENABLE_CNA | PC_ENABLE, PC_OPERATION_ENABLE)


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
    lut_regs = [
        DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_DATA, DPU_LUT_CFG, DPU_LUT_INFO,
        DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
        DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
        DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
    ]
    for reg in lut_regs:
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
    ops[i] = npuop(OP_NONE, 0, 0); i += 1
    ops[i] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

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
    N_aligned = ((N + 15) // 16) * 16
    M_padded = pad_m(M)

    # Decoded formulas (verified against 5 RKNN traces)
    conv_con2 = 0x200 | (math.ceil(kH / stride) << 4)
    conv_con3 = 9 * stride
    data_size0 = (H_in << 16) | (H_in - stride + 1 if stride > 1 else H_in)
    cbuf_con1 = W_in * (W_in - stride + 1)

    # CNA registers
    ops[0] = npuop(OP_REG_CNA, 0x000000b1, 0x1040)           # CBUF_CON0
    ops[1] = npuop(OP_REG_CNA, 0x00000000, 0x1104)           # DCOMP_REGNUM
    ops[2] = npuop(OP_REG_CNA, 0x00000000, 0x1100)           # DCOMP_CTRL
    ops[3] = npuop(OP_REG_CNA, 0x6000a120, 0x100c)           # CONV_CON1 (constant for C_aligned=32)
    ops[4] = npuop(OP_REG_DPU, 0x0000000e, 0x4004)           # DPU S_POINTER
    ops[5] = npuop(OP_REG_DPU_RDMA, 0x0000000e, 0x5004)      # DPU_RDMA S_POINTER
    ops[6] = npuop(OP_REG_CNA, 0x6000a120, 0x100c)           # CONV_CON1 repeat
    ops[7] = npuop(OP_REG_CNA, conv_con2, 0x1010)            # CONV_CON2
    ops[8] = npuop(OP_REG_CNA, conv_con3, 0x1014)            # CONV_CON3
    ops[9] = npuop(OP_REG_CNA, data_size0, 0x1020)           # DATA_SIZE0
    ops[10] = npuop(OP_REG_CNA, 0x00020008, 0x1024)          # DATA_SIZE1 (constant for C_aligned=32)
    ops[11] = npuop(OP_REG_CNA, H_out, 0x1028)               # DATA_SIZE2
    ops[12] = npuop(OP_REG_CNA, M, 0x102c)                   # DATA_SIZE3
    ops[13] = npuop(OP_REG_CNA, N * K // 2, 0x1030)          # WEIGHT_SIZE0
    ops[14] = npuop(OP_REG_CNA, K // 2, 0x1034)              # WEIGHT_SIZE1
    ops[15] = npuop(OP_REG_CNA, (kH << 24) | (kW << 16) | N, 0x1038)  # WEIGHT_SIZE2
    ops[16] = npuop(OP_REG_CNA, 0x000000b1, 0x1040)          # CBUF_CON0 repeat
    ops[17] = npuop(OP_REG_CNA, cbuf_con1, 0x1044)           # CBUF_CON1
    ops[18] = npuop(OP_REG_CNA, 0x0000000b, 0x104c)          # CVT_CON0
    ops[19] = npuop(OP_REG_CNA, 0x00010000, 0x1050)
    ops[20] = npuop(OP_REG_CNA, 0x00010000, 0x1054)
    ops[21] = npuop(OP_REG_CNA, 0x00010000, 0x1058)
    ops[22] = npuop(OP_REG_CNA, 0x00010000, 0x105c)
    ops[23] = npuop(OP_REG_CNA, 0x00000000, 0x1060)
    ops[24] = npuop(OP_REG_CNA, 0x00000000, 0x1064)
    ops[25] = npuop(OP_REG_CNA, 0x00000000, 0x1068)
    ops[26] = npuop(OP_REG_CNA, input_dma & 0xFFFFFFFF, 0x1070)   # FEATURE_DATA_ADDR
    ops[27] = npuop(OP_REG_CNA, 0x00000000, 0x1074)
    ops[28] = npuop(OP_REG_CNA, 0x000f000f, 0x1078)
    ops[29] = npuop(OP_REG_CNA, 0x00000020, 0x107c)
    ops[30] = npuop(OP_REG_CNA, 0x000003e0, 0x1080)
    ops[31] = npuop(OP_REG_CNA, data_size0, 0x1084)          # mirrors DATA_SIZE0
    ops[32] = npuop(OP_REG_CNA, 0x00000008, 0x1088)
    ops[33] = npuop(OP_REG_CNA, 0x00000000, 0x1100)          # DCOMP_CTRL repeat
    ops[34] = npuop(OP_REG_CNA, 0x00000000, 0x1104)          # DCOMP_REGNUM repeat
    ops[35] = npuop(OP_REG_CNA, weights_dma & 0xFFFFFFFF, 0x1110)  # WEIGHT_ADDR
    for i in range(36, 52):
        ops[i] = npuop(OP_REG_CNA, 0x00000000, 0x1140 + (i - 36) * 4)
    ops[52] = npuop(OP_REG_CNA, 0x00000000, 0x1180)
    ops[53] = npuop(OP_REG_CNA, 0x00000000, 0x1184)

    # CORE registers
    ops[54] = npuop(OP_REG_CORE, 0x00000200, 0x3010)
    ops[55] = npuop(OP_REG_CORE, ((H_out - 1) << 16) | (H_out - 1), 0x3014)
    ops[56] = npuop(OP_REG_CORE, N_aligned - 1, 0x3018)
    ops[57] = npuop(OP_REG_CORE, 0x00000000, 0x301c)
    ops[58] = npuop(OP_REG_CORE, 0x00000000, 0x3030)

    # DPU registers
    ops[59] = npuop(OP_REG_DPU, 0x000001e4, 0x400c)
    ops[60] = npuop(OP_REG_DPU, 0x48000002, 0x4010)
    ops[61] = npuop(OP_REG_DPU, 0x00000000, 0x4014)
    ops[62] = npuop(OP_REG_DPU, output_dma & 0xFFFFFFFF, 0x4020)  # DPU_DST_BASE_ADD
    ops[63] = npuop(OP_REG_DPU, M_padded * 16, 0x4024)       # DPU output stride
    ops[64] = npuop(OP_REG_DPU, W_out - 1, 0x4030)           # COL_O_THD
    ops[65] = npuop(OP_REG_DPU, H_out - 1, 0x4034)           # ROW_O_THD
    ops[66] = npuop(OP_REG_DPU, 0x00000000, 0x4038)
    ops[67] = npuop(OP_REG_DPU, ((N - 1) << 16) | (N_aligned - 1), 0x403c)

    # BS config — ReLU fusion
    if relu:
        ops[68] = npuop(OP_REG_DPU, 0x00020110, 0x4040)     # BS active, ReLU enabled
    else:
        ops[68] = npuop(OP_REG_DPU, 0x00020150, 0x4040)     # BS bypassed

    ops[69] = npuop(OP_REG_DPU, 0x00000000, 0x4044)
    ops[70] = npuop(OP_REG_DPU, 0x00000000, 0x4048)
    ops[71] = npuop(OP_REG_DPU, 0x00000000, 0x404c)
    ops[72] = npuop(OP_REG_DPU, 0x00000126, 0x4050)
    ops[73] = npuop(OP_REG_DPU, 0x00000000, 0x4054)
    ops[74] = npuop(OP_REG_DPU, N_aligned - 1, 0x4058)
    ops[75] = npuop(OP_REG_DPU, ((H_out - 1) << 16) | (H_out - 1), 0x405c)
    ops[76] = npuop(OP_REG_DPU, 0x00000053, 0x4060)
    ops[77] = npuop(OP_REG_DPU, 0x00000000, 0x4064)
    ops[78] = npuop(OP_REG_DPU, 0x00000000, 0x4068)
    ops[79] = npuop(OP_REG_DPU, 0x00000000, 0x406c)
    ops[80] = npuop(OP_REG_DPU, 0x00000383, 0x4070)
    ops[81] = npuop(OP_REG_DPU, 0x00000000, 0x4074)
    ops[82] = npuop(OP_REG_DPU, 0x00000001, 0x4078)
    ops[83] = npuop(OP_REG_DPU, 0x00000000, 0x407c)
    ops[84] = npuop(OP_REG_DPU, 0x00000000, 0x4080)
    ops[85] = npuop(OP_REG_DPU, 0x00010001, 0x4084)          # fp32tofp16_en=1, scale=1
    ops[86] = npuop(OP_REG_DPU, 0x00000000, 0x4088)
    ops[87] = npuop(OP_REG_DPU, 0x00000000, 0x4090)
    ops[88] = npuop(OP_REG_DPU, 0x00000000, 0x4094)
    ops[89] = npuop(OP_REG_DPU, 0x00000000, 0x4098)
    ops[90] = npuop(OP_REG_DPU, 0x00000000, 0x409c)
    ops[91] = npuop(OP_REG_DPU, 0x00000000, 0x40a0)
    ops[92] = npuop(OP_REG_DPU, 0x00000000, 0x40a4)
    ops[93] = npuop(OP_REG_DPU, 0x00000000, 0x40a8)
    ops[94] = npuop(OP_REG_DPU, 0x00000000, 0x40ac)
    ops[95] = npuop(OP_REG_DPU, M_padded * 32, 0x40c0)      # C_aligned=32
    ops[96] = npuop(OP_REG_DPU, 0x00000000, 0x40c4)
    ops[97] = npuop(OP_REG_DPU, 0x00000000, 0x4100)
    ops[98] = npuop(OP_REG_DPU, 0x00000000, 0x4104)
    ops[99] = npuop(OP_REG_DPU, 0x00000000, 0x4108)
    ops[100] = npuop(OP_REG_DPU, 0x00000000, 0x410c)
    ops[101] = npuop(OP_REG_DPU, 0x00000000, 0x4110)
    ops[102] = npuop(OP_REG_DPU, 0x00000000, 0x4114)
    ops[103] = npuop(OP_REG_DPU, 0x00000000, 0x4118)
    ops[104] = npuop(OP_REG_DPU, 0x00000000, 0x411c)
    ops[105] = npuop(OP_REG_DPU, 0x00000000, 0x4120)
    ops[106] = npuop(OP_REG_DPU, 0x00000000, 0x4124)
    ops[107] = npuop(OP_REG_DPU, 0x00000000, 0x4128)
    ops[108] = npuop(OP_REG_DPU, 0x00000000, 0x412c)

    # DPU_RDMA registers
    ops[109] = npuop(OP_REG_DPU_RDMA, W_out - 1, 0x500c)
    ops[110] = npuop(OP_REG_DPU_RDMA, H_out - 1, 0x5010)
    ops[111] = npuop(OP_REG_DPU_RDMA, N_aligned - 1, 0x5014)
    ops[112] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x5018)
    ops[113] = npuop(OP_REG_DPU_RDMA, 0x00000002, 0x501c)
    _rdma = (rdma_dma if rdma_dma is not None else output_dma) & 0xFFFFFFFF
    ops[114] = npuop(OP_REG_DPU_RDMA, _rdma, 0x5020)
    ops[115] = npuop(OP_REG_DPU_RDMA, M_padded * 16, 0x5028)    # line stride
    ops[116] = npuop(OP_REG_DPU_RDMA, M_padded * 16, 0x502c)    # surf stride
    ops[117] = npuop(OP_REG_DPU_RDMA, 0x00000001, 0x5034)
    ops[118] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x5038)
    ops[119] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x5040)
    ops[120] = npuop(OP_REG_DPU_RDMA, 0x00017850, 0x5044)
    ops[121] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x5048)
    ops[122] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x504c)
    ops[123] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x5064)
    ops[124] = npuop(OP_REG_DPU_RDMA, 0x01010101, 0x5068)
    ops[125] = npuop(OP_REG_DPU_RDMA, 0x00000000, 0x506c)

    # PC control tail
    ops[126] = npuop(OP_NONE, 0x00000000, 0x0000)
    ops[127] = npuop(OP_REG_PC, 0x00000000, 0x0014)          # PC_REGISTER_AMOUNTS
    ops[128] = npuop(OP_40, 0x00000000, 0x0000)
    ops[129] = npuop(OP_ENABLE, TASK_ENABLE_MASK_MODE6, PC_OPERATION_ENABLE)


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
            # Generate 112-regcmd template first
            temp_ops = np.zeros(REGCMD_COUNT, dtype=np.uint64)
            gen_cna_dpu_regcmds(temp_ops, cna, core, dpu)

            # Build 130-regcmd array: insert DPU_RDMA S_POINTER at [5] (before DPU
            # registers configure BS pipeline), then 17 DPU_RDMA + 4 PC tail.
            # Layout: [0..4] preamble, [5] RDMA S_PTR, [6..108] CNA/CORE/DPU,
            # [109..125] RDMA block, [126..129] PC tail.
            ops = np.zeros(REGCMD_COUNT_MODE6, dtype=np.uint64)
            ops[0:5] = temp_ops[0:5]      # CNA preamble + DPU S_POINTER
            ops[5] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER)  # init RDMA block
            ops[6:109] = temp_ops[5:108]   # remaining CNA + CORE + DPU (103 regs)

            # Apply EW_CFG override at ops[80] (position 79+1 due to RDMA S_PTR insertion)
            if has_residual and dpu.ew_cfg_override is not None:
                ops[80] = npuop(OP_REG_DPU, dpu.ew_cfg_override, DPU_EW_CFG)

            # DPU_RDMA block at [109..125]
            H_out_eff = task.H_tile_out if task.is_mtile and task.H_tile_out else task.H_out
            W_out = task.W_out
            N_aligned = ((task.N + 15) // 16) * 16
            H_out = task.H_out
            Mp = pad_m(H_out * W_out)
            ew_surf_stride = Mp * 16  # 8 channels × 2 bytes per FP16 surface atom

            gen_bias_rdma_block(ops, 109, W_out, H_out_eff, N_aligned,
                                bias_dma=bias_dma, has_bias=has_bias,
                                has_residual=has_residual,
                                residual_dma=residual_dma,
                                ew_surf_stride=ew_surf_stride,
                                conv_mode=task.conv_mode)

            # PC tail at [126..129]
            ops[126] = npuop(OP_NONE, 0, 0)
            ops[127] = npuop(OP_REG_PC, 0, PC_REGISTER_AMOUNTS)
            ops[128] = npuop(OP_40, 0, 0)
            ops[129] = npuop(OP_ENABLE, TASK_ENABLE_MASK_MODE6, PC_OPERATION_ENABLE)

            regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_MODE6)

            return Task(
                regcmds=regcmds,
                enable_mask=TASK_ENABLE_MASK_MODE6,
                int_mask=TASK_INT_MASK_MODE6,
                int_clear=TASK_INT_CLEAR_MODE6,
            )
        else:
            # No bias or residual: existing 112-regcmd path
            ops = np.zeros(REGCMD_COUNT, dtype=np.uint64)
            gen_cna_dpu_regcmds(ops, cna, core, dpu)

            regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT)

            return Task(
                regcmds=regcmds,
                enable_mask=TASK_ENABLE_MASK,
                int_mask=TASK_INT_MASK,
                int_clear=TASK_INT_CLEAR,
            )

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
        K_aligned = ((task.K + 31) // 32) * 32  # align_up(K, 32)
        N_aligned = ((N_actual + 15) // 16) * 16  # align_up(N, 16)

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

        # Generate register commands into numpy array
        ops = np.zeros(REGCMD_COUNT, dtype=np.uint64)
        gen_cna_dpu_regcmds(ops, cna, core, dpu)

        regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT)

        return Task(
            regcmds=regcmds,
            enable_mask=TASK_ENABLE_MASK,
            int_mask=TASK_INT_MASK,
            int_clear=TASK_INT_CLEAR,
        )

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
        H_aligned = ((H + 7) // 8) * 8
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
        ops = np.zeros(REGCMD_COUNT_EW, dtype=np.uint64)
        gen_ew_op(ops, op_type, cube_w, cube_h, cube_c,
                  src_a_dma, src_b_dma, dst_dma, surf_stride)

        regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_EW)

        return Task(
            regcmds=regcmds,
            enable_mask=TASK_EW_ENABLE_MASK,
            int_mask=TASK_EW_INT_MASK,
            int_clear=TASK_EW_INT_CLEAR,
        )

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
        ops = np.zeros(REGCMD_COUNT_MODE6, dtype=np.uint64)
        gen_conv_fp16_mode6(
            ops,
            M=M,
            K=K_eff,
            N=task.N,
            input_dma=input_dma,
            weights_dma=weights_dma,
            output_dma=output_dma,
            kH=task.kH,
            kW=task.kW,
            stride=task.stride,
            H_out=task.H_out,
            W_out=task.W_out,
            H_in=task.H,
            W_in=task.W,
            relu=task.relu,
        )

        regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_MODE6)

        return Task(
            regcmds=regcmds,
            enable_mask=TASK_ENABLE_MASK_MODE6,
            int_mask=TASK_INT_MASK_MODE6,
            int_clear=TASK_INT_CLEAR_MODE6,
        )
