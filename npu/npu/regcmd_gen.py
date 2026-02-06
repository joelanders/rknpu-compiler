# SPDX-License-Identifier: GPL-3.0-or-later
"""Real NPU register command generation ported from rknpu-py.

This module contains the actual register generation logic that was reverse-
engineered from the Rockchip NPU hardware. It replaces the placeholder
implementation in regcmd_gen.py.

Ported from: ~/code/rknpu-py/rknpu/regcmd.py
Original author: Jasbir Matharu <jasjnuk@gmail.com>
"""

import os
from dataclasses import dataclass
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .handles import TensorHandle


# =============================================================================
# Task Constants
# =============================================================================

REGCMD_COUNT = 112          # 64-bit register commands per CNA+DPU task
REGCFG_AMOUNT = 108         # data commands (kernel adds 4 extra)
TASK_ENABLE_MASK = 0x000D   # CNA + DPU + PC
TASK_INT_MASK = 0x0300      # DPU group 0+1
TASK_INT_CLEAR = 0x1FFFF    # clear all

# Hardware limits
NPU_MAX_N_PER_SUBMIT = 8192  # Max output channels (N) per single task
NPU_CBUF_BANK_SIZE = 32768   # 32 KB per CBUF bank
NPU_CBUF_BANKS = 12          # 12 banks per core
NPU_MAX_DPU_DIM = 8192       # 13-bit fields (0x1FFF): max dim-1
NPU_MAX_CNA_DIM = 2048       # 11-bit CNA datain height/width (0x7FF)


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


@dataclass
class CoreDesc:
    proc_precision: int = 0
    qd_en: int = 0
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
    bn_mul_bypass: int = 1
    bn_alu_bypass: int = 1
    bn_bypass: int = 1
    bn_mul_cfg: int = 0
    bn_alu_cfg: int = 0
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
    s_pointer: int = 0x0E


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
                            relu: bool, pc: PrecisionConfig):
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

    dpu.size_e_2 = pc.size_e
    dpu.size_e_1 = pc.size_e
    dpu.size_e_0 = pc.size_e
    dpu.width_wdma = core.dataout_width
    dpu.height_wdma = core.dataout_height
    dpu.channel_wdma = core.dataout_channel
    dpu.surf_add = dpu.dst_surf_stride * pc.surf_multiplier

    return cna, core, dpu


# =============================================================================
# Register Offsets (from hardware.py)
# =============================================================================

# PC registers
PC_OPERATION_ENABLE = 0x0008
PC_BASE_ADDRESS = 0x0010
PC_REGISTER_AMOUNTS = 0x0014

# CNA registers
CNA_CBUF_CON0 = 0x1040
CNA_DCOMP_REGNUM = 0x1104
CNA_DCOMP_CTRL = 0x1100
CNA_CONV_CON1 = 0x100C
CNA_CONV_CON2 = 0x1010
CNA_CONV_CON3 = 0x1014
CNA_DATA_SIZE0 = 0x1020
CNA_DATA_SIZE1 = 0x1024
CNA_DATA_SIZE2 = 0x1028
CNA_DATA_SIZE3 = 0x102C
CNA_WEIGHT_SIZE0 = 0x1030
CNA_WEIGHT_SIZE1 = 0x1034
CNA_WEIGHT_SIZE2 = 0x1038
CNA_CBUF_CON1 = 0x1044
CNA_CVT_CON0 = 0x104C
CNA_CVT_CON1 = 0x1050
CNA_CVT_CON2 = 0x1054
CNA_CVT_CON3 = 0x1058
CNA_CVT_CON4 = 0x105C
CNA_FC_CON0 = 0x1060
CNA_FC_CON1 = 0x1064
CNA_PAD_CON0 = 0x1068
CNA_FEATURE_DATA_ADDR = 0x1070
CNA_FC_CON2 = 0x1074
CNA_DMA_CON0 = 0x1078
CNA_DMA_CON1 = 0x107C
CNA_DMA_CON2 = 0x1080
CNA_FC_DATA_SIZE0 = 0x1084
CNA_FC_DATA_SIZE1 = 0x1088
CNA_DCOMP_ADDR0 = 0x1110
CNA_DCOMP_AMOUNT = 0x1140
CNA_DCOMP_AMOUNT15 = 0x117C
CNA_CVT_CON5 = 0x1180
CNA_PAD_CON1 = 0x1184

# CORE registers
CORE_MISC_CFG = 0x3010
CORE_DATAOUT_SIZE_0 = 0x3014
CORE_DATAOUT_SIZE_1 = 0x3018
CORE_CLIP_TRUNCATE = 0x301C
CORE_3030 = 0x3030

# DPU registers
DPU_S_POINTER = 0x4004
DPU_FEATURE_MODE_CFG = 0x400C
DPU_DATA_FORMAT = 0x4010
DPU_OFFSET_PEND = 0x4014
DPU_DST_BASE_ADD = 0x4020
DPU_DST_SURF_STRIDE = 0x4024
DPU_DATA_CUBE_WIDTH = 0x4030
DPU_DATA_CUBE_HEIGHT = 0x4034
DPU_DATA_CUBE_NOTCH = 0x4038
DPU_DATA_CUBE_CHANNEL = 0x403C
DPU_BS_CFG = 0x4040
DPU_BS_ALU_CFG = 0x4044
DPU_BS_MUL_CFG = 0x4048
DPU_BS_RELUX_CMP = 0x404C
DPU_BS_OW_CFG = 0x4050
DPU_BS_OW_OP = 0x4054
DPU_WDMA_SIZE_0 = 0x4058
DPU_WDMA_SIZE_1 = 0x405C
DPU_BN_CFG = 0x4060
DPU_BN_ALU_CFG = 0x4064
DPU_BN_MUL_CFG = 0x4068
DPU_BN_RELUX_CMP = 0x406C
DPU_EW_CFG = 0x4070
DPU_EW_CVT_OFFSET = 0x4074
DPU_EW_CVT_SCALE = 0x4078
DPU_EW_RELUX_CMP = 0x407C
DPU_OUT_CVT_OFFSET = 0x4080
DPU_OUT_CVT_SCALE = 0x4084
DPU_OUT_CVT_SHIFT = 0x4088
DPU_EW_OP_VALUE_0 = 0x4090
DPU_EW_OP_VALUE_7 = 0x40AC
DPU_SURFACE_ADD = 0x40C0
DPU_40C4 = 0x40C4
DPU_LUT_ACCESS_CFG = 0x4100
DPU_LUT_ACCESS_DATA = 0x4104
DPU_LUT_CFG = 0x4108
DPU_LUT_INFO = 0x410C
DPU_LUT_LE_START = 0x4110
DPU_LUT_LE_END = 0x4114
DPU_LUT_LO_START = 0x4118
DPU_LUT_LO_END = 0x411C
DPU_LUT_LE_SLOPE_SCALE = 0x4120
DPU_LUT_LE_SLOPE_SHIFT = 0x4124
DPU_LUT_LO_SLOPE_SCALE = 0x4128
DPU_LUT_LO_SLOPE_SHIFT = 0x412C

# DPU_RDMA registers (for elementwise operations)
DPU_RDMA_S_POINTER = 0x5004
DPU_RDMA_500C = 0x500C
DPU_RDMA_5010 = 0x5010
DPU_RDMA_5014 = 0x5014
DPU_RDMA_SRC_A_ADDR = 0x5018
DPU_RDMA_501C = 0x501C
DPU_RDMA_5020 = 0x5020
DPU_RDMA_5028 = 0x5028
DPU_RDMA_502C = 0x502C
DPU_RDMA_5034 = 0x5034
DPU_RDMA_EW_SRC_ADDR = 0x5038
DPU_RDMA_EW_SURF_STRIDE = 0x5040
DPU_RDMA_LINE_STRIDE = 0x5044
DPU_RDMA_SURF_STRIDE = 0x5048
DPU_RDMA_504C = 0x504C
DPU_RDMA_5064 = 0x5064
DPU_RDMA_BURST_CFG = 0x5068
DPU_RDMA_506C = 0x506C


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

    v = (((cna.datain_channel - 1) & 0xFFFF) << 16) | (cna.datain_channel & 0xFFFF)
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
    v = ((core.proc_precision & 0x7) << 8) | (core.qd_en & 0x1)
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

    # BS (Batch Scale) — configurable for ReLU fusion
    v = ((dpu.bs_relu_bypass & 0x1) << 6) | ((dpu.bs_mul_bypass & 0x1) << 4) | ((dpu.bs_alu_bypass & 0x1) << 1) | (dpu.bs_bypass & 0x1)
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

    # BN (Batch Norm) — bypassed unless LUT activation is fused
    if dpu.bn_bypass:
        v = ((dpu.bn_relu_bypass & 0x1) << 6) | ((dpu.bn_mul_bypass & 0x1) << 4) | ((dpu.bn_alu_bypass & 0x1) << 1) | (dpu.bn_bypass & 0x1)
    else:
        # Active BN: use full 32-bit config (includes bit 17 for per-channel flag)
        v = ((dpu.bn_relu_bypass & 0x1) << 6) | ((dpu.bn_mul_bypass & 0x1) << 4) | ((dpu.bn_alu_bypass & 0x1) << 1) | (dpu.bn_bypass & 0x1)
        v |= 0x00020000  # bit 17: per-channel data format flag
    ops[75] = npuop(OP_REG_DPU, v, DPU_BN_CFG)
    ops[76] = npuop(OP_REG_DPU, dpu.bn_alu_cfg, DPU_BN_ALU_CFG)
    ops[77] = npuop(OP_REG_DPU, dpu.bn_mul_cfg, DPU_BN_MUL_CFG)
    ops[78] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP)

    # EW (Element-Wise) — all bypassed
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

# EW constants from hardware.py
REGCMD_COUNT_EW = 73
REGCFG_AMOUNT_EW = 69
TASK_EW_ENABLE_MASK = 0x0018
TASK_EW_INT_MASK = 0x0300
TASK_EW_INT_CLEAR = 0x1FFFF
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
# RegCmdGenerator
# =============================================================================

from dataclasses import dataclass
from .abstract import AbstractMatmulTask, AbstractElementwiseTask
from ..hardware import RegCmd, Task, pack_regcmds


@dataclass
class RegCmdGenerator:
    """Generate RegCmds for AbstractTasks using real NPU register format.

    This is the correct implementation ported from rknpu-py.
    """
    base_addr: int = 0x10000000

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
            task.relu, pc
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

        # Convert numpy array to list of RegCmd objects
        regcmds = []
        for i in range(REGCMD_COUNT):
            # Decode: [op:16][value:32][reg:16]
            op_val = int(ops[i])  # Convert numpy uint64 to Python int
            op = (op_val >> 48) & 0xFFFF
            value = (op_val >> 16) & 0xFFFFFFFF
            reg = op_val & 0xFFFF

            # Map op code to BlockType
            from ..hardware import BlockType
            if op == OP_REG_CNA:
                block = BlockType.CNA
            elif op == OP_REG_CORE:
                block = BlockType.CORE
            elif op == OP_REG_DPU:
                block = BlockType.DPU
            elif op == OP_REG_PC:
                block = BlockType.PC
            elif op == OP_NONE or op == OP_40 or op == OP_ENABLE:
                # Special opcodes - use the raw opcode value directly (not BlockType)
                # This preserves the full opcode in the encoded output
                block = op  # Use raw int, not BlockType enum
            else:
                block = BlockType(op & 0xFF00)  # Extract block ID

            regcmds.append(RegCmd(block, value, reg))

        # Create Task
        hw_task = Task(
            regcmds=regcmds,
            enable_mask=TASK_ENABLE_MASK,
            int_mask=TASK_INT_MASK,
            int_clear=TASK_INT_CLEAR,
        )

        return hw_task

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
        from ..hardware import NPU_MAX_DPU_DIM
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

        # Convert numpy array to list of RegCmd objects
        regcmds = []
        for i in range(REGCMD_COUNT_EW):
            op_val = int(ops[i])
            op = (op_val >> 48) & 0xFFFF
            value = (op_val >> 16) & 0xFFFFFFFF
            reg = op_val & 0xFFFF

            from ..hardware import BlockType
            if op == OP_REG_DPU:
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

        # Create Task
        hw_task = Task(
            regcmds=regcmds,
            enable_mask=TASK_EW_ENABLE_MASK,
            int_mask=TASK_EW_INT_MASK,
            int_clear=TASK_EW_INT_CLEAR,
        )

        return hw_task
