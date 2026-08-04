# SPDX-License-Identifier: GPL-3.0-or-later
"""NPU register command generation — task orchestration layer.

This module is the entry point for NPU register command generation.
Implementation details are in _cna_regcfg.py (field computation)
and _dpu_regcfg.py (register encoding).
"""

from dataclasses import dataclass
import numpy as np
from typing import TYPE_CHECKING

# --- Re-exports (keeps all external imports working) ---
from ._cna_regcfg import (                            # noqa: F401
    PrecisionConfig, PREC_FP16_CFG, PREC_I8_CFG, PREC_BF16_CFG, PREC_INT16_CFG,
    CnaDesc, CoreDesc, DpuDesc,
    fill_matmul_descriptors, fill_conv_mode0_descriptors,
    PREC_INT8, PREC_INT16, PREC_FLOAT16, PREC_BFLOAT16, PREC_INT32, PREC_FLOAT32,
    DIRECT_CONV,
)
from ._dpu_regcfg import (                            # noqa: F401
    npuop, gen_cna_dpu_regcmds, gen_ew_op, gen_conv_fp16_mode6, gen_bias_rdma_block,
    BLOCK_PC, BLOCK_CNA, BLOCK_CORE, BLOCK_DPU, BLOCK_DPU_RDMA,
    OP_01, OP_40, OP_ENABLE, OP_NONE,
    OP_REG_CNA, OP_REG_CORE, OP_REG_DPU, OP_REG_DPU_RDMA, OP_REG_PC,
    PC_ENABLE, PC_ENABLE_CNA, PC_ENABLE_DPU,
    _write_pc_tail, _LUT_REGS,
)

# --- Hardware imports used directly ---
from ..hardware import (
    REGCMD_COUNT, REGCFG_AMOUNT,
    TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR,
    REGCMD_COUNT_EW, TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR,
    REGCMD_COUNT_MODE6, TASK_ENABLE_MASK_MODE6, TASK_INT_MASK_MODE6, TASK_INT_CLEAR_MODE6,
    REGCMD_COUNT_PPU, TASK_PPU_ENABLE_MASK, TASK_PPU_INT_MASK, TASK_PPU_INT_CLEAR,
    NPU_MAX_N_PER_SUBMIT, NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS,
    NPU_MAX_DPU_DIM,
    PC_BASE_ADDRESS, PC_REGISTER_AMOUNTS, PC_OPERATION_ENABLE,
    CNA_CONV_CON2, CNA_WEIGHT_SIZE0, CNA_WEIGHT_SIZE2,
    CORE_DATAOUT_SIZE_1,
    DPU_DATA_CUBE_CHANNEL, DPU_WDMA_SIZE_0,
    DPU_RDMA_S_POINTER, DPU_RDMA_5014, DPU_EW_CFG,
    DPU_DST_BASE_ADD, DPU_RDMA_EW_SRC_ADDR,
    # LUT-related registers (for generate_lut_upload / generate_sigmoid)
    DPU_S_POINTER, DPU_FEATURE_MODE_CFG, DPU_DATA_FORMAT, DPU_OFFSET_PEND,
    DPU_DST_SURF_STRIDE, DPU_DATA_CUBE_WIDTH, DPU_DATA_CUBE_HEIGHT,
    DPU_DATA_CUBE_NOTCH,
    DPU_BS_CFG, DPU_BS_ALU_CFG, DPU_BS_MUL_CFG, DPU_BS_RELUX_CMP,
    DPU_BS_OW_CFG, DPU_BS_OW_OP, DPU_WDMA_SIZE_1,
    DPU_BN_CFG, DPU_BN_ALU_CFG, DPU_BN_MUL_CFG, DPU_BN_RELUX_CMP,
    DPU_EW_CVT_OFFSET, DPU_EW_CVT_SCALE, DPU_EW_RELUX_CMP,
    DPU_OUT_CVT_OFFSET, DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SHIFT,
    DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7,
    DPU_SURFACE_ADD, DPU_40C4,
    DPU_LUT_ACCESS_CFG, DPU_LUT_ACCESS_DATA,
    DPU_LUT_CFG, DPU_LUT_INFO,
    DPU_LUT_LE_START, DPU_LUT_LE_END, DPU_LUT_LO_START, DPU_LUT_LO_END,
    DPU_LUT_LE_SLOPE_SCALE, DPU_LUT_LE_SLOPE_SHIFT,
    DPU_LUT_LO_SLOPE_SCALE, DPU_LUT_LO_SLOPE_SHIFT,
    DPU_RDMA_500C, DPU_RDMA_5010,
    DPU_RDMA_SRC_A_ADDR, DPU_RDMA_501C, DPU_RDMA_5020,
    DPU_RDMA_5028, DPU_RDMA_502C, DPU_RDMA_5034,
    DPU_RDMA_EW_SURF_STRIDE, DPU_RDMA_LINE_STRIDE, DPU_RDMA_SURF_STRIDE,
    DPU_RDMA_504C, DPU_RDMA_5064, DPU_RDMA_BURST_CFG, DPU_RDMA_506C,
    BlockType, RegCmd, Task,
)

if TYPE_CHECKING:
    from .handles import TensorHandle

from .alignment import align_up, pad_m


# =============================================================================
# Task Construction
# =============================================================================

_TASK_MASKS = {
    'standard': (TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR),
    'mode6':    (TASK_ENABLE_MASK_MODE6, TASK_INT_MASK_MODE6, TASK_INT_CLEAR_MODE6),
    'ew':       (TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR),
    'ppu':      (TASK_PPU_ENABLE_MASK, TASK_PPU_INT_MASK, TASK_PPU_INT_CLEAR),
}


def _make_task(regcmds, mode='standard'):
    en, im, ic = _TASK_MASKS[mode]
    return Task(regcmds=regcmds, enable_mask=en, int_mask=im, int_clear=ic)


def _emit_task(n_cmds: int, kind: str, fill_fn) -> Task:
    """Allocate ops array, call fill_fn(ops), convert to Task."""
    ops = np.zeros(n_cmds, dtype=np.uint64)
    fill_fn(ops)
    return _make_task(_numpy_to_regcmds(ops, n_cmds), kind)


OP_REG_PPU = 0x4001       # PPU register write opcode
OP_REG_PPU_RDMA = 0x8001  # PPU_RDMA register write opcode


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
        elif op == OP_REG_PPU:
            block = BlockType.PPU
        elif op == OP_REG_PPU_RDMA:
            block = BlockType.PPU_RDMA
        elif op == OP_REG_PC:
            block = BlockType.PC
        elif op == OP_NONE or op == OP_40 or op == OP_ENABLE:
            block = op
        else:
            block = BlockType(op & 0xFF00)

        regcmds.append(RegCmd(block, value, reg))
    return regcmds


# =============================================================================
# Task Splitting (Ping-Pong Pipeline)
# =============================================================================
#
# Rockchip always generates 3 tasks per conv: two CNA+DPU tasks (ping/pong)
# plus a PPU post-processing task.  This matches the hardware's ping-pong
# pipeline where Task 0 computes full N, Task 1 computes N/2 (pong buffer),
# and PPU handles FP32→FP16 output conversion.

# N-split formula from hardware traces:
#   N1 = N // 2   when N % 32 == 0
#   N1 = N        when N % 32 != 0
_REGCMD_COUNT_TASK1 = 126  # 130 - 4 init regcmds


def _compute_n1(N: int) -> int:
    """Compute N for Task 1 (pong) based on N alignment."""
    if N % 32 == 0:
        return N // 2
    return N


def generate_ppu_task(scratch_dma: int = 0) -> Task:
    """Generate a no-op PPU task (26 data regcmds + 4 PC tail).

    The PPU task exists to satisfy the hardware's 3-task ping-pong pipeline
    requirement.  Both CNA+DPU tasks (Task 0 and Task 1) write directly to
    the final output buffer; the PPU reads from and writes to scratch memory
    (typically within the weight buffer) and has no effect on results.

    Parameters
    ----------
    scratch_dma : int
        DMA address of scratch memory for PPU src/dst.  PPU_DST is placed
        at scratch_dma, PPU_RDMA_SRC at scratch_dma + 0x400.
    """
    PPU = BlockType.PPU
    PPU_RDMA = BlockType.PPU_RDMA
    PC = BlockType.PC

    ppu_dst = scratch_dma & 0xFFFFFFFF
    ppu_src = (scratch_dma + 0x400) & 0xFFFFFFFF

    data_cmds = [
        RegCmd(PPU,      0x0000000E, 0x6004),
        RegCmd(PPU_RDMA, 0x0000000E, 0x7004),
        RegCmd(PPU,      0x00000000, 0x600C),
        RegCmd(PPU,      0x00000000, 0x6010),
        RegCmd(PPU,      0x0000001F, 0x6014),
        RegCmd(PPU,      0x00000000, 0x6018),
        RegCmd(PPU,      0x00000000, 0x601C),
        RegCmd(PPU,      0x0000001F, 0x6020),
        RegCmd(PPU,      0x00000011, 0x6024),
        RegCmd(PPU,      0x00000000, 0x6034),
        RegCmd(PPU,      0x00000000, 0x6038),
        RegCmd(PPU,      0x00000000, 0x603C),
        RegCmd(PPU,      0x00000000, 0x6040),
        RegCmd(PPU,      0x00000000, 0x6044),
        RegCmd(PPU,      0x00000000, 0x6048),
        RegCmd(PPU,      ppu_dst,    0x6070),
        RegCmd(PPU,      0x00000010, 0x607C),
        RegCmd(PPU,      0x00000010, 0x6084),
        RegCmd(PPU,      0x00000003, 0x60DC),
        RegCmd(PPU_RDMA, 0x00000000, 0x700C),
        RegCmd(PPU_RDMA, 0x00000000, 0x7010),
        RegCmd(PPU_RDMA, 0x0000001F, 0x7014),
        RegCmd(PPU_RDMA, ppu_src,    0x701C),
        RegCmd(PPU_RDMA, 0x00000010, 0x7024),
        RegCmd(PPU_RDMA, 0x00000010, 0x7028),
        RegCmd(PPU_RDMA, 0x00000001, 0x7030),
    ]
    pc_tail = [
        RegCmd(OP_NONE,   0, 0),
        RegCmd(PC,        0, PC_REGISTER_AMOUNTS),
        RegCmd(OP_40,     0, 0),
        RegCmd(OP_ENABLE, TASK_PPU_ENABLE_MASK, PC_OPERATION_ENABLE),
    ]

    return Task(
        regcmds=data_cmds + pc_tail,
        enable_mask=TASK_PPU_ENABLE_MASK,
        int_mask=TASK_PPU_INT_MASK,
        int_clear=TASK_PPU_INT_CLEAR,
    )


def derive_task1(task0: Task, N: int, wbpk: int,
                 scratch_dma: int = 0,
                 has_residual: bool = False,
                 ew_surf_stride: int = 0) -> Task:
    """Derive Task 1 (pong/delta) from Task 0 by removing init regcmds and
    adjusting N-related registers.

    Task 1 has 126 regcmds (4 fewer than Task 0's 130): the first 4 init
    regcmds (CBUF_CON0, DCOMP_REGNUM, DCOMP_CTRL, CONV_CON1) are removed,
    and 7 output-channel registers are patched for N1 = N/2 (or N if N%32!=0).

    Note: residual (EW) ops currently use single-task mode to avoid EW
    surface counter contamination.  If has_residual is set, Task 1's WDMA
    output is redirected to scratch memory as a safety measure.

    Parameters
    ----------
    task0 : Task
        The full Mode 6 task (130 regcmds).
    N : int
        Total output channels.
    wbpk : int
        Weight bytes per kernel (C_cna * kH * kW * elem_size).
    scratch_dma : int
        DMA address of scratch memory (PPU no-op target).
    has_residual : bool
        Whether the op has fused residual addition (triggers WDMA redirect).
    ew_surf_stride : int
        Unused, kept for API compatibility.
    """
    N1 = _compute_n1(N)
    # Hardware registers use aligned N (multiple of 16)
    from .alignment import align_up as _au
    N1_al = _au(N1, 16)

    # Drop first 4 init regcmds and last 4 PC tail entries
    body = list(task0.regcmds[4:-4])

    # Patch N-related registers by matching on offset.
    # Bit[30] of CNA_CONV_CON2 is a "skip CNA DMA reload" flag — the trace
    # sets it on Task 1 in 99/102 models.  It requires the full 3-task
    # ping-pong pipeline (Task 0 + Task 1 + PPU) to avoid hardware hangs.
    # CNA weight registers use raw N1; CORE/DPU registers use N1_aligned.
    for i, cmd in enumerate(body):
        off = cmd.offset
        if off == CNA_CONV_CON2:
            # bit[30] = skip CNA DMA reload.  Disabled until fg/CBUF diffs
            # are fixed — wrong CBUF config causes the CNA to stall when
            # it tries to reuse stale buffer contents.
            # body[i] = RegCmd(cmd.block, cmd.value | 0x40000000, off)
            pass
        # N-split register patching:
        elif off == CNA_WEIGHT_SIZE0:
            body[i] = RegCmd(cmd.block, wbpk * N1, off)
        elif off == CNA_WEIGHT_SIZE2:
            body[i] = RegCmd(cmd.block, (cmd.value & ~0x3FFF) | (N1 & 0x3FFF), off)
        elif off == CORE_DATAOUT_SIZE_1:
            body[i] = RegCmd(cmd.block, N1_al - 1, off)
        elif off == DPU_DATA_CUBE_CHANNEL:
            body[i] = RegCmd(cmd.block, ((N1_al - 1) << 16) | (N1_al - 1), off)
        elif off == DPU_WDMA_SIZE_0:
            body[i] = RegCmd(cmd.block, N1_al - 1, off)
        elif off == DPU_RDMA_5014:
            body[i] = RegCmd(cmd.block, N1_al - 1, off)
        # Note: Task 1's EW reads are correct because the DPU EW
        # surface counter auto-advances from Task 0.  Task 0 processes
        # surfaces 0..N0/16-1, counter advances to N0/16.  Task 1
        # continues from N0/16..N/16-1, reading correct residual data.

    # Append PC tail
    pc_tail = [
        RegCmd(OP_NONE,   0, 0),
        RegCmd(BlockType.PC, 0, PC_REGISTER_AMOUNTS),
        RegCmd(OP_40,     0, 0),
        RegCmd(OP_ENABLE, TASK_ENABLE_MASK_MODE6, PC_OPERATION_ENABLE),
    ]

    regcmds = body + pc_tail
    assert len(regcmds) == _REGCMD_COUNT_TASK1, \
        f"Task 1 should have {_REGCMD_COUNT_TASK1} regcmds, got {len(regcmds)}"

    return Task(
        regcmds=regcmds,
        enable_mask=TASK_ENABLE_MASK_MODE6,
        int_mask=TASK_INT_MASK_MODE6,
        int_clear=TASK_INT_CLEAR_MODE6,
    )


# =============================================================================
# PC Chaining and Tiling (re-exports from dedicated modules)
# =============================================================================

from .pc_chaining import (  # noqa: F401
    patch_pc_chain, patch_pc_chain_mode6, patch_pc_chain_task1,
    patch_pc_chain_ppu, patch_pc_chain_ew,
)
from .tiling import compute_m_tile, compute_n_tile  # noqa: F401


# =============================================================================
# LUT Execute (DPU+DPU_RDMA activation via lookup table)
# =============================================================================

_REGCMD_COUNT_LUT_EXECUTE = 73   # 69 data + 4 PC tail (differs from REGCMD_COUNT_EW=74 for Add/Mul)
_REGCFG_AMOUNT_LUT_EXECUTE = 69  # data commands in LUT execute


def _gen_lut_execute(ops, cube_w, cube_h, cube_c,
                     src_dma, dst_dma, surf_stride,
                     bn_mul_cfg=0x6D4C0000,
                     ew_cfg=0x00000302,
                     out_cvt_offset=0x00000001,
                     out_cvt_scale=0x00010001,
                     out_cvt_shift=0x0000F000,
                     lut_le_slope_scale=0,
                     lut_le_slope_shift=0,
                     lut_lo_slope_scale=0,
                     lut_lo_slope_shift=0):
    """Generate 73 register commands for DPU+DPU_RDMA LUT activation.

    Applies the previously uploaded LUT to the input data.  The BN stage
    pre-scales inputs to map the activation domain to the LUT index range,
    the EW stage performs the LUT lookup, and the output conversion produces
    the final FP16 result.

    Must be submitted after a LUT upload task.
    """
    i = 0

    # ---- S_POINTERs ----
    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

    # ---- DPU configuration ----
    ops[i] = npuop(OP_REG_DPU, 0x000001E5, DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x48000002, DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dst_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_DST_SURF_STRIDE); i += 1

    # Cube dimensions (0-based)
    ops[i] = npuop(OP_REG_DPU, cube_w & 0x1FFF, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_h & 0x1FFF, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    cube_channel = ((cube_c & 0x1FFF) << 16) | (cube_c & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, cube_channel, DPU_DATA_CUBE_CHANNEL); i += 1

    # BS -- bypassed
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

    # WDMA size
    # DPU_WDMA_SIZE_0.CHANNEL_WDMA is 13 bits.  This was masked 0xFFFF,
    # which does not truncate but does let bits 13-15 land in adjacent
    # field space once C_aligned exceeds 8192 — reachable at 7B-class
    # hidden sizes.  gen_cna_dpu_regcmds already used 0x1FFF here; the
    # elementwise path did not.  Mesa's registers.xml and the RK3588 TRM
    # agree on 13.  Raise rather than silently drop the high bits.
    if cube_c > 0x1FFF:
        raise ValueError(
            f'DPU_WDMA_SIZE_0 channel={cube_c} exceeds the 13-bit field '
            f'maximum (8191); the tensor needs channel tiling')
    ops[i] = npuop(OP_REG_DPU, cube_c & 0x1FFF, DPU_WDMA_SIZE_0); i += 1
    wdma_1 = ((cube_h & 0x1FFF) << 16) | (cube_w & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, wdma_1, DPU_WDMA_SIZE_1); i += 1

    # BN -- ACTIVE (pre-scaling for LUT input mapping)
    ops[i] = npuop(OP_REG_DPU, 0x00020040, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x80000000, DPU_BN_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, bn_mul_cfg, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

    # EW -- LUT mode active
    ops[i] = npuop(OP_REG_DPU, ew_cfg, DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

    # Output conversion
    ops[i] = npuop(OP_REG_DPU, out_cvt_offset, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, out_cvt_scale, DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, out_cvt_shift, DPU_OUT_CVT_SHIFT); i += 1

    # EW operand values (all zero)
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # Surface address
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

    # LUT configuration
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_ACCESS_DATA); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00000068, DPU_LUT_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00050500, DPU_LUT_INFO); i += 1
    ops[i] = npuop(OP_REG_DPU, 0xFFFFC000, DPU_LUT_LE_START); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_LE_END); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_LUT_LO_START); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x00004000, DPU_LUT_LO_END); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_le_slope_scale, DPU_LUT_LE_SLOPE_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_le_slope_shift, DPU_LUT_LE_SLOPE_SHIFT); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_lo_slope_scale, DPU_LUT_LO_SLOPE_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, lut_lo_slope_shift, DPU_LUT_LO_SLOPE_SHIFT); i += 1

    # ---- DPU_RDMA (single operand) ----
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_w & 0x1FFF, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_h & 0x1FFF, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_c & 0x1FFF, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01, DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SRC_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x17849, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

    # ---- PC control tail ----
    ops[i] = npuop(OP_REG_PC, 0, PC_BASE_ADDRESS); i += 1
    ops[i] = npuop(OP_REG_PC, _REGCFG_AMOUNT_LUT_EXECUTE, PC_REGISTER_AMOUNTS); i += 1
    ops[i] = npuop(OP_40, 0, 0); i += 1
    ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

    assert i == _REGCMD_COUNT_LUT_EXECUTE, f"Expected {_REGCMD_COUNT_LUT_EXECUTE} commands, wrote {i}"


# =============================================================================
# RegCmdGenerator
# =============================================================================

from .abstract import AbstractMatmulTask, AbstractElementwiseTask, AbstractConv2DTask, AbstractMaxPoolTask

def _prescale_bn_mul_cfg(prescale):
    """Pack a LUT input prescale into BN_MUL_CFG (FP16 in the high 16 bits)."""
    prescale_fp16 = int(np.array([prescale], dtype=np.float16).view(np.uint16)[0])
    return prescale_fp16 << 16


def _reciprocal_bn_mul_cfg(max_domain):
    """Compute BN_MUL_CFG for reciprocal LUT with given domain."""
    return _prescale_bn_mul_cfg(16384.0 / max_domain)


# Derived from lut_tables.RSQRT_DOMAIN so the table and the prescale that
# indexes it can never drift apart.  They did: the table was rebuilt for a
# domain of 2.0 while this field said 8192 (= 16384/2), and nothing checked
# that an input above the domain saturates rather than wrapping.
from .lut_tables import RSQRT_DOMAIN as _RSQRT_DOMAIN
from .lut_tables import EXP_NEG_LUT_SHIFT as _EXP_NEG_SHIFT

_LUT_EXECUTE_PARAMS = {
    'sigmoid': dict(bn_mul_cfg=0x69120000, ew_cfg=0x300,
                    lut_le_slope_scale=0x5A43, lut_le_slope_shift=0x16),
    'rsqrt':   dict(bn_mul_cfg=_prescale_bn_mul_cfg(16384.0 / _RSQRT_DOMAIN),
                    ew_cfg=0x300,
                    lut_le_slope_scale=0, lut_le_slope_shift=0,
                    lut_lo_slope_scale=0, lut_lo_slope_shift=0),
    'exp':     dict(bn_mul_cfg=0x64000000, ew_cfg=0x300,  # prescale=1024 → range [-16,16]
                    out_cvt_shift=0x0000C000,  # shift=12 (table scale=4096)
                    lut_le_slope_scale=0, lut_le_slope_shift=0,
                    lut_lo_slope_scale=0, lut_lo_slope_shift=0),
    'exp_neg': dict(bn_mul_cfg=0x64000000, ew_cfg=0x300,  # as 'exp', inputs <= 0 only
                    out_cvt_shift=_EXP_NEG_SHIFT << 12,  # table scale 2^15
                    lut_le_slope_scale=0, lut_le_slope_shift=0,
                    lut_lo_slope_scale=0, lut_lo_slope_shift=0),
    # Reciprocal: default for max_domain=64; override bn_mul_cfg for other domains
    'reciprocal': dict(bn_mul_cfg=0x5C000000, ew_cfg=0x300,  # prescale=256 (domain 64)
                       out_cvt_shift=0x0000C000,  # shift=12 (scale=4096)
                       lut_le_slope_scale=0, lut_le_slope_shift=0,
                       lut_lo_slope_scale=0, lut_lo_slope_shift=0),
    # GELU ≈ x * sigmoid(1.702 * x): 1.702 pre-baked into table data,
    # prescale=1024 maps input domain ±16 to LUT index range ±16384.
    # Wider domain avoids LO overflow for FC1 outputs up to ±16.
    'gelu': dict(bn_mul_cfg=0x64000000, ew_cfg=0x300,  # prescale=1024, domain ±16
                 lut_le_slope_scale=0, lut_le_slope_shift=0),
}


@dataclass
class RegCmdGenerator:
    """Generate RegCmds for AbstractTasks using real NPU register format.

    This is the correct implementation ported from rknpu-py.
    """
    base_addr: int = 0xDEAD0000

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
        # M-tiling: offset residual DMA address by m_offset positions
        if task.is_mtile and task.m_offset and residual_handle:
            residual_dma += task.m_offset * 8 * 2  # C2=8 channels × 2 bytes per FP16
        has_bias = task.has_bias and bias_handle is not None
        has_residual = task.has_residual and residual_handle is not None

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
            has_bias=has_bias,
            bias_dma=bias_dma,
            has_residual=has_residual,
            groups=task.groups,
            H_tile_out=task.H_tile_out if task.is_mtile else None,
            m_offset=task.m_offset if task.is_mtile else 0,
            is_depthwise=task.is_depthwise,
            conv_mode=task.conv_mode,
            mode3_n_idx=getattr(task, 'mode3_n_idx', 0),
            c_tile_offset=task.c_tile_offset,
            c_tile_channels=task.c_tile_channels,
        )

        # 130-regcmd template for bias/residual (DPU_RDMA block carries LINE_STRIDE)
        # Mode 3 without bias uses 112-regcmd template (DPU_RDMA LINE_STRIDE not needed)
        if has_bias or has_residual:
            # DPU_RDMA cube dimensions MUST match the DPU cube dimensions.
            # When internal H-tiling kicks in (fill_conv_mode0_descriptors
            # reduces H_out_eff to fit CBUF), the DPU processes fewer rows
            # than task.H_out.  Using task.H_out for DPU_RDMA would cause a
            # deadlock: the DPU_RDMA tries to synchronise with more output
            # rows than the DPU actually produces.
            # Read the effective dimensions directly from the DPU descriptor.
            H_out_eff = dpu.height + 1  # dpu.height is 0-based
            W_out = dpu.width + 1
            # DW mode 3 uses C_aligned (32-aligned) for all channel-related fields
            N_aligned = align_up(task.C_aligned, 16) if task.is_depthwise else align_up(task.N, 16)
            # ew_surf_stride is the DRAM surface stride of the residual tensor,
            # which uses the FULL output layout (not the H-tiled subset).
            H_out_full = task.H_out
            Mp = pad_m(H_out_full * task.W_out)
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
        # No silent default.  An unrecognised precision used to fall back to
        # FP16, so an int8 matmul spelled "i8" (or a dtype the frontend never
        # validated) was compiled as FP16 against int8 data — a wrong answer
        # with no diagnostic.  The IR now rejects bad dtypes on the frontend
        # route, but AbstractMatmulTask can still be constructed directly.
        if task.precision not in precision_map:
            raise ValueError(
                f"Unsupported matmul precision {task.precision!r}; expected "
                f"one of {sorted(precision_map)}")
        pc = precision_map[task.precision]

        # Get DMA addresses from tensor handles
        input_dma = input_a.dma_addr
        weights_dma = input_b.dma_addr
        output_dma = output_c.dma_addr

        # Compute aligned dimensions (like rknpu-py does)
        # NPU requires K aligned to 32, N aligned to 16 for FP16
        M_actual = task.M_tile if task.is_mtile else task.M
        N_actual = task.N_tile if task.is_ntile else task.N

        # Align K and N for hardware using precision config
        K_aligned = align_up(task.K, pc.k_align)
        N_aligned = align_up(N_actual, pc.n_align)

        # For N-tiling, add weight offset to read correct slice of weight matrix.
        # Weight layout: tiles of (k_tile kernels × 32 channels).
        #   FP16: k_tile=16, elem_size=2   INT8: k_tile=32, elem_size=1
        # Offset formula (c=0, k=n_offset):
        #   idx = (n_offset // k_tile) * k_tile * K_aligned + (n_offset % k_tile) * 32
        if task.is_ntile and task.n_offset > 0:
            n_off = task.n_offset
            if task.precision == "int8":
                weight_offset_idx = (n_off // 32) * 32 * K_aligned + (n_off % 32) * 32
                weights_dma += weight_offset_idx  # 1 byte per INT8
            else:
                weight_offset_idx = (n_off // 16) * 16 * K_aligned + (n_off % 16) * 32
                weights_dma += weight_offset_idx * 2  # 2 bytes per FP16

        # M-tiling: pass m_offset and M_full so fill_matmul_descriptors can
        # offset DMA addresses and use the full tensor's surf_stride.
        m_offset = task.m_offset if task.is_mtile else 0
        M_full = task.M if task.is_mtile else None

        # Fill descriptors with ALIGNED dimensions (critical for hardware correctness)
        cna, core, dpu = fill_matmul_descriptors(
            M_actual, K_aligned, N_aligned,
            input_dma, weights_dma, output_dma,
            task.relu, pc,
            output_fp16=getattr(task, 'output_fp16', False),
            m_offset=m_offset,
            M_full=M_full,
        )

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
        # Elementwise uses matmul-style [C_al/8, Mp, 1, 8] layout
        # matching rknpu-py reference for all 2D ops
        shape = task.shape
        if len(shape) == 2:
            H, C = shape
        elif len(shape) == 1:
            H, C = 1, shape[0]
        else:
            raise ValueError(f"Elementwise expects 1D or 2D tensor, got shape {shape}")

        C_aligned = align_up(C, 16)
        M_pad = pad_m(H)

        if C_aligned > NPU_MAX_DPU_DIM:
            raise ValueError(f"C_aligned={C_aligned}: max {NPU_MAX_DPU_DIM}")

        # Cube dimensions are 0-based (value - 1).
        # Transposed layout (width=C, height=1, channels=M) gives ~2x
        # DPU throughput via fewer, larger DMA bursts.  Requires M_pad%8==0
        # so channel count matches physical group count exactly.
        C2 = 8
        # Width is the buffer's channel extent (C_aligned), not C: with
        # C % 8 != 0 a width of C would cover only M_pad*C*2 bytes and miss
        # the tail of the last channel group.
        if M_pad % 8 == 0:
            cube_w = C_aligned - 1
            cube_h = 0
            cube_c = M_pad - 1
            surf_stride = C_aligned * C2 * 2
        else:
            cube_w = 0
            cube_h = M_pad - 1
            cube_c = C_aligned - 1
            surf_stride = M_pad * C2 * 2

        # Map op_type to EW operation
        op_type = task.op_type.lower()
        if op_type not in ('add', 'mul', 'sub', 'max'):
            raise ValueError(f"Unsupported elementwise op '{task.op_type}', expected 'add', 'mul', 'sub', or 'max'")

        # Broadcast mode: set EW_SURF_STRIDE=0 so source B channel group 0
        # is repeated for every output channel group.
        ew_surf = 0 if getattr(task, 'broadcast_b', False) else None

        relu = getattr(task, 'relu', False)
        clip_max = getattr(task, 'clip_max', 0.0)

        def emit(cw, ch, cc, off_a, off_b, off_d):
            def fill(ops):
                gen_ew_op(ops, op_type, cw, ch, cc,
                          src_a_dma + off_a, src_b_dma + off_b, dst_dma + off_d,
                          surf_stride, ew_surf_stride=ew_surf,
                          relu=relu, clip_max=clip_max)
            return _emit_task(REGCMD_COUNT_EW, 'ew', fill)

        # The M dimension lands in a 13-bit cube field (channel in the
        # transposed form, height otherwise), so M_pad > 8192 is split into
        # several tasks.  EW is position-independent, so each chunk only has
        # to cover its own byte range of A, B and the output.
        MAX_M = 8184  # multiple of 8, below the 13-bit limit
        if M_pad <= MAX_M:
            return emit(cube_w, cube_h, cube_c, 0, 0, 0)
        if ew_surf == 0:
            raise ValueError(f"broadcast EW with M_pad={M_pad} > {MAX_M} is not supported")
        tasks = []
        if M_pad % 8 == 0:          # transposed: chunk = (mc/8) surfaces of C atoms
            for m0 in range(0, M_pad, MAX_M):
                mc = min(MAX_M, M_pad - m0)
                off = (m0 // 8) * C_aligned * C2 * 2
                tasks.append(emit(cube_w, cube_h, mc - 1, off, off, off))
        else:
            # A contiguous run of 16-byte atoms, each chunk a single 8-channel
            # surface, so no surface stride is involved (a partial-height cube
            # does not honour the full-height surface stride).
            n_atoms = (C_aligned // C2) * M_pad
            for a0 in range(0, n_atoms, MAX_M):
                na = min(MAX_M, n_atoms - a0)
                off = a0 * C2 * 2
                tasks.append(emit(0, na - 1, C2 - 1, off, off, off))
        return tasks

    def generate_softmax_prototype(
        self,
        task,
        input_handle: 'TensorHandle',
        output_handle: 'TensorHandle',
    ) -> Task:
        """Generate combined LUT upload+execute task for exp() activation.

        Produces 1101 regcmds: 69 DPU/RDMA config (real cube dims and data
        addresses) + 1028 LUT data writes (exp LE+LO tables) + 4 PC tail.
        Enable mask 0x0018 (DPU + DPU_RDMA).

        This is the merged equivalent of a separate LUT upload followed by
        LUT execute, allowing exp() to be PC-chained between matmuls in
        a single NPU submit for SDPA.
        """
        from .lut_tables import EXP_LE_TABLE, EXP_LO_TABLE
        from ..hardware import REGCMD_COUNT_COMBINED_LUT, REGCFG_AMOUNT_COMBINED_LUT

        activation = getattr(task, 'activation', 'exp')
        if activation == 'exp':
            le_table, lo_table = EXP_LE_TABLE, EXP_LO_TABLE
        elif activation == 'exp_neg':
            from .lut_tables import EXP_NEG_LE_TABLE, EXP_NEG_LO_TABLE
            le_table, lo_table = EXP_NEG_LE_TABLE, EXP_NEG_LO_TABLE
        elif activation == 'reciprocal':
            from .lut_tables import build_reciprocal_tables
            max_domain = getattr(task, 'max_domain', 64.0)
            le_table, lo_table, _ = build_reciprocal_tables(max_domain)
        else:
            raise ValueError(f"Unsupported softmax activation: {activation}")

        params = dict(_LUT_EXECUTE_PARAMS[activation])
        if activation == 'reciprocal':
            max_domain = getattr(task, 'max_domain', 64.0)
            params['bn_mul_cfg'] = _reciprocal_bn_mul_cfg(max_domain)

        # Derive cube dimensions from task shape
        C = task.shape[-1]
        H = task.shape[0] if len(task.shape) == 2 else int(np.prod(task.shape[:-1]))
        W = 1
        C_al = align_up(C, 8)
        M_pad = pad_m(H * W)

        src_dma = input_handle.dma_addr
        dst_dma = output_handle.dma_addr

        # Transposed layout when M_pad%8==0 for better DMA throughput
        C2 = 8
        if M_pad % 8 == 0:
            cube_w = C_al - 1      # buffer channel extent, not C (see EW)
            cube_h = 0
            cube_c = M_pad - 1
            surf_stride = C_al * C2 * 2
        else:
            cube_w = 0
            cube_h = M_pad - 1
            cube_c = C_al - 1
            surf_stride = M_pad * C2 * 2

        ops = np.zeros(REGCMD_COUNT_COMBINED_LUT, dtype=np.uint64)

        # [0-68]: DPU/RDMA config — reuse _gen_lut_execute for first 69 commands
        temp_ops = np.zeros(_REGCMD_COUNT_LUT_EXECUTE, dtype=np.uint64)
        _gen_lut_execute(
            temp_ops,
            cube_w=cube_w, cube_h=cube_h, cube_c=cube_c,
            src_dma=src_dma, dst_dma=dst_dma,
            surf_stride=surf_stride,
            **params,
        )
        ops[:69] = temp_ops[:69]

        # [69-1096]: LUT data upload (1028 commands)
        i = 69
        # LE table (1 access_cfg + 513 data entries)
        ops[i] = npuop(OP_REG_DPU, 0x00020000, DPU_LUT_ACCESS_CFG); i += 1
        for entry in le_table:
            ops[i] = npuop(OP_REG_DPU, int(entry) & 0xFFFFFFFF, DPU_LUT_ACCESS_DATA); i += 1
        # LO table (1 access_cfg + 513 data entries)
        ops[i] = npuop(OP_REG_DPU, 0x00030000, DPU_LUT_ACCESS_CFG); i += 1
        for entry in lo_table:
            ops[i] = npuop(OP_REG_DPU, int(entry) & 0xFFFFFFFF, DPU_LUT_ACCESS_DATA); i += 1

        assert i == 1097, f"Expected 1097 data commands, wrote {i}"

        # [1097-1100]: PC control tail
        ops[i] = npuop(OP_REG_PC, 0, PC_BASE_ADDRESS); i += 1
        ops[i] = npuop(OP_REG_PC, REGCFG_AMOUNT_COMBINED_LUT, PC_REGISTER_AMOUNTS); i += 1
        ops[i] = npuop(OP_40, 0, 0); i += 1
        ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

        assert i == REGCMD_COUNT_COMBINED_LUT, \
            f"Expected {REGCMD_COUNT_COMBINED_LUT} commands, wrote {i}"

        regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_COMBINED_LUT)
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

    def generate_maxpool(
        self,
        task: AbstractMaxPoolTask,
        input_handle: 'TensorHandle',
        output_handle: 'TensorHandle',
    ) -> Task:
        """Generate RegCmds for max pooling via PPU hardware.

        Ported from rknpu-py gen_pool() (regcmd.py:1368). Generates 30
        regcmds (26 data + 4 PC tail) for the PPU+PPU_RDMA pipeline.

        Args:
            task: AbstractMaxPoolTask with pool dimensions
            input_handle: Input tensor (shape: [H, W, C])
            output_handle: Output tensor (shape: [H_out, W_out, C])

        Returns:
            Task with 30 RegCmds (PPU enable mask 0x0060)
        """
        input_dma = input_handle.dma_addr
        output_dma = output_handle.dma_addr

        C = task.C
        H = task.H
        W = task.W
        kH = task.kH
        kW = task.kW
        stride_h = task.stride_h
        stride_w = task.stride_w
        pad_top = task.pad_top
        pad_bottom = task.pad_bottom
        pad_left = task.pad_left
        pad_right = task.pad_right
        H_out = task.H_out
        W_out = task.W_out

        c2 = 8   # FP16 channel group
        elem = 2  # FP16 bytes per element
        method = 1  # max pooling

        def fill(ops):
            i = 0
            # S_POINTER registers
            ops[i] = npuop(OP_REG_PPU, 0x0E, 0x6004); i += 1
            ops[i] = npuop(OP_REG_PPU_RDMA, 0x0E, 0x7004); i += 1

            # PPU: input/output cube dimensions
            ops[i] = npuop(OP_REG_PPU, (W - 1) & 0x1FFF, 0x600C); i += 1
            ops[i] = npuop(OP_REG_PPU, (H - 1) & 0x1FFF, 0x6010); i += 1
            ops[i] = npuop(OP_REG_PPU, (C - 1) & 0x1FFF, 0x6014); i += 1
            ops[i] = npuop(OP_REG_PPU, (W_out - 1) & 0x1FFF, 0x6018); i += 1
            ops[i] = npuop(OP_REG_PPU, (H_out - 1) & 0x1FFF, 0x601C); i += 1
            ops[i] = npuop(OP_REG_PPU, (C - 1) & 0x1FFF, 0x6020); i += 1

            # Operation mode: method=1 (max), bit4=flying mode
            mode = (method & 0x3) | (1 << 4)
            ops[i] = npuop(OP_REG_PPU, mode, 0x6024); i += 1

            # Kernel config
            kernel_cfg = (
                (((stride_h - 1) & 0xF) << 20) | (((stride_w - 1) & 0xF) << 16)
                | (((kH - 1) & 0xF) << 8) | ((kW - 1) & 0xF)
            )
            ops[i] = npuop(OP_REG_PPU, kernel_cfg, 0x6034); i += 1

            # Reciprocal kernel dims (0 for max pooling)
            ops[i] = npuop(OP_REG_PPU, 0, 0x6038); i += 1
            ops[i] = npuop(OP_REG_PPU, 0, 0x603C); i += 1

            # Padding
            pad_cfg = (
                ((pad_bottom & 0x7) << 12) | ((pad_top & 0x7) << 8)
                | ((pad_right & 0x7) << 4) | (pad_left & 0x7)
            )
            ops[i] = npuop(OP_REG_PPU, pad_cfg, 0x6040); i += 1
            ops[i] = npuop(OP_REG_PPU, 0, 0x6044); i += 1
            ops[i] = npuop(OP_REG_PPU, 0, 0x6048); i += 1

            # Output destination
            ops[i] = npuop(OP_REG_PPU, output_dma & 0xFFFFFFFF, 0x6070); i += 1
            out_surf = H_out * W_out * c2 * elem
            ops[i] = npuop(OP_REG_PPU, out_surf, 0x607C); i += 1

            # Data format
            prec = 3  # PREC_FLOAT16
            data_fmt = out_surf | (prec & 0x7)
            ops[i] = npuop(OP_REG_PPU, data_fmt, 0x6084); i += 1
            ops[i] = npuop(OP_REG_PPU, 0x3, 0x60DC); i += 1

            # PPU_RDMA: source read DMA
            ops[i] = npuop(OP_REG_PPU_RDMA, (W - 1) & 0x1FFF, 0x700C); i += 1
            ops[i] = npuop(OP_REG_PPU_RDMA, (H - 1) & 0x1FFF, 0x7010); i += 1
            ops[i] = npuop(OP_REG_PPU_RDMA, (C - 1) & 0x1FFF, 0x7014); i += 1
            ops[i] = npuop(OP_REG_PPU_RDMA, input_dma & 0xFFFFFFFF, 0x701C); i += 1

            in_line_stride = W * c2 * elem
            in_surf_stride = in_line_stride * H
            ops[i] = npuop(OP_REG_PPU_RDMA, in_line_stride, 0x7024); i += 1
            ops[i] = npuop(OP_REG_PPU_RDMA, in_surf_stride, 0x7028); i += 1
            # PPU_RDMA_RDMA_DATA_FORMAT.IN_PRECISION is 2 bits, not 3.
            ops[i] = npuop(OP_REG_PPU_RDMA, prec & 0x3, 0x7030); i += 1

            # PC control tail
            _write_pc_tail(ops, 26, TASK_PPU_ENABLE_MASK)

        return _emit_task(REGCMD_COUNT_PPU, 'ppu', fill)

    # =================================================================
    # LUT Upload (Sigmoid / Tanh)
    # =================================================================

    def generate_lut_upload(self, abstract_task, dummy_handle):
        """Generate LUT upload task (1101 regcmds).

        Writes activation lookup tables (LE + LO, 513 entries each) to DPU SRAM.
        Must be submitted before the corresponding LUT execute task.

        Parameters
        ----------
        abstract_task : AbstractLutUploadTask
        dummy_handle : TensorHandle
            Any valid DMA buffer for the dummy cube src/dst.
        """
        activation = getattr(abstract_task, 'activation', 'sigmoid')
        if activation == 'gelu':
            from .lut_tables import GELU_SIGMOID_LE_TABLE, GELU_SIGMOID_LO_TABLE
            le_table, lo_table = GELU_SIGMOID_LE_TABLE, GELU_SIGMOID_LO_TABLE
        elif activation == 'sigmoid':
            from .lut_tables import SIGMOID_LE_TABLE, SIGMOID_LO_TABLE
            le_table, lo_table = SIGMOID_LE_TABLE, SIGMOID_LO_TABLE
        elif activation == 'rsqrt':
            from .lut_tables import RSQRT_LE_TABLE, RSQRT_LO_TABLE
            le_table, lo_table = RSQRT_LE_TABLE, RSQRT_LO_TABLE
        elif activation == 'exp':
            from .lut_tables import EXP_LE_TABLE, EXP_LO_TABLE
            le_table, lo_table = EXP_LE_TABLE, EXP_LO_TABLE
        elif activation == 'exp_neg':
            from .lut_tables import EXP_NEG_LE_TABLE, EXP_NEG_LO_TABLE
            le_table, lo_table = EXP_NEG_LE_TABLE, EXP_NEG_LO_TABLE
        elif activation == 'reciprocal':
            from .lut_tables import build_reciprocal_tables
            max_domain = getattr(abstract_task, 'max_domain', 64.0)
            le_table, lo_table, _ = build_reciprocal_tables(max_domain)
        else:
            raise ValueError(f"Unknown LUT activation: {activation}")

        dummy_dma = dummy_handle.dma_addr if dummy_handle else 0

        REGCMD_COUNT_LUT_UPLOAD = 1101

        def fill(ops):
            i = 0

            # ---- S_POINTERs ----
            ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1

            # ---- DPU configuration (minimal dummy cube) ----
            ops[i] = npuop(OP_REG_DPU, 0x000001E5, DPU_FEATURE_MODE_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0x00000000, DPU_DATA_FORMAT); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
            ops[i] = npuop(OP_REG_DPU, dummy_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
            ops[i] = npuop(OP_REG_DPU, 0x10, DPU_DST_SURF_STRIDE); i += 1

            # Minimal cube: width=1, height=1, channels=16
            ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_WIDTH); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_HEIGHT); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
            ops[i] = npuop(OP_REG_DPU, 0x000F000F, DPU_DATA_CUBE_CHANNEL); i += 1

            # BS -- bypassed
            ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
            ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1

            # WDMA -- minimal
            ops[i] = npuop(OP_REG_DPU, 0x0F, DPU_WDMA_SIZE_0); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_WDMA_SIZE_1); i += 1

            # BN -- bypassed
            ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1

            # EW -- passthrough
            ops[i] = npuop(OP_REG_DPU, 0x383, DPU_EW_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
            ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1

            # Output conversion -- minimal
            ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET); i += 1
            ops[i] = npuop(OP_REG_DPU, 0x00000001, DPU_OUT_CVT_SCALE); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT); i += 1

            # EW operand values (all zero)
            for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
                ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

            # Surface address -- minimal
            ops[i] = npuop(OP_REG_DPU, 0x10, DPU_SURFACE_ADD); i += 1
            ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1

            # LUT registers -- all zero (preamble clear)
            for reg in _LUT_REGS:
                ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

            # ---- DPU_RDMA (minimal cube) ----
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_500C); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5010); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0x0F, DPU_RDMA_5014); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, dummy_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0x01, DPU_RDMA_5034); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SRC_ADDR); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_EW_SURF_STRIDE); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0x7801, DPU_RDMA_LINE_STRIDE); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
            ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1

            assert i == 69, f"Expected 69 preamble commands, wrote {i}"

            # ---- LUT data upload ----
            # Select LE table for write
            ops[i] = npuop(OP_REG_DPU, 0x00020000, DPU_LUT_ACCESS_CFG); i += 1
            for entry in le_table:
                ops[i] = npuop(OP_REG_DPU, int(entry) & 0xFFFFFFFF, DPU_LUT_ACCESS_DATA); i += 1

            # Select LO table for write
            ops[i] = npuop(OP_REG_DPU, 0x00030000, DPU_LUT_ACCESS_CFG); i += 1
            for entry in lo_table:
                ops[i] = npuop(OP_REG_DPU, int(entry) & 0xFFFFFFFF, DPU_LUT_ACCESS_DATA); i += 1

            # ---- PC control tail (4 commands) ----
            REGCFG_AMOUNT_LUT = 1097
            ops[i] = npuop(OP_REG_PC, 0, PC_BASE_ADDRESS); i += 1
            ops[i] = npuop(OP_REG_PC, REGCFG_AMOUNT_LUT, PC_REGISTER_AMOUNTS); i += 1
            ops[i] = npuop(OP_40, 0, 0); i += 1
            ops[i] = npuop(OP_ENABLE, TASK_EW_ENABLE_MASK, PC_OPERATION_ENABLE); i += 1

            assert i == REGCMD_COUNT_LUT_UPLOAD, \
                f"Expected {REGCMD_COUNT_LUT_UPLOAD} commands, wrote {i}"

        ops = np.zeros(REGCMD_COUNT_LUT_UPLOAD, dtype=np.uint64)
        fill(ops)
        regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_LUT_UPLOAD)
        return Task(
            regcmds=regcmds,
            enable_mask=TASK_EW_ENABLE_MASK,
            int_mask=TASK_EW_INT_MASK,
            int_clear=TASK_EW_INT_CLEAR,
        )

    # =================================================================
    # LUT Execute (sigmoid, rsqrt, etc.)
    # =================================================================

    def generate_lut_execute(self, abstract_task, input_handle, output_handle):
        """Generate LUT execute task (73 regcmds).

        Applies a previously uploaded LUT to the input tensor.
        Must be submitted AFTER the corresponding LUT upload task.

        Parameters
        ----------
        abstract_task : AbstractLutExecuteTask
        input_handle, output_handle : TensorHandle
        """
        activation = abstract_task.activation
        params = dict(_LUT_EXECUTE_PARAMS[activation])

        # Reciprocal: compute bn_mul_cfg from max_domain
        if activation == 'reciprocal':
            max_domain = getattr(abstract_task, 'max_domain', 64.0)
            params['bn_mul_cfg'] = _reciprocal_bn_mul_cfg(max_domain)

        C = abstract_task.C
        H = abstract_task.H
        W = abstract_task.W
        C_al = abstract_task.C_aligned
        M_pad = pad_m(H * W)

        src_dma = input_handle.dma_addr
        dst_dma = output_handle.dma_addr

        # Transposed layout when M_pad%8==0 for better DMA throughput.
        C2 = 8
        if M_pad % 8 == 0:
            cube_w = C_al - 1      # buffer channel extent, not C (see EW)
            cube_h = 0
            cube_c = M_pad - 1
            surf_stride = C_al * C2 * 2
        else:
            cube_w = 0
            cube_h = M_pad - 1
            cube_c = C_al - 1
            surf_stride = M_pad * C2 * 2

        ops = np.zeros(_REGCMD_COUNT_LUT_EXECUTE, dtype=np.uint64)
        _gen_lut_execute(
            ops,
            cube_w=cube_w, cube_h=cube_h, cube_c=cube_c,
            src_dma=src_dma, dst_dma=dst_dma,
            surf_stride=surf_stride,
            **params,
        )
        regcmds = _numpy_to_regcmds(ops, _REGCMD_COUNT_LUT_EXECUTE)
        return Task(
            regcmds=regcmds,
            enable_mask=TASK_EW_ENABLE_MASK,
            int_mask=TASK_EW_INT_MASK,
            int_clear=TASK_EW_INT_CLEAR,
        )

    def generate_sigmoid(self, abstract_task, input_handle, output_handle):
        """Compat wrapper — delegates to generate_lut_execute."""
        return self.generate_lut_execute(abstract_task, input_handle, output_handle)

    def generate_rsqrt(self, abstract_task, input_handle, output_handle):
        """Compat wrapper — delegates to generate_lut_execute."""
        return self.generate_lut_execute(abstract_task, input_handle, output_handle)
