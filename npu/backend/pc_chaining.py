# SPDX-License-Identifier: GPL-3.0-or-later
"""PC chaining utilities for NPU register command generation.

These standalone functions patch the PC tail of various task types to chain
execution to the next task in the pipeline.
"""

import numpy as np

from ._dpu_regcfg import npuop, OP_REG_PC
from ..hardware import (
    REGCMD_COUNT, REGCMD_COUNT_MODE6, REGCMD_COUNT_PPU,
    REGCMD_COUNT_COMBINED_LUT,
    PC_BASE_ADDRESS, PC_REGISTER_AMOUNTS,
)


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


def patch_pc_chain_mode6(ops: np.ndarray, next_dma_addr: int, next_n_cmds: int = REGCMD_COUNT_MODE6) -> None:
    """Patch PC tail of a Mode 6 task to chain to the next task.

    Mode 6 tasks have 130 regcmds with PC tail at ops[126..129].
    """
    ops[126] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[127] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


def patch_pc_chain_task1(ops: np.ndarray, next_dma_addr: int, next_n_cmds: int = REGCMD_COUNT_PPU) -> None:
    """Patch PC tail of a Task 1 (126 regcmds) to chain to the next task.

    Task 1 has 126 regcmds with PC tail at ops[122..125].
    """
    ops[122] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[123] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


def patch_pc_chain_ppu(ops: np.ndarray, next_dma_addr: int, next_n_cmds: int = REGCMD_COUNT_MODE6) -> None:
    """Patch PC tail of a PPU task (30 regcmds) to chain to the next task.

    PPU tasks have 30 regcmds with PC tail at ops[26..29].
    """
    ops[26] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[27] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


def patch_pc_chain_ew(ops: np.ndarray, next_dma_addr: int, next_n_cmds: int = REGCMD_COUNT_MODE6) -> None:
    """Patch PC tail of an EW task (74 regcmds) to chain to the next task.

    EW tasks have 74 regcmds with PC tail at ops[70..73].
    """
    ops[70] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[71] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)


def patch_pc_chain_combined_lut(ops: np.ndarray, next_dma_addr: int,
                                next_n_cmds: int = REGCMD_COUNT) -> None:
    """Patch PC tail of a combined LUT upload+execute task to chain to the next task.

    Combined LUT tasks have 1101 regcmds with PC tail at ops[1097..1100].
    """
    ops[1097] = npuop(OP_REG_PC, next_dma_addr & 0xFFFFFFFF, PC_BASE_ADDRESS)
    ops[1098] = npuop(OP_REG_PC, next_n_cmds // 2 - 1, PC_REGISTER_AMOUNTS)
