# SPDX-License-Identifier: GPL-3.0-or-later
"""NPU backend: abstract tasks, register command generation, allocation."""

from .abstract import (
    Precision,
    AbstractTask,
    AbstractMatmulTask,
    AbstractElementwiseTask,
    AbstractCpuTask,
    AbstractSoftmaxTask,
)
from .handles import TensorHandle
from .graph import NpuGraph
from .regcmd_gen import RegCmdGenerator
from .pc_chaining import patch_pc_chain
from .tiling import compute_m_tile, compute_n_tile
from .allocator import LivenessAnalyzer, Allocator, SimpleAllocator
from .tiling_pass import TilingPass, TilingConfig

from ..hardware import BlockType

__all__ = [
    'Precision',
    'AbstractTask',
    'AbstractMatmulTask',
    'AbstractElementwiseTask',
    'AbstractCpuTask',
    'AbstractSoftmaxTask',
    'TensorHandle',
    'NpuGraph',
    'RegCmdGenerator',
    'BlockType',
    'LivenessAnalyzer',
    'Allocator',
    'SimpleAllocator',
    'TilingPass',
    'TilingConfig',
    'patch_pc_chain',
    'compute_m_tile',
    'compute_n_tile',
]
