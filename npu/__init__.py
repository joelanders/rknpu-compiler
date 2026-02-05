"""RK3588 NPU Compiler.

A clean, extensible ONNX→NPU compiler using Rockchip terminology and
Tinygrad-inspired patterns.
"""

__version__ = '0.1.0-dev'

from npu.hardware import (
    BlockType,
    RegCmd,
    Task,
    make_regcmd,
    pack_regcmds,
)

__all__ = [
    'BlockType',
    'RegCmd',
    'Task',
    'make_regcmd',
    'pack_regcmds',
]
