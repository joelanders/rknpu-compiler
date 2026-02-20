"""RK3588 NPU Compiler.

A clean, extensible ONNX→NPU compiler using Rockchip terminology and
Tinygrad-inspired patterns.
"""

__version__ = '0.1.0-dev'

# Hardware layer
from npu.hardware import (
    BlockType,
    RegCmd,
    Task,
    make_regcmd,
    pack_regcmds,
)

# IR layer
from npu.ir import (
    Tensor,
    Op,
    MatmulOp,
    ElementwiseOp,
    OpGraph,
    Precision,
)

# NPU layer
from npu.backend import (
    AbstractTask,
    AbstractMatmulTask,
    AbstractElementwiseTask,
    TensorHandle,
    NpuGraph,
)

__all__ = [
    # Hardware
    'BlockType',
    'RegCmd',
    'Task',
    'make_regcmd',
    'pack_regcmds',

    # IR
    'Tensor',
    'Op',
    'MatmulOp',
    'ElementwiseOp',
    'OpGraph',
    'Precision',

    # NPU
    'AbstractTask',
    'AbstractMatmulTask',
    'AbstractElementwiseTask',
    'TensorHandle',
    'NpuGraph',
]
