# SPDX-License-Identifier: GPL-3.0-or-later
"""ONNX model loading utilities."""

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class ONNXTensorInfo:
    """Information about an ONNX tensor.

    Attributes:
        name: Tensor name
        dtype: Data type (numpy dtype)
        shape: Tensor shape
        is_constant: Whether this is a constant/weight
        value: Constant value (if is_constant=True)
    """
    name: str
    dtype: np.dtype
    shape: tuple[int, ...]
    is_constant: bool = False
    value: np.ndarray | None = None

    @property
    def dtype_str(self) -> str:
        """Get dtype as string."""
        dtype_map = {
            np.float32: "float32",
            np.float16: "float16",
            np.int8: "int8",
            np.int16: "int16",
            np.int32: "int32",
            np.uint8: "uint8",
        }
        return dtype_map.get(self.dtype, "float32")

    @property
    def size_bytes(self) -> int:
        """Get tensor size in bytes."""
        return int(np.prod(self.shape)) * self.dtype.itemsize


def dtype_from_onnx(onnx_dtype: int) -> np.dtype:
    """Convert ONNX dtype to numpy dtype.

    Args:
        onnx_dtype: ONNX data type enum value

    Returns:
        Numpy dtype
    """
    import onnx
    from onnx import mapping

    if onnx_dtype == onnx.TensorProto.FLOAT:
        return np.float32
    elif onnx_dtype == onnx.TensorProto.FLOAT16:
        return np.float16
    elif onnx_dtype == onnx.TensorProto.INT8:
        return np.int8
    elif onnx_dtype == onnx.TensorProto.INT16:
        return np.int16
    elif onnx_dtype == onnx.TensorProto.INT32:
        return np.int32
    elif onnx_dtype == onnx.TensorProto.UINT8:
        return np.uint8
    else:
        # Default to float32
        return np.float32


def get_tensor_value(model: Any, name: str) -> np.ndarray | None:
    """Get constant tensor value from ONNX model.

    Args:
        model: ONNX model
        name: Tensor name

    Returns:
        Tensor value as numpy array, or None if not found
    """
    import onnx

    # Check in graph initializer
    for init in model.graph.initializer:
        if init.name == name:
            return onnx.numpy_helper.to_array(init)

    return None
