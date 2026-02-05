# SPDX-License-Identifier: GPL-3.0-or-later
"""Real hardware execution utility for NPU.

This module provides utilities to execute ExecPlans on real RK3588 NPU hardware
with proper buffer allocation, data scattering, address patching, and result gathering.
"""

import os
import sys
import numpy as np
import ctypes
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .exec_plan import ExecPlan
    from npu.ir.graph import OpGraph

from .device import Device, MEM_TASK, RknpuTask


def execute_on_hardware(
    plan: 'ExecPlan',
    inputs: dict[str, np.ndarray],
    core_mask: int = 0x1,
) -> tuple[bool, dict[str, np.ndarray] | None, str | None]:
    """Execute an ExecPlan on real NPU hardware.

    Args:
        plan: ExecPlan from our compiler
        inputs: Dict mapping tensor name to numpy array (for input tensors)
        core_mask: NPU core mask (0x1=core0, 0x2=core1, 0x4=core2, 0x7=all)

    Returns:
        (success, outputs_dict, error_message)
        outputs_dict maps tensor name to numpy array
    """
    try:
        # Import rknpu-py layout functions
        sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
        from rknpu.layout import feature_index
        from rknpu.compute import _scatter_to_feature, _gather_from_feature, pack_weights_fp16

        # Open device
        dev = Device()

        # Alignment helpers
        def align_up(val, align):
            return ((val + align - 1) // align) * align
        def pad_m(M):
            return M if M <= 1 else ((M + 3) // 4) * 4

        # Detect operation type from RegCmds
        op_type = 'matmul'  # default
        num_regcmds = len(plan.regcmd_buffer) // 8
        if num_regcmds == 73:
            op_type = 'elementwise'
        elif num_regcmds == 112:
            op_type = 'matmul'

        # Collect all tensor info
        input_tensors = list(plan.inputs)
        output_tensors = list(plan.outputs)

        # Determine sizes from tensor shapes
        max_m = 1
        max_k = 1
        max_n = 1
        max_h = 1
        max_c = 1

        # For elementwise, extract H and C from tensor shapes
        if op_type == 'elementwise':
            for name, tensor_info in plan.tensors.items():
                if len(tensor_info.shape) == 2:
                    H, C = tensor_info.shape
                    max_h = max(max_h, H)
                    max_c = max(max_c, C)
        else:
            # For matmul, extract M, K, N from tensor shapes
            for name, tensor_info in plan.tensors.items():
                if len(tensor_info.shape) == 2:
                    M, K_or_N = tensor_info.shape
                    if name in ['A', 'input']:
                        max_m = max(max_m, M)
                        max_k = max(max_k, K_or_N)
                    elif name in ['B', 'W', 'weight']:
                        max_k = max(max_k, M)  # Actually K
                        max_n = max(max_n, K_or_N)  # Actually N
                    elif name in ['C', 'output']:
                        max_m = max(max_m, M)
                        max_n = max(max_n, K_or_N)
                elif len(tensor_info.shape) == 1:
                    max_c = max(max_c, tensor_info.shape[0])

        K_aligned = align_up(max_k, 32)
        Mp = pad_m(max_m)
        N_aligned = align_up(max_n, 16)
        H_aligned = align_up(max_h, 8)
        C_aligned = align_up(max_c, 8)

        # Allocate buffers
        buffers = {}
        for name, tensor_info in plan.tensors.items():
            if tensor_info.is_input:
                # Input buffer (FP16)
                if len(tensor_info.shape) == 2:
                    if op_type == 'matmul' and name in ['A', 'input']:
                        size = Mp * K_aligned * 2
                    elif op_type == 'matmul' and name in ['B', 'W']:
                        size = K_aligned * N_aligned * 2
                    elif op_type == 'elementwise':
                        # Elementwise: H_aligned * C buffer
                        H, C = tensor_info.shape
                        size = H_aligned * C * 2  # H needs alignment, C doesn't
                    else:
                        size = tensor_info.size_bytes
                elif len(tensor_info.shape) == 1:
                    size = tensor_info.size_bytes
                else:
                    size = tensor_info.size_bytes
                buf = dev.alloc(size)
                buffers[name] = buf

            elif tensor_info.is_output:
                # Output buffer (FP32 for elementwise, FP32 for matmul)
                if len(tensor_info.shape) == 2:
                    if op_type == 'matmul':
                        M, N = tensor_info.shape
                        size = Mp * N_aligned * 4
                    elif op_type == 'elementwise':
                        # Elementwise: H_aligned * C buffer (read as FP16, converted to FP32)
                        H, C = tensor_info.shape
                        size = H_aligned * C * 2  # FP16 buffer size
                    else:
                        size = tensor_info.size_bytes
                elif len(tensor_info.shape) == 1:
                    size = tensor_info.size_bytes * 2  # FP16 -> FP32
                else:
                    size = tensor_info.size_bytes
                buf = dev.alloc(size)
                buffers[name] = buf

        # Allocate RegCmd and task buffers
        regcmd_size = len(plan.regcmd_buffer)
        task_size = ctypes.sizeof(RknpuTask)

        regcmd_buf = dev.alloc(regcmd_size)
        task_buf = dev.alloc(task_size, flags=MEM_TASK)

        # Prepare and scatter input data
        C2_in = 8  # FP16 input
        C2_out = 4  # FP32 output

        for input_info in plan.inputs:
            name = input_info.name
            if name not in inputs:
                continue

            data = inputs[name].astype(np.float16)
            buf = buffers[name]

            if op_type == 'matmul' and len(data.shape) == 2:
                if name in ['A', 'input']:
                    # Input feature layout
                    M, K = data.shape
                    inp = buf.as_np(np.float16, count=Mp * K_aligned)
                    _scatter_to_feature(inp, data, M, K, K_aligned, Mp, C2_in)
                elif name in ['B', 'W', 'weight']:
                    # Weight layout - pack properly
                    # pack_weights_fp16 expects data in [K, N] format and handles tiling internally
                    K_weights, N_weights = data.shape  # data.shape is (K, N) for weights
                    pack_weights_fp16(buf, data, K_weights, N_weights)

            elif op_type == 'elementwise':
                # Elementwise: use transposed feature layout [H_aligned/8, 1, C, 8]
                H, C = data.shape
                C2 = 8  # FP16
                inp = buf.as_np(np.float16, count=H_aligned * C_aligned)
                inp[:] = 0

                h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
                c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
                # feature_index(C_total, H_total, W_total, C2, c, h, w)
                # Here: C_total=H_aligned (H is channels), H_total=1, W_total=C
                idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
                inp[idx] = data.ravel()

            dev.sync_to_device(buf)

        # Patch RegCmds with actual DMA addresses
        addr_map = {}
        for name, tensor_info in plan.tensors.items():
            if tensor_info.dma_addr is not None and name in buffers:
                addr_map[tensor_info.dma_addr] = buffers[name].dma_addr

        regcmds = []
        for i in range(0, len(plan.regcmd_buffer), 8):
            raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
            value = (raw >> 16) & 0xFFFFFFFF

            if value in addr_map:
                # Patch with correct bit manipulation
                new_value = addr_map[value]
                block_id = (raw >> 48) & 0xFFFF
                offset = raw & 0xFFFF
                raw = (block_id << 48) | ((new_value & 0xFFFFFFFF) << 16) | offset

            regcmds.append(raw)

        # Write RegCmds to buffer
        regcmd_array = regcmd_buf.as_np(np.uint64, count=len(regcmds))
        regcmd_array[:] = regcmds
        dev.sync_to_device(regcmd_buf)

        # Fill task struct
        task = RknpuTask()
        task.enable_mask = 0x000D  # CNA + DPU + PC
        task.int_mask = 0x0300
        task.int_clear = 0x1FFFF
        task.regcfg_amount = 108
        task.regcmd_addr = regcmd_buf.dma_addr

        task_buf.write_bytes(bytes(task))
        dev.sync_to_device(task_buf)

        # Zero output buffers and submit
        for output_info in plan.outputs:
            if output_info.name in buffers:
                buffers[output_info.name].zero()
                dev.sync_to_device(buffers[output_info.name])

        # Submit to NPU
        dev.submit(task_buf, core_mask=core_mask, num_tasks=1, task_start=0)

        # Gather output data
        outputs = {}

        for output_info in plan.outputs:
            name = output_info.name
            if name not in buffers:
                continue

            buf = buffers[name]
            dev.sync_from_device(buf)

            if op_type == 'matmul' and len(output_info.shape) == 2:
                # Matrix output: [M, N]
                M, N = output_info.shape
                out = buf.as_np(np.float32, count=Mp * N_aligned)
                outputs[name] = _gather_from_feature(out, M, N, N_aligned, Mp, C2_out)

            elif op_type == 'elementwise':
                # Elementwise: gather from transposed feature layout
                H, C = output_info.shape
                C2 = 8  # FP16
                npu_data = buf.as_np(np.float16, count=H_aligned * C_aligned)

                # Gather using feature_index (reverse of scatter)
                h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
                c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
                idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()

                # Extract data and convert to FP32
                gathered = npu_data[idx].reshape(H, C).astype(np.float32)
                outputs[name] = gathered

            else:
                # Generic: just read as FP32
                outputs[name] = buf.as_np(dtype=np.float32)

        # Cleanup
        for buf in buffers.values():
            dev.free(buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)
        dev.close()

        return True, outputs, None

    except Exception as e:
        import traceback
        return False, None, f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
