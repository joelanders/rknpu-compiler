# SPDX-License-Identifier: GPL-3.0-or-later
"""Executor: executes ExecPlans on the NPU."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
import time
import numpy as np
import struct
import ctypes
import sys
import os

# Import Device from our local copy (copied from rknpu-py)
from .device import Device, MEM_TASK, RknpuTask

if TYPE_CHECKING:
    from .exec_plan import ExecPlan


def _build_addr_ranges(addr_map, tensor_sizes):
    """Build range-based address map for DMA patching.

    RegCmds may contain addresses like alloc_base + offset (e.g. weight
    addresses with N-tile offsets baked in by RegCmdGenerator).  An exact
    match against addr_map won't find these.  Instead we build a list of
    (alloc_start, alloc_end, real_dma_base) ranges so we can do range
    lookups.

    Args:
        addr_map: {allocator_addr: real_dma_addr}
        tensor_sizes: {allocator_addr: size_in_bytes}

    Returns:
        List of (alloc_start, alloc_end, real_dma_base) tuples sorted by
        alloc_start.
    """
    ranges = []
    for alloc_addr, real_dma in addr_map.items():
        size = tensor_sizes.get(alloc_addr, 0)
        if size > 0:
            ranges.append((alloc_addr, alloc_addr + size, real_dma))
    ranges.sort(key=lambda r: r[0])
    return ranges


def _patch_regcmd_value(raw, addr_ranges):
    """Patch a single 64-bit regcmd if its value falls in any address range.

    Args:
        raw: 64-bit packed regcmd
        addr_ranges: list from _build_addr_ranges()

    Returns:
        Patched 64-bit regcmd (or original if no match).
    """
    value = (raw >> 16) & 0xFFFFFFFF
    for start, end, real_base in addr_ranges:
        if start <= value < end:
            new_value = real_base + (value - start)
            block_id = (raw >> 48) & 0xFFFF
            offset = raw & 0xFFFF
            return (block_id << 48) | ((new_value & 0xFFFFFFFF) << 16) | offset
    return raw


@dataclass
class Executor:
    """Executes an ExecPlan on the NPU.

    The Executor takes an ExecPlan and submits it to the NPU driver
    for execution. It handles task submission, completion polling,
    and error handling.

    Attributes:
        poll_interval_ms: Polling interval for task completion (ms)
        timeout_ms: Timeout for execution (ms)
        core_mask: Which NPU cores to use (0x1 = core 0, 0x7 = all)
        use_real_hardware: Set to True to use actual NPU (WARNING: requires valid RegCmds)
    """
    poll_interval_ms: int = 10  # Poll every 10ms
    timeout_ms: int = 5000  # 5 second default timeout
    core_mask: int = 0x1  # Use core 0 by default
    use_real_hardware: bool = True  # SAFETY: Default to mock mode
    trace: bool = False  # Set True or RKNPU_TRACE=1 for execution trace

    def __post_init__(self):
        """Initialize the NPU device."""
        self.device = None
        if not self.trace:
            self.trace = os.environ.get('RKNPU_TRACE', '0') == '1'
        if self.use_real_hardware:
            try:
                # Import from our local Device class (copied from rknpu-py)
                self.device = Device()
                print(f"[Executor] Opened NPU device (fd={self.device.fd})")
            except Exception as e:
                print(f"[Executor] WARNING: Failed to open NPU device: {e}")
                print(f"[Executor] Falling back to mock execution")
                self.device = None

    def __del__(self):
        """Cleanup: close the device."""
        if hasattr(self, 'device') and self.device is not None:
            try:
                self.device.close()
            except:
                pass

    def _trace(self, tag, msg=''):
        """Emit a trace line when tracing is enabled."""
        if not self.trace:
            return
        if tag:
            print(f"[trace] {tag:<8s} {msg}")
        else:
            print(f"[trace] {msg}")

    def _trace_plan(self, plan):
        """Trace the execution plan summary."""
        n_in = len(plan.inputs)
        n_out = len(plan.outputs)
        n_mid = len(plan.tensors) - n_in - n_out
        self._trace('', '─' * 60)
        self._trace('PLAN', f"{len(plan.tasks)} tasks, {len(plan.tensors)} tensors "
                    f"({n_in} in, {n_out} out, {n_mid} intermediate)")
        for name, t in plan.tensors.items():
            if t.is_input:
                role = 'input'
            elif t.is_output:
                role = 'output'
            else:
                role = 'intermediate'
            self._trace('TENSOR', f"'{name}'  {role:<13s}  shape={t.shape}  {t.dtype}  "
                        f"alloc@0x{t.dma_addr:x}  {t.size_bytes}B")
        for i, task in enumerate(plan.tasks):
            meta = plan.metadata.get(f'task_{i}', {})
            if isinstance(meta, dict):
                task_name = meta.get('name', f'task_{i}')
            else:
                task_name = str(meta)
            op = getattr(task, 'op_type', '?')
            self._trace('TASK', f"task_{i}  '{task_name}'  {len(task.regcmds)} regcmds  op={op}")
        self._trace('', '─' * 60)

    def execute(self, plan: 'ExecPlan', synchronous: bool = True, inputs: dict[str, np.ndarray] | None = None) -> 'ExecResult':
        """Execute an ExecPlan.

        Args:
            plan: ExecPlan to execute
            synchronous: If True, wait for completion; if False, return immediately
            inputs: Dict mapping tensor name to numpy array (for real hardware execution)

        Returns:
            ExecResult with execution status
        """
        if synchronous:
            return self._execute_sync(plan, inputs)
        else:
            return self._execute_async(plan)

    def _execute_sync(self, plan: 'ExecPlan', inputs: dict[str, np.ndarray] | None = None) -> 'ExecResult':
        """Execute plan synchronously on real hardware.

        Args:
            plan: ExecPlan to execute
            inputs: Dict mapping tensor name to numpy array (for real hardware execution)

        Returns:
            ExecResult with execution status
        """
        start_time = time.time()

        if self.device is None:
            # Fallback: simulate execution
            print(f"[Executor] MOCK EXECUTION: {len(plan.tasks)} tasks")
            self._trace_plan(plan)
            for i, task in enumerate(plan.tasks):
                task_name = plan.metadata.get(f'task_{i}', f'task_{i}')
                print(f"[Executor] Task {i}: {task_name} ({len(task.regcmds)} RegCmds)")
            elapsed_ms = int((time.time() - start_time) * 1000)
            return ExecResult(
                success=True,
                elapsed_ms=elapsed_ms,
                tasks_completed=len(plan.tasks),
                error=None,
                output_data=None,
            )

        # Real hardware execution
        if inputs is None:
            inputs = {}

        print(f"[Executor] REAL HARDWARE EXECUTION: {len(plan.tasks)} tasks")
        self._trace_plan(plan)

        try:
            # Import rknpu-py layout functions
            sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
            from rknpu.layout import feature_index
            from rknpu.compute import (_scatter_to_feature, _gather_from_feature,
                                       pack_weights_fp16,
                                       pack_conv2d_weights_mode6_fp16)

            # Detect operation type from first task's enable_mask
            op_type = plan.tasks[0].op_type if plan.tasks else 'matmul'

            # Alignment helpers
            def align_up(val, align):
                return ((val + align - 1) // align) * align
            def pad_m(M):
                return M if M <= 1 else ((M + 3) // 4) * 4

            # Tensor role classification
            weight_tensors = plan.metadata.get('weight_tensors', set())
            conv2d_weight_meta = plan.metadata.get('conv2d_weight_meta', {})
            conv2d_input_meta = plan.metadata.get('conv2d_input_meta', {})
            conv2d_output_meta = plan.metadata.get('conv2d_output_meta', {})

            # Allocate buffers using tensor_info.size_bytes (computed by fix_tensor_sizes)
            buffers = {}
            for name, tensor_info in plan.tensors.items():
                size = tensor_info.size_bytes
                buf = self.device.alloc(size)
                buffers[name] = buf
                if tensor_info.is_input:
                    role = 'input'
                elif tensor_info.is_output:
                    role = 'output'
                else:
                    role = 'intermediate'
                self._trace('ALLOC', f"'{name}'  {role}  {size}B  dma@0x{buf.dma_addr:x}")

            # Allocate RegCmd and task buffers
            regcmd_size = len(plan.regcmd_buffer)
            task_size = ctypes.sizeof(RknpuTask)
            num_tasks = len(plan.tasks)

            regcmd_buf = self.device.alloc(regcmd_size)
            task_buf = self.device.alloc(num_tasks * task_size, flags=MEM_TASK)
            self._trace('ALLOC', f"regcmds  {regcmd_size}B  dma@0x{regcmd_buf.dma_addr:x}")
            self._trace('ALLOC', f"task_structs  {num_tasks}×{task_size}B  dma@0x{task_buf.dma_addr:x}")

            # Prepare and scatter input data
            C2_in = 8
            C2_out = 4

            for input_info in plan.inputs:
                name = input_info.name
                if name not in inputs:
                    continue

                data = inputs[name].astype(np.float16)
                buf = buffers[name]

                if name in conv2d_weight_meta:
                    # Conv2d weight tensor — pack using mode-specific layout
                    meta = conv2d_weight_meta[name]
                    C_in, kH, kW, N_conv = meta[0], meta[1], meta[2], meta[3]
                    mode = meta[4] if len(meta) > 4 else 6

                    if mode == 0:
                        # Mode 0 weight layout: groups of 16 kernels (the last at N % 16);
                        # within a group, for each 32-channel block, for each tap, kernels x 32
                        # values.  C_wt matches the descriptor's 32-aligned channel count.
                        C_wt = ((C_in + 31) // 32) * 32
                        taps = kH * kW
                        w = np.zeros((N_conv, taps, C_wt), dtype=np.float16)
                        w[:, :, :C_in] = data.reshape(N_conv, C_in, taps).transpose(0, 2, 1)
                        parts = []
                        for n0 in range(0, N_conv, 16):
                            grp = w[n0:n0 + 16]
                            for c0 in range(0, C_wt, 32):
                                parts.append(grp[:, :, c0:c0 + 32].transpose(1, 0, 2).ravel())
                        flat = np.concatenate(parts)
                        buf.as_np(np.float16, count=flat.size)[:] = flat
                        self._trace('DMA →', f"'{name}'  pack_conv2d_mode0 C_wt={C_wt} k={kH}x{kW} N={N_conv}")
                    else:
                        pack_conv2d_weights_mode6_fp16(buf, data, C_in, kH, kW, N_conv)
                        self._trace('DMA →', f"'{name}'  pack_conv2d_mode6 C={C_in} k={kH}x{kW} N={N_conv}")
                elif name in conv2d_input_meta:
                    # Conv2d feature input — spatial layout [C_aligned/8, H, W, 8]
                    C_in, H_in, W_in, C_al = conv2d_input_meta[name]
                    C2 = 8
                    total = C_al * H_in * W_in
                    inp = buf.as_np(np.float16, count=total)
                    inp[:] = 0
                    # data is [H, W, C] — scatter to [C_aligned/8, H, W, 8]
                    for h in range(H_in):
                        for w in range(W_in):
                            for c in range(C_in):
                                idx = feature_index(C_al, H_in, W_in, C2, c + 1, h + 1, w + 1)
                                inp[idx] = data[h, w, c]
                    self._trace('DMA →', f"'{name}'  scatter conv2d {H_in}×{W_in}×{C_in} FP16")
                elif name in weight_tensors:
                    # Matmul weight tensor — pack using weight layout
                    K_weights, N_weights = data.shape
                    pack_weights_fp16(buf, data, K_weights, N_weights)
                    self._trace('DMA →', f"'{name}'  pack_weights {K_weights}×{N_weights} FP16")
                elif op_type == 'elementwise' or input_info.dtype == 'elementwise':
                    # Elementwise input — scatter using feature_index
                    H, C = data.shape
                    H_aligned = align_up(H, 8)
                    C_aligned = C
                    C2 = 8
                    inp = buf.as_np(np.float16, count=H_aligned * C_aligned)
                    inp[:] = 0
                    h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
                    c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
                    idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
                    inp[idx] = data.ravel()
                    self._trace('DMA →', f"'{name}'  scatter {H}×{C} FP16 (elementwise)")
                elif len(data.shape) == 2:
                    # Matmul feature input — scatter using feature layout
                    M, K = data.shape
                    K_al = align_up(K, 32)
                    Mp_local = pad_m(M)
                    inp = buf.as_np(np.float16, count=Mp_local * K_al)
                    _scatter_to_feature(inp, data, M, K, K_al, Mp_local, C2_in)
                    self._trace('DMA →', f"'{name}'  scatter {M}×{K} FP16")

                self.device.sync_to_device(buf)

            # Build address map for DMA patching
            addr_map = {}
            tensor_sizes = {}
            for name, tensor_info in plan.tensors.items():
                if tensor_info.dma_addr is not None and name in buffers:
                    addr_map[tensor_info.dma_addr] = buffers[name].dma_addr
                    tensor_sizes[tensor_info.dma_addr] = buffers[name].size

            # Build range-based address map for patching regcmds that
            # contain alloc_base + offset (e.g. N-tiled weight addresses)
            addr_ranges = _build_addr_ranges(addr_map, tensor_sizes)
            self._trace('PATCH', f"{len(addr_map)} tensors mapped, {len(addr_ranges)} address ranges")

            # Check if any task is N-tiled (requires separate submissions)
            has_ntile = any(
                plan.metadata.get(f'task_{i}', {}).get('is_ntile', False)
                for i in range(len(plan.tasks))
            )

            # Legacy compat: compute global dimensions for N-tiling and single-task paths
            max_m, max_n = 1, 1
            for name, t in plan.tensors.items():
                if t.is_output and len(t.shape) == 2:
                    max_m = max(max_m, t.shape[0])
                    max_n = max(max_n, t.shape[1])
            Mp = pad_m(max_m)
            N_aligned = align_up(max_n, 16)

            if has_ntile and len(plan.tasks) > 1:
                # N-tiling: submit each task separately (like Rockchip/rknpu-py does)
                print(f"[Executor] N-TILING detected: using {len(plan.tasks)} separate submissions")
                outputs = self._execute_ntiling_separately(
                    plan, buffers, regcmd_buf, task_buf, addr_ranges,
                    op_type, Mp, N_aligned, C2_out
                )
            elif num_tasks > 1:
                # Multi-task: single submission with PC chaining
                print(f"[Executor] MULTI-TASK: {num_tasks} tasks in single submission")
                outputs = self._execute_multi_task(
                    plan, buffers, regcmd_buf, task_buf, addr_ranges
                )
            else:
                # Single task submission
                outputs = self._execute_single_submission(
                    plan, buffers, regcmd_buf, task_buf, addr_ranges,
                    op_type, Mp, N_aligned, C2_out
                )

            # Cleanup
            self._trace('FREE', f"{len(buffers) + 2} buffers")
            for buf in buffers.values():
                self.device.free(buf)
            self.device.free(regcmd_buf)
            self.device.free(task_buf)
            self._trace('', '─' * 60)

            elapsed_ms = int((time.time() - start_time) * 1000)

            return ExecResult(
                success=True,
                elapsed_ms=elapsed_ms,
                tasks_completed=len(plan.tasks),
                error=None,
                output_data=outputs if len(outputs) > 0 else None,
            )

        except Exception as e:
            elapsed_ms = int((time.time() - start_time) * 1000)
            import traceback
            return ExecResult(
                success=False,
                elapsed_ms=elapsed_ms,
                tasks_completed=0,
                error=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
                output_data=None,
            )

    def _execute_single_submission(self, plan, buffers, regcmd_buf, task_buf,
                                    addr_ranges, op_type, Mp, N_aligned, C2_out):
        """Execute with single submission (current behavior for non-tiled ops)."""
        # Import needed functions
        from rknpu.compute import _gather_from_feature
        from rknpu.layout import feature_index

        # Patch RegCmds with actual DMA addresses (range-based)
        regcmds = []
        for i in range(0, len(plan.regcmd_buffer), 8):
            raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
            raw = _patch_regcmd_value(raw, addr_ranges)
            regcmds.append(raw)

        # Write RegCmds to buffer
        regcmd_array = regcmd_buf.as_np(np.uint64, count=len(regcmds))
        regcmd_array[:] = regcmds
        self.device.sync_to_device(regcmd_buf)
        self._trace('PATCH', f"{len(regcmds)} regcmds patched + uploaded")

        # Fill task struct using per-task constants
        hw_task = plan.tasks[0]
        task = RknpuTask()
        task.enable_mask = hw_task.enable_mask
        task.int_mask = hw_task.int_mask
        task.int_clear = hw_task.int_clear
        task.regcfg_amount = len(hw_task.regcmds) - 4  # minus PC tail
        task.regcmd_addr = regcmd_buf.dma_addr

        task_buf.write_bytes(bytes(task))
        self.device.sync_to_device(task_buf)

        # Zero output buffers and submit
        for output_info in plan.outputs:
            if output_info.name in buffers:
                buffers[output_info.name].zero()
                self.device.sync_to_device(buffers[output_info.name])
                self._trace('ZERO', f"'{output_info.name}'  zeroed + synced  {buffers[output_info.name].size}B")

        # Submit to NPU
        self._trace('SUBMIT', f"tasks 0..{len(plan.tasks)-1}  single submission  core_mask=0x{self.core_mask:x}")
        elapsed = self.device.submit(task_buf, core_mask=self.core_mask, num_tasks=1, task_start=0)
        print(f"[Executor] Completed in {elapsed}ms")
        self._trace('', f"         elapsed={elapsed}ms")

        # Trace intermediates that stayed on NPU
        for name, t in plan.tensors.items():
            if not t.is_input and not t.is_output:
                self._trace(' ····', f"'{name}'  intermediate — stayed on NPU")

        # Gather output data
        outputs = {}
        for output_info in plan.outputs:
            name = output_info.name
            if name not in buffers:
                continue

            buf = buffers[name]
            self.device.sync_from_device(buf)
            self._trace('DMA ←', f"'{name}'  gather {output_info.shape} from device  {buf.size}B")

            conv2d_output_meta = plan.metadata.get('conv2d_output_meta', {})
            if name in conv2d_output_meta:
                # Conv2d output: FP16 in [N_aligned/8, M_padded, 1, 8]
                meta = conv2d_output_meta[name]
                N_conv, H_out, W_out, N_al, M_pad = meta[0], meta[1], meta[2], meta[3], meta[4]
                C2 = 8
                npu_data = buf.as_np(np.float16, count=N_al * M_pad)
                result = np.zeros((H_out, W_out, N_conv), dtype=np.float32)
                for h in range(H_out):
                    for w in range(W_out):
                        m = h * W_out + w
                        for n in range(N_conv):
                            idx = feature_index(N_al, M_pad, 1, C2, n + 1, m + 1, 1)
                            result[h, w, n] = float(npu_data[idx])
                outputs[name] = result
            elif op_type == 'matmul' and len(output_info.shape) == 2:
                M, N = output_info.shape
                out = buf.as_np(np.float32, count=Mp * N_aligned)
                outputs[name] = _gather_from_feature(out, M, N, N_aligned, Mp, C2_out)
            elif op_type == 'elementwise':
                H, C = output_info.shape
                C2 = 8
                H_aligned = ((H + 7) // 8) * 8
                C_aligned = C
                npu_data = buf.as_np(np.float16, count=H_aligned * C_aligned)
                h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
                c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
                idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
                gathered = npu_data[idx].reshape(H, C).astype(np.float32)
                outputs[name] = gathered
            else:
                outputs[name] = buf.as_np(dtype=np.float32)

        return outputs

    def _execute_multi_task(self, plan, buffers, regcmd_buf, task_buf, addr_ranges):
        """Execute multiple tasks in a single submission with PC chaining.

        This is the multi-task path used for multi-op graphs (e.g., MLP).
        All tasks share one regcmd buffer, PC chain links consecutive tasks,
        and a single SUBMIT dispatches all tasks to the NPU.

        Intermediate matmul outputs use hardware fp32→fp16 conversion
        (DPU fp32tofp16_en=1) so no CPU intervention is needed between tasks.
        """
        from rknpu.compute import _gather_from_feature
        from rknpu.layout import feature_index
        from ..npu.regcmd_gen import patch_pc_chain, patch_pc_chain_mode6
        from ..hardware import TASK_ENABLE_MASK_MODE6

        def align_up(val, align):
            return ((val + align - 1) // align) * align
        def pad_m(M):
            return M if M <= 1 else ((M + 3) // 4) * 4

        num_tasks = len(plan.tasks)
        task_size = ctypes.sizeof(RknpuTask)

        # 1. Patch RegCmds with actual DMA addresses
        total_regcmds = plan.total_regcmds
        regcmd_array = regcmd_buf.as_np(np.uint64, count=total_regcmds)
        raw = np.frombuffer(plan.regcmd_buffer, dtype=np.uint64)
        for i in range(len(raw)):
            regcmd_array[i] = _patch_regcmd_value(int(raw[i]), addr_ranges)
        self._trace('PATCH', f"{total_regcmds} regcmds patched")

        # 2. PC-chain consecutive tasks
        for i in range(num_tasks - 1):
            meta_i = plan.metadata.get(f'task_{i}', {})
            meta_next = plan.metadata.get(f'task_{i+1}', {})
            offset_i = meta_i.get('regcmd_offset', 0) if isinstance(meta_i, dict) else 0
            offset_next = meta_next.get('regcmd_offset', 0) if isinstance(meta_next, dict) else 0

            # View into this task's regcmds
            n_cmds_i = len(plan.tasks[i].regcmds)
            task_ops = regcmd_array[offset_i:offset_i + n_cmds_i]

            # Next task's DMA address and command count
            next_dma = regcmd_buf.dma_addr + offset_next * 8
            next_n_cmds = len(plan.tasks[i + 1].regcmds)

            if plan.tasks[i].enable_mask == TASK_ENABLE_MASK_MODE6:
                patch_pc_chain_mode6(task_ops, next_dma, next_n_cmds)
            else:
                patch_pc_chain(task_ops, next_dma, next_n_cmds)
            self._trace('CHAIN', f"task_{i} → task_{i+1}  "
                        f"next_dma=0x{next_dma:x}  next_cmds={next_n_cmds}")

        self.device.sync_to_device(regcmd_buf)
        self._trace('UPLOAD', f"{total_regcmds} regcmds uploaded")

        # 3. Zero output and intermediate buffers
        for name, t in plan.tensors.items():
            if not t.is_input and name in buffers:
                buffers[name].zero()
                self.device.sync_to_device(buffers[name])
                self._trace('ZERO', f"'{name}'  zeroed + synced  {buffers[name].size}B")

        # 4. Write N task structs into the task buffer
        for i, hw_task in enumerate(plan.tasks):
            meta = plan.metadata.get(f'task_{i}', {})
            offset = meta.get('regcmd_offset', 0) if isinstance(meta, dict) else 0

            task_struct = RknpuTask()
            task_struct.flags = 0
            task_struct.op_idx = 0
            task_struct.enable_mask = hw_task.enable_mask
            task_struct.int_mask = hw_task.int_mask
            task_struct.int_clear = hw_task.int_clear
            task_struct.int_status = 0
            task_struct.regcfg_amount = len(hw_task.regcmds) - 4  # minus PC tail
            task_struct.regcmd_addr = regcmd_buf.dma_addr + offset * 8

            task_buf.write_bytes(bytes(task_struct), offset=i * task_size)
            self._trace('TASK', f"task_{i}  enable=0x{hw_task.enable_mask:04x}  "
                        f"regcmds={len(hw_task.regcmds)}  regcmd_addr=0x{task_struct.regcmd_addr:x}")

        self.device.sync_to_device(task_buf)

        # 5. Single submission for all tasks
        self._trace('SUBMIT', f"{num_tasks} tasks  single submission  core_mask=0x{self.core_mask:x}")
        elapsed = self.device.submit(task_buf, core_mask=self.core_mask,
                                     num_tasks=num_tasks, task_start=0)
        print(f"[Executor] Completed {num_tasks} tasks in {elapsed}ms (single submit)")
        self._trace('', f"         elapsed={elapsed}ms")

        # 6. Gather output data (only graph outputs)
        matmul_outputs = plan.metadata.get('matmul_outputs', set())
        C2_out = 4  # FP32 output uses C2=4
        outputs = {}
        for output_info in plan.outputs:
            name = output_info.name
            if name not in buffers:
                continue

            buf = buffers[name]
            self.device.sync_from_device(buf)

            if len(output_info.shape) == 2:
                M, N = output_info.shape
                Mp_local = pad_m(M)
                N_al = align_up(N, 16)

                if name in matmul_outputs:
                    # Matmul output: FP32 accumulation in C2=4 layout
                    out = buf.as_np(np.float32, count=Mp_local * N_al)
                    outputs[name] = _gather_from_feature(out, M, N, N_al, Mp_local, C2_out)
                else:
                    # Elementwise output: FP16 in C2=8 layout
                    C2 = 8
                    H_al = align_up(M, 8)
                    npu_data = buf.as_np(np.float16, count=H_al * N)
                    h_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
                    c_vals = np.arange(N, dtype=np.intp).reshape(1, N)
                    idx = feature_index(H_al, 1, N, C2, h_vals + 1, 1, c_vals + 1).ravel()
                    outputs[name] = npu_data[idx].reshape(M, N).astype(np.float32)

                self._trace('DMA ←', f"'{name}'  gather {output_info.shape}  {buf.size}B")
            else:
                outputs[name] = buf.as_np(dtype=np.float32)

        return outputs

    def _execute_ntiling_separately(self, plan, buffers, regcmd_buf, task_buf,
                                     addr_ranges, op_type, Mp, N_aligned, C2_out):
        """Execute N-tiled tasks with separate submissions (like rknpu-py).

        Each tile writes to the SAME output buffer base (no output offset).
        After each submission we read back the tile, gather it, and place it
        into the correct slice of the CPU-side result array.
        """
        from rknpu.compute import _gather_from_feature

        if not plan.outputs:
            return {}

        output_info = plan.outputs[0]  # Assume single output
        output_name = output_info.name
        M, N = output_info.shape

        # Initialize CPU-side result accumulator
        result = np.zeros((M, N), dtype=np.float32)

        def align_up(val, align):
            return ((val + align - 1) // align) * align

        mp = M if M <= 1 else ((M + 3) // 4) * 4

        for task_idx, hw_task in enumerate(plan.tasks):
            meta = plan.metadata.get(f'task_{task_idx}', {})
            n_offset = meta.get('n_offset', 0)
            n_tile = meta.get('n_tile', N)
            m_tile = meta.get('m_tile', M)
            n_tile_aligned = align_up(n_tile, 16)

            print(f"[Executor] N-Tile {task_idx}: n_offset={n_offset}, n_tile={n_tile}, n_tile_aligned={n_tile_aligned}")

            # 1. Extract this task's regcmds from the plan buffer
            regcmd_offset = meta.get('regcmd_offset', 0)
            start_byte = regcmd_offset * 8
            end_byte = start_byte + len(hw_task.regcmds) * 8

            task_regcmds = []
            for i in range(start_byte, end_byte, 8):
                raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
                raw = _patch_regcmd_value(raw, addr_ranges)
                task_regcmds.append(raw)

            # 2. Write regcmds to DMA buffer
            regcmd_array = regcmd_buf.as_np(np.uint64, count=len(task_regcmds))
            regcmd_array[:] = task_regcmds
            self.device.sync_to_device(regcmd_buf)

            # 3. Fill task struct with per-task constants
            task_struct = RknpuTask()
            task_struct.enable_mask = hw_task.enable_mask
            task_struct.int_mask = hw_task.int_mask
            task_struct.int_clear = hw_task.int_clear
            task_struct.regcfg_amount = len(hw_task.regcmds) - 4  # minus PC tail
            task_struct.regcmd_addr = regcmd_buf.dma_addr

            task_buf.write_bytes(bytes(task_struct))
            self.device.sync_to_device(task_buf)

            # 4. Zero output buffer before each tile submission
            if output_name in buffers:
                output_buf = buffers[output_name]
                output_buf.zero(mp * n_tile_aligned * 4)
                self.device.sync_to_device(output_buf)
                self._trace('ZERO', f"'{output_name}'  zeroed tile output  {mp * n_tile_aligned * 4}B")

            # 5. Submit this single task
            self._trace('SUBMIT', f"task_{task_idx}  N-tile  n_offset={n_offset}  n_tile={n_tile}  core_mask=0x{self.core_mask:x}")
            elapsed = self.device.submit(task_buf, core_mask=self.core_mask, num_tasks=1, task_start=0)
            print(f"[Executor] N-Tile {task_idx}: completed in {elapsed}ms")
            self._trace('', f"         elapsed={elapsed}ms")

            # 6. Read back and gather this tile's output
            if output_name in buffers:
                output_buf = buffers[output_name]
                self.device.sync_from_device(output_buf)

                tile_out = output_buf.as_np(np.float32, count=mp * n_tile_aligned)
                tile_gathered = _gather_from_feature(
                    tile_out, m_tile, n_tile, n_tile_aligned, mp, C2_out
                )

                self._trace('DMA ←', f"'{output_name}'  gather tile {task_idx}  {m_tile}×{n_tile} → result[:, {n_offset}:{n_offset+n_tile}]")

                # 7. Place into result at correct N-slice
                result[:m_tile, n_offset:n_offset + n_tile] = tile_gathered

        return {output_name: result}

    def _execute_async(self, plan: 'ExecPlan') -> 'ExecResult':
        """Execute plan asynchronously.

        Args:
            plan: ExecPlan to execute

        Returns:
            ExecResult (immediately, without waiting)
        """
        # TODO: Implement async execution
        print(f"[Executor] Async execution not yet implemented")
        return ExecResult(
            success=True,
            elapsed_ms=0,
            tasks_completed=0,
            error=None,
            pending=True,
        )

    def wait_for_completion(self, plan: 'ExecPlan', timeout_ms: int | None = None) -> 'ExecResult':
        """Wait for async execution to complete.

        Args:
            plan: ExecPlan to wait for
            timeout_ms: Override default timeout

        Returns:
            ExecResult with final status
        """
        if timeout_ms is None:
            timeout_ms = self.timeout_ms

        start_time = time.time()
        elapsed_ms = 0

        # TODO: Poll NPU driver for completion
        print(f"[Executor] Waiting for completion (timeout={timeout_ms}ms)")

        while elapsed_ms < timeout_ms:
            time.sleep(self.poll_interval_ms / 1000.0)
            elapsed_ms = int((time.time() - start_time) * 1000)

            # For now, just return after first poll
            print(f"[Executor] Execution completed")
            return ExecResult(
                success=True,
                elapsed_ms=elapsed_ms,
                tasks_completed=len(plan.tasks),
                error=None,
            )

        # Timeout
        return ExecResult(
            success=False,
            elapsed_ms=elapsed_ms,
            tasks_completed=0,
            error="Execution timeout",
        )


@dataclass
class ExecResult:
    """Result of NPU execution.

    Attributes:
        success: Whether execution succeeded
        elapsed_ms: Execution time in milliseconds
        tasks_completed: Number of tasks completed
        error: Error message if execution failed
        pending: True if async execution is pending
        output_data: Output tensor data (if applicable)
    """
    success: bool
    elapsed_ms: int
    tasks_completed: int
    error: str | None = None
    pending: bool = False
    output_data: np.ndarray | None = None

    @property
    def failed(self) -> bool:
        """Whether execution failed."""
        return not self.success and not self.pending

    def __repr__(self) -> str:
        """String representation."""
        if self.pending:
            status = "pending"
        elif self.success:
            status = "success"
        else:
            status = "failed"

        return (f"ExecResult({status}, "
                f"time={self.elapsed_ms}ms, "
                f"tasks={self.tasks_completed})")
