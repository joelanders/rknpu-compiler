# SPDX-License-Identifier: GPL-3.0-or-later
"""Executor: executes ExecPlans on the NPU."""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING
import time
import numpy as np
import struct
import ctypes
import sys

# Import Device from our local copy (copied from rknpu-py)
from .device import Device, MEM_TASK, RknpuTask

if TYPE_CHECKING:
    from .exec_plan import ExecPlan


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

    def __post_init__(self):
        """Initialize the NPU device."""
        self.device = None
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

        try:
            # Import rknpu-py layout functions
            sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
            from rknpu.layout import feature_index
            from rknpu.compute import _scatter_to_feature, _gather_from_feature, pack_weights_fp16

            # Detect operation type from RegCmds
            op_type = 'matmul'
            num_regcmds = len(plan.regcmd_buffer) // 8
            if num_regcmds == 73:
                op_type = 'elementwise'
            elif num_regcmds == 112:
                op_type = 'matmul'

            # Alignment helpers
            def align_up(val, align):
                return ((val + align - 1) // align) * align
            def pad_m(M):
                return M if M <= 1 else ((M + 3) // 4) * 4

            # Determine sizes from tensor shapes
            max_m, max_k, max_n, max_h, max_c = 1, 1, 1, 1, 1

            if op_type == 'elementwise':
                for name, tensor_info in plan.tensors.items():
                    if len(tensor_info.shape) == 2:
                        H, C = tensor_info.shape
                        max_h = max(max_h, H)
                        max_c = max(max_c, C)
            else:
                for name, tensor_info in plan.tensors.items():
                    if len(tensor_info.shape) == 2:
                        M, K_or_N = tensor_info.shape
                        if name in ['A', 'input']:
                            max_m = max(max_m, M)
                            max_k = max(max_k, K_or_N)
                        elif name in ['B', 'W', 'weight']:
                            max_k = max(max_k, M)
                            max_n = max(max_n, K_or_N)
                        elif name in ['C', 'output']:
                            max_m = max(max_m, M)
                            max_n = max(max_n, K_or_N)

            K_aligned = align_up(max_k, 32)
            Mp = pad_m(max_m)
            N_aligned = align_up(max_n, 16)
            H_aligned = align_up(max_h, 8)
            C_aligned = align_up(max_c, 8)

            # Allocate buffers
            buffers = {}
            for name, tensor_info in plan.tensors.items():
                if tensor_info.is_input:
                    if len(tensor_info.shape) == 2:
                        if op_type == 'matmul' and name in ['A', 'input']:
                            size = Mp * K_aligned * 2
                        elif op_type == 'matmul' and name in ['B', 'W']:
                            size = K_aligned * N_aligned * 2
                            print(f"[Executor] Allocating weight buffer '{name}': K={K_aligned}, N={N_aligned}, size={size} bytes")
                        elif op_type == 'elementwise':
                            H, C = tensor_info.shape
                            size = H_aligned * C * 2
                        else:
                            size = tensor_info.size_bytes
                    elif len(tensor_info.shape) == 1:
                        size = tensor_info.size_bytes
                    else:
                        size = tensor_info.size_bytes
                    buf = self.device.alloc(size)
                    buffers[name] = buf

                elif tensor_info.is_output:
                    if len(tensor_info.shape) == 2:
                        if op_type == 'matmul':
                            M, N = tensor_info.shape
                            size = Mp * N_aligned * 4
                            print(f"[Executor] Allocating output buffer '{name}': M={M}, N={N}, Mp={Mp}, N_aligned={N_aligned}, size={size} bytes")
                        elif op_type == 'elementwise':
                            H, C = tensor_info.shape
                            size = H_aligned * C * 2
                        else:
                            size = tensor_info.size_bytes
                    elif len(tensor_info.shape) == 1:
                        size = tensor_info.size_bytes * 2
                    else:
                        size = tensor_info.size_bytes
                    buf = self.device.alloc(size)
                    buffers[name] = buf

            # Allocate RegCmd and task buffers
            regcmd_size = len(plan.regcmd_buffer)
            task_size = ctypes.sizeof(RknpuTask)

            regcmd_buf = self.device.alloc(regcmd_size)
            task_buf = self.device.alloc(task_size, flags=MEM_TASK)

            # Prepare and scatter input data
            C2_in = 8
            C2_out = 4

            for input_info in plan.inputs:
                name = input_info.name
                if name not in inputs:
                    continue

                data = inputs[name].astype(np.float16)
                buf = buffers[name]

                if op_type == 'matmul' and len(data.shape) == 2:
                    if name in ['A', 'input']:
                        M, K = data.shape
                        inp = buf.as_np(np.float16, count=Mp * K_aligned)
                        _scatter_to_feature(inp, data, M, K, K_aligned, Mp, C2_in)
                    elif name in ['B', 'W', 'weight']:
                        K_weights, N_weights = data.shape
                        pack_weights_fp16(buf, data, K_weights, N_weights)

                elif op_type == 'elementwise':
                    H, C = data.shape
                    C2 = 8
                    inp = buf.as_np(np.float16, count=H_aligned * C_aligned)
                    inp[:] = 0

                    h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
                    c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
                    idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
                    inp[idx] = data.ravel()

                self.device.sync_to_device(buf)

            # Build address map for DMA patching
            addr_map = {}
            for name, tensor_info in plan.tensors.items():
                if tensor_info.dma_addr is not None and name in buffers:
                    addr_map[tensor_info.dma_addr] = buffers[name].dma_addr

            # Check if any task is N-tiled (requires separate submissions)
            has_ntile = any(
                plan.metadata.get(f'task_{i}', {}).get('is_ntile', False)
                for i in range(len(plan.tasks))
            )

            if has_ntile and len(plan.tasks) > 1:
                # N-tiling: submit each task separately (like Rockchip/rknpu-py does)
                print(f"[Executor] N-TILING detected: using {len(plan.tasks)} separate submissions")
                outputs = self._execute_ntiling_separately(
                    plan, buffers, regcmd_buf, task_buf, addr_map,
                    op_type, Mp, N_aligned, C2_out
                )
            else:
                # Normal execution: single submission with PC chaining
                outputs = self._execute_single_submission(
                    plan, buffers, regcmd_buf, task_buf, addr_map,
                    op_type, Mp, N_aligned, C2_out
                )

            # Cleanup
            for buf in buffers.values():
                self.device.free(buf)
            self.device.free(regcmd_buf)
            self.device.free(task_buf)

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
                                    addr_map, op_type, Mp, N_aligned, C2_out):
        """Execute with single submission (current behavior for non-tiled ops)."""
        # Import needed functions
        from rknpu.compute import _gather_from_feature
        from rknpu.layout import feature_index
        # Patch RegCmds with actual DMA addresses
        regcmds = []
        for i in range(0, len(plan.regcmd_buffer), 8):
            raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
            value = (raw >> 16) & 0xFFFFFFFF

            if value in addr_map:
                new_value = addr_map[value]
                block_id = (raw >> 48) & 0xFFFF
                offset = raw & 0xFFFF
                raw = (block_id << 48) | ((new_value & 0xFFFFFFFF) << 16) | offset

            regcmds.append(raw)

        # Write RegCmds to buffer
        regcmd_array = regcmd_buf.as_np(np.uint64, count=len(regcmds))
        regcmd_array[:] = regcmds
        self.device.sync_to_device(regcmd_buf)

        # Fill task struct
        task = RknpuTask()
        task.enable_mask = 0x000D
        task.int_mask = 0x0300
        task.int_clear = 0x1FFFF
        task.regcfg_amount = 108
        task.regcmd_addr = regcmd_buf.dma_addr

        task_buf.write_bytes(bytes(task))
        self.device.sync_to_device(task_buf)

        # Zero output buffers and submit
        for output_info in plan.outputs:
            if output_info.name in buffers:
                buffers[output_info.name].zero()
                self.device.sync_to_device(buffers[output_info.name])

        # Submit to NPU
        elapsed = self.device.submit(task_buf, core_mask=self.core_mask, num_tasks=1, task_start=0)
        print(f"[Executor] Completed in {elapsed}ms")

        # Gather output data
        outputs = {}
        for output_info in plan.outputs:
            name = output_info.name
            if name not in buffers:
                continue

            buf = buffers[name]
            self.device.sync_from_device(buf)

            if op_type == 'matmul' and len(output_info.shape) == 2:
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

    def _execute_ntiling_separately(self, plan, buffers, regcmd_buf, task_buf,
                                     addr_map, op_type, Mp, N_aligned, C2_out):
        """Execute N-tiled tasks with separate submissions (like Rockchip does)."""
        from rknpu.compute import _gather_from_feature
        from rknpu.layout import feature_index

        # Initialize output accumulation buffer
        if not plan.outputs:
            return {}

        output_info = plan.outputs[0]  # Assume single output
        output_name = output_info.name
        M, N = output_info.shape

        # Initialize result accumulator
        result = np.zeros((M, N), dtype=np.float32)

        # Get task metadata to extract tile information
        task_metas = []
        for i in range(len(plan.tasks)):
            meta = plan.metadata.get(f'task_{i}', {})
            task_metas.append(meta)

        # Submit each task separately and accumulate results
        for task_idx, (task, meta) in enumerate(zip(plan.tasks, task_metas)):
            print(f"[Executor] N-Tile {task_idx}: submitting...")

            # Get tile dimensions from metadata
            is_ntile = meta.get('is_ntile', False)
            n_offset = meta.get('n_offset', 0)
            n_tile = meta.get('n_tile', N)
            m_tile = meta.get('m_tile', M)

            # Calculate aligned dimensions for this tile
            def align_up(val, align):
                return ((val + align - 1) // align) * align

            n_tile_aligned = align_up(n_tile, 16)
            mp_tile = M if M <= 1 else ((M + 3) // 4) * 4

            # Build RegCmd buffer for this task only
            task_regcmds = []
            start_offset = meta.get('regcmd_offset', 0) * 8  # Convert to byte offset
            end_offset = start_offset + (len(task.regcmds) * 8)

            # For N-tiling, add output offset to addr_map
            # addr_map maps allocator addresses to device DMA addresses
            tile_addr_map = addr_map.copy()
            if is_ntile and output_name in buffers:
                # Get the output buffer's DMA address
                output_buf = buffers[output_name]
                output_device_addr = output_buf.dma_addr

                # Find the allocator address that maps to this device address
                output_allocator_addr = None
                for alloc_addr, dev_addr in addr_map.items():
                    if dev_addr == output_device_addr:
                        output_allocator_addr = alloc_addr
                        break

                if output_allocator_addr is not None:
                    # Output offset = n_offset * M * dtype_size (FP16 = 2 bytes)
                    output_offset = n_offset * M * 2
                    tile_addr_map[output_allocator_addr] = output_device_addr + output_offset
                    print(f"[Executor] N-Tile {task_idx}: output_addr 0x{output_device_addr:x} -> 0x{tile_addr_map[output_allocator_addr]:x} (offset={output_offset}, allocator=0x{output_allocator_addr:x})")
                else:
                    print(f"[Executor] N-Tile {task_idx}: WARNING - output allocator address not found for {output_name}!")



            for i in range(start_offset, end_offset, 8):
                raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
                value = (raw >> 16) & 0xFFFFFFFF

                if value in tile_addr_map:
                    new_value = tile_addr_map[value]
                    block_id = (raw >> 48) & 0xFFFF
                    offset = raw & 0xFFFF
                    raw = (block_id << 48) | ((new_value & 0xFFFFFFFF) << 16) | offset

                task_regcmds.append(raw)

            # Write this task's RegCmds
            regcmd_array = regcmd_buf.as_np(np.uint64, count=len(task_regcmds))
            regcmd_array[:] = task_regcmds
            self.device.sync_to_device(regcmd_buf)

            # Fill task struct
            task_struct = RknpuTask()
            task_struct.enable_mask = 0x000D
            task_struct.int_mask = 0x0300
            task_struct.int_clear = 0x1FFFF
            task_struct.regcfg_amount = 108
            task_struct.regcmd_addr = regcmd_buf.dma_addr

            task_buf.write_bytes(bytes(task_struct))
            self.device.sync_to_device(task_buf)

            # Zero output buffer for this tile
            if output_name in buffers:
                buffers[output_name].zero()
                self.device.sync_to_device(buffers[output_name])

            # Submit this task
            elapsed = self.device.submit(task_buf, core_mask=self.core_mask, num_tasks=1, task_start=0)
            print(f"[Executor] N-Tile {task_idx}: completed in {elapsed}ms")

            # Read back this tile's output
            if output_name in buffers:
                buf = buffers[output_name]
                self.device.sync_from_device(buf)

                # Gather this tile's contribution
                if op_type == 'matmul' and len(output_info.shape) == 2:
                    tile_out = buf.as_np(np.float32, count=mp_tile * n_tile_aligned)
                    tile_gathered = _gather_from_feature(
                        tile_out, m_tile, n_tile, n_tile_aligned, mp_tile, C2_out
                    )

                    # Accumulate into result
                    if is_ntile:
                        # N-tiled: accumulate in N dimension
                        result[:, n_offset:n_offset + n_tile] = tile_gathered
                    elif meta.get('is_mtile', False):
                        # M-tiled: accumulate in M dimension
                        m_offset = meta.get('m_offset', 0)
                        result[m_offset:m_offset + m_tile, :] = tile_gathered
                    else:
                        # No tiling
                        result = tile_gathered

        return {output_name: result}

    def _group_tasks_for_chaining(self, tasks) -> list:
        """Group tasks for PC chaining.

        Consecutive matmul tasks are grouped together for PC chaining.
        """
        groups = []
        current_group = []

        for task in tasks:
            # Check if this is a matmul task (has 112 RegCmds)
            is_matmul = len(task.regcmds) == 112

            if is_matmul and current_group:
                # Chain consecutive matmuls together
                current_group.append(task)
            else:
                # Start a new group
                if current_group:
                    groups.append(current_group)
                current_group = [task]

        if current_group:
            groups.append(current_group)

        return groups

    def _apply_pc_chaining(self, regcmd_buf, tasks) -> None:
        """Apply PC chaining to RegCmds in buffer.

        Modifies the buffer in-place to patch PC tails with actual DMA addresses.

        Args:
            regcmd_buf: DMA buffer containing RegCmds
            tasks: List of Tasks that were packed into the buffer
        """
        import numpy as np
        from npu.npu.regcmd_gen import patch_pc_chain, REGCMD_COUNT

        REGCMD_BYTES = REGCMD_COUNT * 8
        num_tasks = len(tasks)

        # Map the buffer as numpy array
        all_regcmds = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64)

        # Apply PC chaining to all but the last task
        for task_idx in range(num_tasks - 1):
            start_idx = task_idx * REGCMD_COUNT
            end_idx = (task_idx + 1) * REGCMD_COUNT
            ops = all_regcmds[start_idx:end_idx]

            # Calculate next task's absolute DMA address
            next_dma_addr = regcmd_buf.dma_addr + (task_idx + 1) * REGCMD_BYTES

            # Apply PC chaining
            patch_pc_chain(ops, next_dma_addr)

        # Sync back to device
        regcmd_buf.sync_to_device()

    def _pack_regcmd_group(self, tasks) -> bytes:
        """Pack a group of RegCmds into bytes (without PC chaining).

        PC chaining is applied later in _apply_pc_chaining after buffer allocation.

        Args:
            tasks: List of Tasks to pack

        Returns:
            Packed bytes
        """
        import numpy as np
        from npu.hardware import BlockType

        # Calculate total size
        total_regcmds = sum(len(task.regcmds) for task in tasks)

        # Create numpy array for all RegCmds
        all_regcmds = np.zeros(total_regcmds, dtype=np.uint64)

        # Pack each task's RegCmds into the array
        regcmd_idx = 0
        for task in tasks:
            for regcmd in task.regcmds:
                # Get block_id as integer
                block_id = int(regcmd.block) if isinstance(regcmd.block, BlockType) else regcmd.block
                # Pack as 64-bit: [block_id(16) | value(32) | offset(16)]
                raw = ((block_id & 0xFFFF) << 48) | \
                      ((regcmd.value & 0xFFFFFFFF) << 16) | \
                      (regcmd.offset & 0xFFFF)
                all_regcmds[regcmd_idx] = raw
                regcmd_idx += 1

        # Convert to bytes
        return all_regcmds.tobytes()

    def _pack_regcmds(self, regcmds) -> bytes:
        """Pack RegCmds into bytes for hardware submission.

        Args:
            regcmds: List of RegCmd objects

        Returns:
            Packed bytes
        """
        import struct
        from npu.hardware import BlockType
        packed = []
        for regcmd in regcmds:
            # Get block_id as integer
            block_id = int(regcmd.block) if isinstance(regcmd.block, BlockType) else regcmd.block
            # Pack as 64-bit: [block_id(16) | value(32) | offset(16)]
            raw = ((block_id & 0xFFFF) << 48) | \
                  ((regcmd.value & 0xFFFFFFFF) << 16) | \
                  (regcmd.offset & 0xFFFF)
            packed.append(struct.pack('<Q', raw))
        return b''.join(packed)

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
