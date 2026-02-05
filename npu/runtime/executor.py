# SPDX-License-Identifier: GPL-3.0-or-later
"""Executor: executes ExecPlans on the NPU using rknpu-py's Device."""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING
import time
import numpy as np

# Import rknpu-py's Device for real hardware execution
import sys
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))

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
                from rknpu import Device
                self.device = Device()  # Device opens in __init__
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

    def execute(self, plan: 'ExecPlan', synchronous: bool = True) -> 'ExecResult':
        """Execute an ExecPlan.

        Args:
            plan: ExecPlan to execute
            synchronous: If True, wait for completion; if False, return immediately

        Returns:
            ExecResult with execution status
        """
        if synchronous:
            return self._execute_sync(plan)
        else:
            return self._execute_async(plan)

    def _execute_sync(self, plan: 'ExecPlan') -> 'ExecResult':
        """Execute plan synchronously on real hardware.

        Args:
            plan: ExecPlan to execute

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
            )

        # Real hardware execution
        print(f"[Executor] REAL HARDWARE EXECUTION: {len(plan.tasks)} tasks")
        print(f"[Executor] WARNING: Real hardware execution requires VALID RegCmds!")
        print(f"[Executor] Invalid RegCmds can crash the system!")

        try:
            # Group tasks for PC chaining
            task_groups = self._group_tasks_for_chaining(plan.tasks)

            total_completed = 0
            for group_idx, task_group in enumerate(task_groups):
                num_tasks = len(task_group)

                # SAFETY: Check if RegCmds were properly generated
                for i, task in enumerate(task_group):
                    if len(task.regcmds) < 50:
                        print(f"[Executor] ERROR: Task {i} in group {group_idx} has only {len(task.regcmds)} RegCmds")
                        print(f"[Executor] Valid matmul tasks should have ~112 RegCmds")
                        print(f"[Executor] REFUSING to submit potentially invalid task to hardware!")
                        return ExecResult(
                            success=False,
                            elapsed_ms=0,
                            tasks_completed=total_completed,
                            error=f"Safety check failed: Task has insufficient RegCmds",
                        )

                # Pack all RegCmds into a single buffer
                all_regcmds_bytes = self._pack_regcmd_group(task_group)

                # Allocate buffer for RegCmds
                regcmd_buf = self.device.alloc(len(all_regcmds_bytes))

                # Write RegCmds to buffer
                regcmd_buf.write_bytes(all_regcmds_bytes)

                # Apply PC chaining using actual DMA address
                if len(task_group) > 1:
                    self._apply_pc_chaining(regcmd_buf, task_group)

                # Submit tasks to NPU
                if num_tasks == 1:
                    task_name = plan.metadata.get(f'task_{total_completed}', f'task_{total_completed}')
                    print(f"[Executor] Submitting single task: {task_name}")
                else:
                    print(f"[Executor] Submitting PC-chained group of {num_tasks} tasks")

                elapsed = self.device.submit(
                    regcmd_buf,
                    core_mask=self.core_mask,
                    num_tasks=num_tasks,
                    task_start=0,
                )

                print(f"[Executor] Group {group_idx} completed in {elapsed}ms")
                total_completed += num_tasks

            elapsed_ms = int((time.time() - start_time) * 1000)

            return ExecResult(
                success=True,
                elapsed_ms=elapsed_ms,
                tasks_completed=total_completed,
                error=None,
            )

        except Exception as e:
            elapsed_ms = int((time.time() - start_time) * 1000)
            import traceback
            traceback.print_exc()
            return ExecResult(
                success=False,
                elapsed_ms=elapsed_ms,
                tasks_completed=0,
                error=str(e),
            )

    def _group_tasks_for_chaining(self, tasks) -> list:
        """Group tasks for PC chaining.

        Consecutive matmul tasks with matching tile characteristics are
        grouped together for PC chaining.

        Args:
            tasks: List of Tasks from ExecPlan

        Returns:
            List of task groups (each group is a list of Tasks)
        """
        groups = []
        current_group = []

        for task in tasks:
            # Check if this is a matmul task (has 112 RegCmds)
            is_matmul = len(task.regcmds) == 112

            if is_matmul and current_group:
                # Check if we can chain with the previous task
                # For now, chain consecutive matmuls together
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
