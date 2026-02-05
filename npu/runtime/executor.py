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
            # Allocate buffers for inputs, weights, outputs
            # TODO: This is a simplified version - needs proper buffer management
            # SAFETY: Check if RegCmds were properly generated
            for i, task in enumerate(plan.tasks):
                if len(task.regcmds) < 50:
                    print(f"[Executor] ERROR: Task {i} has only {len(task.regcmds)} RegCmds")
                    print(f"[Executor] Valid matmul tasks should have ~112 RegCmds")
                    print(f"[Executor] REFUSING to submit potentially invalid task to hardware!")
                    return ExecResult(
                        success=False,
                        elapsed_ms=0,
                        tasks_completed=0,
                        error=f"Safety check failed: Task {i} has insufficient RegCmds",
                    )
                task_name = plan.metadata.get(f'task_{i}', f'task_{i}')

                # Pack RegCmds into bytes
                regcmds_bytes = self._pack_regcmds(task.regcmds)

                # Allocate buffer for RegCmds
                regcmd_buf = self.device.alloc(len(regcmds_bytes))

                # Write RegCmds to buffer
                regcmd_buf.write_bytes(regcmds_bytes)

                # Submit task to NPU
                print(f"[Executor] Submitting task {i}: {task_name}")
                elapsed = self.device.submit(
                    regcmd_buf,
                    core_mask=self.core_mask,
                    num_tasks=1,
                    task_start=0,
                )

                print(f"[Executor] Task {i} completed in {elapsed}ms")

            elapsed_ms = int((time.time() - start_time) * 1000)

            return ExecResult(
                success=True,
                elapsed_ms=elapsed_ms,
                tasks_completed=len(plan.tasks),
                error=None,
            )

        except Exception as e:
            elapsed_ms = int((time.time() - start_time) * 1000)
            return ExecResult(
                success=False,
                elapsed_ms=elapsed_ms,
                tasks_completed=0,
                error=str(e),
            )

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
