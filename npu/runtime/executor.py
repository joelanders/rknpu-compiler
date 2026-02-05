# SPDX-License-Identifier: GPL-3.0-or-later
"""Executor: executes ExecPlans on the NPU."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable
import time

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
    """
    poll_interval_ms: int = 10  # Poll every 10ms
    timeout_ms: int = 5000  # 5 second default timeout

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
        """Execute plan synchronously.

        Args:
            plan: ExecPlan to execute

        Returns:
            ExecResult with execution status
        """
        start_time = time.time()

        # TODO: Submit plan to NPU driver
        # For now, simulate execution
        print(f"[Executor] Executing plan with {len(plan.tasks)} tasks")

        for i, task in enumerate(plan.tasks):
            task_name = plan.metadata.get(f'task_{i}', f'task_{i}')
            print(f"[Executor] Task {i}: {task_name} ({len(task.regcmds)} RegCmds)")

            # Simulate execution time
            time.sleep(0.001)  # 1ms per task (simulation)

        elapsed_ms = int((time.time() - start_time) * 1000)

        return ExecResult(
            success=True,
            elapsed_ms=elapsed_ms,
            tasks_completed=len(plan.tasks),
            error=None,
        )

    def _execute_async(self, plan: 'ExecPlan') -> 'ExecResult':
        """Execute plan asynchronously.

        Args:
            plan: ExecPlan to execute

        Returns:
            ExecResult (immediately, without waiting)
        """
        # TODO: Submit to NPU driver and return immediately
        print(f"[Executor] Submitted async plan with {len(plan.tasks)} tasks")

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
        # For now, simulate waiting
        print(f"[Executor] Waiting for completion (timeout={timeout_ms}ms)")

        while elapsed_ms < timeout_ms:
            time.sleep(self.poll_interval_ms / 1000.0)
            elapsed_ms = int((time.time() - start_time) * 1000)

            # Simulate completion after 50ms
            if elapsed_ms >= 50:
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
    """
    success: bool
    elapsed_ms: int
    tasks_completed: int
    error: str | None = None
    pending: bool = False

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


@dataclass
class MockExecutor(Executor):
    """Mock executor for testing.

    Simulates NPU execution without actually calling the driver.
    Useful for unit tests and development.
    """

    def __init__(self, simulate_delay_ms: int = 1, fail_on_task: int | None = None):
        """Initialize mock executor.

        Args:
            simulate_delay_ms: Simulated execution time per task (ms)
            fail_on_task: If set, fail on this task index (for testing error handling)
        """
        super().__init__()
        self.simulate_delay_ms = simulate_delay_ms
        self.fail_on_task = fail_on_task

    def _execute_sync(self, plan: 'ExecPlan') -> 'ExecResult':
        """Execute plan synchronously (mock).

        Args:
            plan: ExecPlan to execute

        Returns:
            ExecResult with execution status
        """
        start_time = time.time()

        for i, task in enumerate(plan.tasks):
            # Simulate failure if configured
            if self.fail_on_task is not None and i == self.fail_on_task:
                return ExecResult(
                    success=False,
                    elapsed_ms=int((time.time() - start_time) * 1000),
                    tasks_completed=i,
                    error=f"Mock failure on task {i}",
                )

            # Simulate execution delay
            time.sleep(self.simulate_delay_ms / 1000.0)

        elapsed_ms = int((time.time() - start_time) * 1000)

        return ExecResult(
            success=True,
            elapsed_ms=elapsed_ms,
            tasks_completed=len(plan.tasks),
            error=None,
        )
