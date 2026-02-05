#!/usr/bin/env python3
"""Unit tests for Executor and ExecPlan."""

import pytest

from npu.npu import (
    AbstractMatmulTask,
    AbstractElementwiseTask,
    TensorHandle,
    NpuGraph,
    Allocator,
    RegCmdGenerator,
)
from npu.runtime import (
    ExecPlan,
    ExecPlanBuilder,
    Executor,
    ExecResult,
    MockExecutor,
)


class TestExecPlan:
    """Tests for ExecPlan class."""

    def test_empty_plan(self):
        """Test creating empty execution plan."""
        plan = ExecPlan()

        assert len(plan.tasks) == 0
        assert plan.total_regcmds == 0
        assert plan.base_addr == 0x10000000

    def test_add_task(self):
        """Test adding tasks to plan."""
        from npu.hardware import Task, RegCmd, BlockType

        plan = ExecPlan()

        task1 = Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1)
        task2 = Task(regcmds=[], enable_mask=2, int_mask=2, int_clear=2)

        plan.add_task(task1, "matmul1")
        plan.add_task(task2, "sigmoid1")

        assert len(plan.tasks) == 2
        assert plan.tasks[0] == task1
        assert plan.tasks[1] == task2
        assert plan.metadata['task_0'] == "matmul1"
        assert plan.metadata['task_1'] == "sigmoid1"

    def test_get_task_info(self):
        """Test getting task metadata."""
        from npu.hardware import Task, RegCmd, BlockType

        plan = ExecPlan()

        regcmds = [
            RegCmd(BlockType.CNA, 0x1000, 0x08),
            RegCmd(BlockType.DPU, 0x2000, 0x40),
        ]
        task = Task(regcmds=regcmds, enable_mask=1, int_mask=1, int_clear=1)

        plan.add_task(task, "test_task")

        info = plan.get_task_info(0)

        assert info['index'] == 0
        assert info['num_regcmds'] == 2
        assert info['enable_mask'] == 1
        assert info['name'] == "test_task"

    def test_get_task_info_out_of_range(self):
        """Test getting info for invalid task index."""
        plan = ExecPlan()

        with pytest.raises(IndexError):
            plan.get_task_info(0)

    def test_pack_regcmds(self):
        """Test packing RegCmds into buffer."""
        from npu.hardware import Task, RegCmd, BlockType, make_regcmd

        plan = ExecPlan()

        regcmds = [
            make_regcmd(BlockType.CNA, 0x12345678, 0x08),
            make_regcmd(BlockType.DPU, 0xABCDEF00, 0x40),
        ]
        task = Task(regcmds=regcmds, enable_mask=1, int_mask=1, int_clear=1)

        plan.add_task(task)
        plan.pack_regcmds()

        assert len(plan.regcmd_buffer) == 2 * 8  # 2 RegCmds * 8 bytes each
        assert plan.total_regcmds == 2

    def test_repr(self):
        """Test string representation."""
        plan = ExecPlan()
        plan.regcmd_buffer = b'\x00' * 16

        repr_str = repr(plan)
        assert "tasks=0" in repr_str
        assert "regcmds=0" in repr_str
        assert "buffer_size=16B" in repr_str


class TestExecPlanBuilder:
    """Tests for ExecPlanBuilder class."""

    def test_build_matmul_plan(self):
        """Test building execution plan for matmul."""
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 128), dtype="float16", size_bytes=256)
        B = TensorHandle(name="B", shape=(128, 256), dtype="float16", size_bytes=65536)
        C = TensorHandle(name="C", shape=(1, 256), dtype="float16", size_bytes=512)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        task = AbstractMatmulTask(op_name="matmul1", M=1, K=128, N=256)
        task.inputs = [A, B]
        task.outputs = [C]

        graph.add_task(task)

        # Allocate buffers
        allocator = Allocator(base_addr=0x10000000)
        allocator.allocate(graph)

        # Build execution plan
        plan = builder.build(graph, regcmd_gen)

        # Verify plan
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 112  # CNA + DPU
        assert len(plan.regcmd_buffer) == 112 * 8
        assert plan.metadata['task_0'] == "matmul1"

    def test_build_elementwise_plan(self):
        """Test building execution plan for elementwise."""
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)

        task = AbstractElementwiseTask(op_name="relu1", op_type="ReLU", n_inputs=1, shape=(1, 64))
        task.inputs = [A]
        task.outputs = [B]

        graph.add_task(task)

        # Allocate
        allocator = Allocator()
        allocator.allocate(graph)

        # Build plan
        plan = builder.build(graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 73  # PPU
        assert plan.metadata['task_0'] == "relu1"

    def test_build_multi_task_plan(self):
        """Test building plan with multiple tasks."""
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        task1 = AbstractElementwiseTask(op_name="sigmoid1", op_type="Sigmoid", n_inputs=1, shape=(1, 64))
        task1.inputs = [A]
        task1.outputs = [B]

        task2 = AbstractElementwiseTask(op_name="tanh1", op_type="Tanh", n_inputs=1, shape=(1, 64))
        task2.inputs = [B]
        task2.outputs = [C]

        graph.add_task(task1)
        graph.add_task(task2)

        # Allocate
        allocator = Allocator()
        allocator.allocate(graph)

        # Build plan
        plan = builder.build(graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 2
        assert plan.total_regcmds == 73 + 73  # 2 PPU tasks
        assert plan.metadata['task_0'] == "sigmoid1"
        assert plan.metadata['task_1'] == "tanh1"


class TestExecutor:
    """Tests for Executor class."""

    def test_executor_creation(self):
        """Test creating executor."""
        executor = Executor()

        assert executor.poll_interval_ms == 10
        assert executor.timeout_ms == 5000

    def test_executor_custom_config(self):
        """Test executor with custom configuration."""
        executor = Executor(poll_interval_ms=5, timeout_ms=10000)

        assert executor.poll_interval_ms == 5
        assert executor.timeout_ms == 10000

    def test_execute_sync(self):
        """Test synchronous execution."""
        plan = ExecPlan()

        executor = Executor()
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert not result.pending
        assert result.tasks_completed == 0
        assert result.elapsed_ms >= 0

    def test_execute_async(self):
        """Test asynchronous execution."""
        plan = ExecPlan()

        executor = Executor()
        result = executor.execute(plan, synchronous=False)

        assert result.success
        assert result.pending
        assert result.tasks_completed == 0

    def test_execute_with_tasks(self):
        """Test execution with actual tasks."""
        from npu.hardware import Task, RegCmd, BlockType

        plan = ExecPlan()

        task1 = Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1)
        task2 = Task(regcmds=[], enable_mask=2, int_mask=2, int_clear=2)

        plan.add_task(task1, "task1")
        plan.add_task(task2, "task2")

        executor = Executor()
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 2


class TestMockExecutor:
    """Tests for MockExecutor class."""

    def test_mock_success(self):
        """Test mock executor with successful execution."""
        plan = ExecPlan()

        # Add some tasks
        from npu.hardware import Task
        for i in range(3):
            plan.add_task(Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1), f"task{i}")

        executor = MockExecutor(simulate_delay_ms=1)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 3
        assert result.elapsed_ms >= 3  # At least 3ms for 3 tasks

    def test_mock_failure(self):
        """Test mock executor with failure."""
        plan = ExecPlan()

        # Add some tasks
        from npu.hardware import Task
        for i in range(3):
            plan.add_task(Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1), f"task{i}")

        # Fail on task 1
        executor = MockExecutor(simulate_delay_ms=1, fail_on_task=1)
        result = executor.execute(plan, synchronous=True)

        assert result.failed
        assert result.tasks_completed == 1  # Only task 0 completed
        assert "Mock failure on task 1" in result.error

    def test_mock_no_delay(self):
        """Test mock executor with no delay."""
        plan = ExecPlan()

        from npu.hardware import Task
        plan.add_task(Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1))

        executor = MockExecutor(simulate_delay_ms=0)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 1


class TestExecResult:
    """Tests for ExecResult class."""

    def test_success_result(self):
        """Test successful execution result."""
        result = ExecResult(
            success=True,
            elapsed_ms=100,
            tasks_completed=5,
            error=None,
        )

        assert result.success
        assert not result.failed
        assert not result.pending
        assert result.elapsed_ms == 100
        assert result.tasks_completed == 5

    def test_failed_result(self):
        """Test failed execution result."""
        result = ExecResult(
            success=False,
            elapsed_ms=50,
            tasks_completed=2,
            error="Something went wrong",
        )

        assert not result.success
        assert result.failed
        assert result.tasks_completed == 2
        assert result.error == "Something went wrong"

    def test_pending_result(self):
        """Test pending execution result."""
        result = ExecResult(
            success=True,
            elapsed_ms=0,
            tasks_completed=0,
            error=None,
            pending=True,
        )

        assert result.success
        assert not result.failed
        assert result.pending

    def test_repr(self):
        """Test string representation."""
        result = ExecResult(
            success=True,
            elapsed_ms=100,
            tasks_completed=5,
        )

        repr_str = repr(result)
        assert "success" in repr_str
        assert "100ms" in repr_str
        assert "tasks=5" in repr_str


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
