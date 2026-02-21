#!/usr/bin/env python3
"""Unit tests for Executor and ExecPlan."""

import pytest

from npu.backend import (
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
)


class TestExecPlan:
    """Tests for ExecPlan class."""

    def test_empty_plan(self):
        """Test creating empty execution plan."""
        plan = ExecPlan()

        assert len(plan.tasks) == 0
        assert plan.total_regcmds == 0
        assert plan.base_addr == 0xDEAD0000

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
        assert plan.metadata['task_0']['name'] == "matmul1"

    def test_build_elementwise_plan(self):
        """Test building execution plan for elementwise."""
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        task = AbstractElementwiseTask(op_name="add1", op_type="Add", n_inputs=2, shape=(1, 64))
        task.inputs = [A, B]
        task.outputs = [C]

        graph.add_task(task)

        # Allocate
        allocator = Allocator()
        allocator.allocate(graph)

        # Build plan
        plan = builder.build(graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 74  # EW (DPU + DPU_RDMA)
        assert plan.metadata['task_0']['name'] == "add1"

    def test_build_multi_task_plan(self):
        """Test building plan with multiple tasks."""
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)
        D = TensorHandle(name="D", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)
        graph.add_tensor(D)

        task1 = AbstractElementwiseTask(op_name="add1", op_type="Add", n_inputs=2, shape=(1, 64))
        task1.inputs = [A, B]
        task1.outputs = [C]

        task2 = AbstractElementwiseTask(op_name="add2", op_type="Add", n_inputs=2, shape=(1, 64))
        task2.inputs = [B, C]
        task2.outputs = [D]

        graph.add_task(task1)
        graph.add_task(task2)

        # Allocate
        allocator = Allocator()
        allocator.allocate(graph)

        # Build plan
        plan = builder.build(graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 2
        assert plan.total_regcmds == 74 + 74  # 2 EW tasks
        assert plan.metadata['task_0']['name'] == "add1"
        assert plan.metadata['task_1']['name'] == "add2"


class TestExecutor:
    """Tests for Executor class."""

    def test_executor_creation(self):
        """Test creating executor."""
        executor = Executor(use_real_hardware=False)

        assert executor.poll_interval_ms == 10
        assert executor.timeout_ms == 5000

    def test_executor_custom_config(self):
        """Test executor with custom configuration."""
        executor = Executor(use_real_hardware=False, poll_interval_ms=5, timeout_ms=10000)

        assert executor.poll_interval_ms == 5
        assert executor.timeout_ms == 10000

    def test_execute_sync(self):
        """Test synchronous execution."""
        plan = ExecPlan()

        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert not result.pending
        assert result.tasks_completed == 0
        assert result.elapsed_ms >= 0

    def test_execute_async_compat(self):
        """synchronous= kwarg is accepted but ignored (always sync)."""
        plan = ExecPlan()

        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=False)

        assert result.success
        assert not result.pending
        assert result.tasks_completed == 0

    def test_execute_with_tasks(self):
        """Test execution with actual tasks - requires valid RegCmds for real hardware."""
        from npu.hardware import Task, RegCmd, BlockType

        plan = ExecPlan()

        # Create tasks with enough RegCmds to pass safety check
        # Real hardware requires valid RegCmds, so we create minimal valid ones
        task1 = Task(regcmds=[
            RegCmd(BlockType.DPU, 0x1000, 0x00),
            RegCmd(BlockType.DPU, 0x1000, 0x08),
            RegCmd(BlockType.DPU, 0x1000, 0x10),
            RegCmd(BlockType.DPU, 0x1000, 0x18),
            RegCmd(BlockType.DPU, 0x1000, 0x20),
        ] * 20, enable_mask=1, int_mask=1, int_clear=1)  # 100 RegCmds total
        task2 = Task(regcmds=[
            RegCmd(BlockType.DPU, 0x2000, 0x00),
            RegCmd(BlockType.DPU, 0x2000, 0x08),
            RegCmd(BlockType.DPU, 0x2000, 0x10),
            RegCmd(BlockType.DPU, 0x2000, 0x18),
            RegCmd(BlockType.DPU, 0x2000, 0x20),
        ] * 20, enable_mask=2, int_mask=2, int_clear=2)  # 100 RegCmds total

        plan.add_task(task1, "task1")
        plan.add_task(task2, "task2")

        executor = Executor(use_real_hardware=False)  # Use mock mode
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 2


class TestExecutorMockMode:
    """Tests for Executor in mock mode (device=None)."""

    def test_mock_success(self):
        """Test executor in mock mode with successful execution."""
        plan = ExecPlan()

        # Add some tasks
        from npu.hardware import Task
        for i in range(3):
            plan.add_task(Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1), f"task{i}")

        executor = Executor(use_real_hardware=False)  # Mock mode
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 3

    def test_mock_no_delay(self):
        """Test executor in mock mode."""
        plan = ExecPlan()

        from npu.hardware import Task
        plan.add_task(Task(regcmds=[], enable_mask=1, int_mask=1, int_clear=1))

        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 1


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
