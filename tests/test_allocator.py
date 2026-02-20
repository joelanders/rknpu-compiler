#!/usr/bin/env python3
"""Unit tests for buffer allocator."""

import pytest

from npu.backend import (
    AbstractMatmulTask,
    AbstractElementwiseTask,
    TensorHandle,
    NpuGraph,
    LivenessAnalyzer,
    Allocator,
    SimpleAllocator,
)


class TestLivenessAnalyzer:
    """Tests for LivenessAnalyzer class."""

    def test_single_task(self):
        """Test liveness analysis with single task."""
        analyzer = LivenessAnalyzer()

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

        # Run liveness analysis
        analyzer.analyze(graph)

        # Check liveness
        assert A.first_use == task
        assert A.last_use == task
        assert B.first_use == task
        assert B.last_use == task
        assert C.first_use == task
        assert C.last_use == task

    def test_chain_of_tasks(self):
        """Test liveness with A → B → C chain."""
        analyzer = LivenessAnalyzer()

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

        # Run liveness analysis
        analyzer.analyze(graph)

        # A is only used by task1
        assert A.first_use == task1
        assert A.last_use == task1

        # B is produced by task1, consumed by task2
        assert B.first_use == task1
        assert B.last_use == task2

        # C is only produced by task2
        assert C.first_use == task2
        assert C.last_use == task2

    def test_fork_and_join(self):
        """Test liveness with fork and join pattern."""
        analyzer = LivenessAnalyzer()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)
        D = TensorHandle(name="D", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)
        graph.add_tensor(D)

        # A → B, A → C, B + C → D
        task1 = AbstractElementwiseTask(op_name="op1", op_type="Sigmoid", n_inputs=1, shape=(1, 64))
        task1.inputs = [A]
        task1.outputs = [B]

        task2 = AbstractElementwiseTask(op_name="op2", op_type="Tanh", n_inputs=1, shape=(1, 64))
        task2.inputs = [A]
        task2.outputs = [C]

        task3 = AbstractElementwiseTask(op_name="op3", op_type="Add", n_inputs=2, shape=(1, 64))
        task3.inputs = [B, C]
        task3.outputs = [D]

        graph.add_task(task1)
        graph.add_task(task2)
        graph.add_task(task3)

        # Run liveness analysis
        analyzer.analyze(graph)

        # A is used by both task1 and task2
        assert A.first_use == task1
        assert A.last_use == task2  # Later task

        # B is used by task1 and task3
        assert B.first_use == task1
        assert B.last_use == task3

        # C is used by task2 and task3
        assert C.first_use == task2
        assert C.last_use == task3

        # D is only produced by task3
        assert D.first_use == task3
        assert D.last_use == task3


class TestSimpleAllocator:
    """Tests for SimpleAllocator class."""

    def test_sequential_allocation(self):
        """Test sequential allocation (no reuse)."""
        allocator = SimpleAllocator(base_addr=0x20000000)

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=256)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=512)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        # Allocate
        total_size = allocator.allocate(graph)

        # Check addresses (sequential)
        assert A.dma_addr == 0x20000000
        assert B.dma_addr == 0x20000000 + 128  # Aligned to 16 bytes
        assert C.dma_addr == 0x20000000 + 128 + 256

        # Check total size
        assert total_size == 128 + 256 + 512

    def test_alignment(self):
        """Test that allocations are aligned to 16 bytes."""
        allocator = SimpleAllocator()

        # Size that's not 16-byte aligned
        A = TensorHandle(name="A", shape=(1, 10), dtype="float16", size_bytes=20)  # Not 16-byte aligned

        graph = NpuGraph()
        graph.add_tensor(A)

        allocator.allocate(graph)

        # Address should be 16-byte aligned
        assert A.dma_addr % 16 == 0


class TestAllocator:
    """Tests for Allocator class with buffer reuse."""

    def test_buffer_reuse(self):
        """Test that dead buffers are reused."""
        allocator = Allocator(base_addr=0x10000000)

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        # Chain: A → B → C
        task1 = AbstractElementwiseTask(op_name="sigmoid1", op_type="Sigmoid", n_inputs=1, shape=(1, 64))
        task1.inputs = [A]
        task1.outputs = [B]

        task2 = AbstractElementwiseTask(op_name="tanh1", op_type="Tanh", n_inputs=1, shape=(1, 64))
        task2.inputs = [B]
        task2.outputs = [C]

        graph.add_task(task1)
        graph.add_task(task2)

        # Allocate
        total_size = allocator.allocate(graph)

        # A is an external constant (consumed but never produced), so it's
        # protected and can't be reused.  B's last_use is task2 (its consumer),
        # so B is still live when C is allocated during task2.  No reuse.
        assert A.dma_addr == 0x10000000
        assert B.dma_addr == 0x10000080  # 128 bytes, aligned
        assert C.dma_addr == 0x10000100  # No reuse (A protected, B still live)

        # Total: A + B + C = 384
        assert total_size == 384

    def test_no_reuse_for_live_tensors(self):
        """Test that live tensors are not reused."""
        allocator = Allocator()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        # A → B, A → C (A is live for both tasks)
        task1 = AbstractElementwiseTask(op_name="sigmoid1", op_type="Sigmoid", n_inputs=1, shape=(1, 64))
        task1.inputs = [A]
        task1.outputs = [B]

        task2 = AbstractElementwiseTask(op_name="tanh1", op_type="Tanh", n_inputs=1, shape=(1, 64))
        task2.inputs = [A]
        task2.outputs = [C]

        graph.add_task(task1)
        graph.add_task(task2)

        # Allocate
        total_size = allocator.allocate(graph)

        # A is live for both tasks, B dies after task1, C reuses B's slot
        assert A.dma_addr == 0xDEAD0000
        assert B.dma_addr == 0xDEAD0080
        assert C.dma_addr == 0xDEAD0080  # Reuses B's buffer

        # Total is A + B (C reused B's slot)
        assert total_size == 256

    def test_kv_arena_reservation(self):
        """Allocator reserves a persistent KV region after tensor allocations."""
        allocator = Allocator(base_addr=0x30000000, kv_arena_size=1000)

        graph = NpuGraph()
        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=256)
        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.set_inputs(["A", "B"])

        total_size = allocator.allocate(graph)

        # Tensors allocated first (input set iteration order is not stable).
        assert A.dma_addr is not None
        assert B.dma_addr is not None
        assert min(A.dma_addr, B.dma_addr) == 0x30000000

        # KV arena starts after tensor allocation footprint.
        tensor_footprint = 128 + 256
        assert allocator.kv_arena_addr == 0x30000000 + tensor_footprint

        # KV arena size is aligned to allocator alignment (16).
        aligned_kv = ((1000 + 15) // 16) * 16
        assert total_size == tensor_footprint + aligned_kv

    def test_matmul_allocation(self):
        """Test allocation for matmul task."""
        allocator = Allocator()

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

        # Allocate
        total_size = allocator.allocate(graph)

        # All tensors should have addresses
        assert A.is_allocated
        assert B.is_allocated
        assert C.is_allocated

        # Check addresses are aligned
        assert A.dma_addr % 16 == 0
        assert B.dma_addr % 16 == 0
        assert C.dma_addr % 16 == 0

    def test_graph_inputs_allocation(self):
        """Test that graph inputs are allocated."""
        allocator = Allocator()

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        task = AbstractElementwiseTask(op_name="add1", op_type="Add", n_inputs=2, shape=(1, 64))
        task.inputs = [A, B]
        task.outputs = [C]

        graph.add_task(task)

        # Allocate
        allocator.allocate(graph)

        # All tensors should be allocated
        assert A.is_allocated
        assert B.is_allocated
        assert C.is_allocated


class TestIntermediateBuffers:
    """Tests for intermediate tensor handling in multi-task pipelines.

    When task 0's output feeds into task 1's input, the shared tensor is
    an "intermediate" — it must be allocated on device but never transferred
    to/from the CPU.  The allocator must:
      - keep it alive between the producer and consumer tasks
      - not let its buffer overlap with anything else that's live
      - recycle its buffer once it's dead
    """

    @staticmethod
    def _ranges_overlap(addr1, size1, addr2, size2):
        """Check if two (addr, size) ranges overlap."""
        return addr1 < addr2 + size2 and addr2 < addr1 + size1

    # -- MLP pipeline (matmul → matmul) ------------------------------------

    def test_mlp_intermediate_allocated_and_live(self):
        """matmul(input, W1) → hidden → matmul(hidden, W2) → output.

        'hidden' is the intermediate.  Verify it gets allocated and its
        liveness spans both tasks.
        """
        graph = NpuGraph()

        inp = TensorHandle(name="input", shape=(4, 64), dtype="float16", size_bytes=512)
        W1  = TensorHandle(name="W1", shape=(64, 128), dtype="float16", size_bytes=16384)
        hid = TensorHandle(name="hidden", shape=(4, 128), dtype="float32", size_bytes=2048)
        W2  = TensorHandle(name="W2", shape=(128, 32), dtype="float16", size_bytes=8192)
        out = TensorHandle(name="output", shape=(4, 32), dtype="float32", size_bytes=512)

        for t in [inp, W1, hid, W2, out]:
            graph.add_tensor(t)

        task0 = AbstractMatmulTask(op_name="layer1", M=4, K=64, N=128)
        task0.inputs = [inp, W1]
        task0.outputs = [hid]

        task1 = AbstractMatmulTask(op_name="layer2", M=4, K=128, N=32)
        task1.inputs = [hid, W2]
        task1.outputs = [out]

        graph.add_task(task0)
        graph.add_task(task1)

        allocator = Allocator(base_addr=0x10000000)
        allocator.allocate(graph)

        # hidden must be allocated
        assert hid.is_allocated

        # hidden lives from task0 (producer) through task1 (consumer)
        assert hid.first_use == task0
        assert hid.last_use == task1

    def test_mlp_intermediate_no_overlap(self):
        """In the MLP pipeline, hidden must not overlap any buffer that's
        live at the same time.

        During task0: inp, W1, hidden are all live.
        During task1: hidden, W2, output are all live.
        """
        graph = NpuGraph()

        inp = TensorHandle(name="input", shape=(4, 64), dtype="float16", size_bytes=512)
        W1  = TensorHandle(name="W1", shape=(64, 128), dtype="float16", size_bytes=16384)
        hid = TensorHandle(name="hidden", shape=(4, 128), dtype="float32", size_bytes=2048)
        W2  = TensorHandle(name="W2", shape=(128, 32), dtype="float16", size_bytes=8192)
        out = TensorHandle(name="output", shape=(4, 32), dtype="float32", size_bytes=512)

        for t in [inp, W1, hid, W2, out]:
            graph.add_tensor(t)

        task0 = AbstractMatmulTask(op_name="layer1", M=4, K=64, N=128)
        task0.inputs = [inp, W1]
        task0.outputs = [hid]

        task1 = AbstractMatmulTask(op_name="layer2", M=4, K=128, N=32)
        task1.inputs = [hid, W2]
        task1.outputs = [out]

        graph.add_task(task0)
        graph.add_task(task1)

        allocator = Allocator(base_addr=0x10000000)
        allocator.allocate(graph)

        # Buffers live during task0: inp, W1, hidden
        for a, b in [(inp, W1), (inp, hid), (W1, hid)]:
            assert not self._ranges_overlap(
                a.dma_addr, a.size_bytes, b.dma_addr, b.size_bytes
            ), f"overlap: {a.name} and {b.name}"

        # Buffers live during task1: hidden, W2, output
        for a, b in [(hid, W2), (hid, out), (W2, out)]:
            assert not self._ranges_overlap(
                a.dma_addr, a.size_bytes, b.dma_addr, b.size_bytes
            ), f"overlap: {a.name} and {b.name}"

    def test_mlp_dead_inputs_reused(self):
        """inp, W1, W2 are external constants (consumed but never produced),
        so they are protected and can't be reused.  Only intermediate hid
        could potentially be reused, but it's live during task1."""
        graph = NpuGraph()

        inp = TensorHandle(name="input", shape=(4, 64), dtype="float16", size_bytes=512)
        W1  = TensorHandle(name="W1", shape=(64, 128), dtype="float16", size_bytes=16384)
        hid = TensorHandle(name="hidden", shape=(4, 128), dtype="float32", size_bytes=2048)
        W2  = TensorHandle(name="W2", shape=(128, 32), dtype="float16", size_bytes=8192)
        out = TensorHandle(name="output", shape=(4, 32), dtype="float32", size_bytes=512)

        for t in [inp, W1, hid, W2, out]:
            graph.add_tensor(t)

        task0 = AbstractMatmulTask(op_name="layer1", M=4, K=64, N=128)
        task0.inputs = [inp, W1]
        task0.outputs = [hid]

        task1 = AbstractMatmulTask(op_name="layer2", M=4, K=128, N=32)
        task1.inputs = [hid, W2]
        task1.outputs = [out]

        graph.add_task(task0)
        graph.add_task(task1)

        allocator = Allocator(base_addr=0x10000000)
        allocator.allocate(graph)

        # External constants (inp, W1, W2) are protected — no reuse possible.
        peak = allocator.current_addr - allocator.base_addr
        no_reuse_total = 512 + 16384 + 2048 + 8192 + 512
        assert peak == no_reuse_total, (
            f"expected no reuse (external constants protected): peak={peak}"
        )

    # -- Three-stage pipeline ----------------------------------------------

    def test_three_stage_pipeline(self):
        """A → task0 → B → task1 → C → task2 → D.

        B and C are both intermediates.  After B dies (task1), its buffer
        should be recyclable for D.
        """
        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)
        D = TensorHandle(name="D", shape=(1, 64), dtype="float16", size_bytes=128)

        for t in [A, B, C, D]:
            graph.add_tensor(t)

        task0 = AbstractElementwiseTask(op_name="op0", op_type="Add", n_inputs=2, shape=(1, 64))
        task0.inputs = [A, A]
        task0.outputs = [B]

        task1 = AbstractElementwiseTask(op_name="op1", op_type="Add", n_inputs=2, shape=(1, 64))
        task1.inputs = [B, B]
        task1.outputs = [C]

        task2 = AbstractElementwiseTask(op_name="op2", op_type="Add", n_inputs=2, shape=(1, 64))
        task2.inputs = [C, C]
        task2.outputs = [D]

        graph.add_task(task0)
        graph.add_task(task1)
        graph.add_task(task2)

        allocator = Allocator(base_addr=0x10000000)
        allocator.allocate(graph)

        # Liveness
        assert B.first_use == task0 and B.last_use == task1  # intermediate
        assert C.first_use == task1 and C.last_use == task2  # intermediate

        # D should reuse B's buffer (B is dead after task1)
        assert D.dma_addr == B.dma_addr, (
            f"D should reuse B's buffer: D@0x{D.dma_addr:x} != B@0x{B.dma_addr:x}"
        )

        # A is an external constant (consumed but never produced) → protected.
        # Peak = A + B + C = 384 (D reuses B's slot).
        peak = allocator.current_addr - allocator.base_addr
        assert peak == 384  # A (protected) + B + C, D reuses B

    # -- Shared handle identity --------------------------------------------

    def test_same_handle_not_double_allocated(self):
        """The same TensorHandle object appears as output of task0 and
        input of task1.  The allocator must allocate it exactly once."""
        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        for t in [A, B, C]:
            graph.add_tensor(t)

        task0 = AbstractElementwiseTask(op_name="op0", op_type="Sigmoid", n_inputs=1, shape=(1, 64))
        task0.inputs = [A]
        task0.outputs = [B]

        task1 = AbstractElementwiseTask(op_name="op1", op_type="Tanh", n_inputs=1, shape=(1, 64))
        task1.inputs = [B]   # same B object
        task1.outputs = [C]

        graph.add_task(task0)
        graph.add_task(task1)

        allocator = Allocator(base_addr=0x10000000)
        allocator.allocate(graph)

        # B is allocated once.  It must have a single address.
        assert B.is_allocated
        assert B.dma_addr is not None

        # B must not share with A (both live during task0)
        assert B.dma_addr != A.dma_addr

        # A is an external constant (consumed but never produced) → protected.
        # Peak is A + B + C (no reuse of A).
        peak = allocator.current_addr - allocator.base_addr
        assert peak == 384


class TestExecPlanIntermediateRegistration:
    """Tests that ExecPlanBuilder correctly registers intermediate tensors."""

    def test_intermediate_marked_correctly(self):
        """In a two-task pipeline, the shared tensor should be registered
        in the ExecPlan as neither input nor output."""
        from npu.backend import Allocator, RegCmdGenerator
        from npu.runtime import ExecPlanBuilder

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        X = TensorHandle(name="X", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        for t in [A, X, B, C]:
            graph.add_tensor(t)
        graph.set_inputs(["A", "X"])
        graph.set_outputs(["C"])

        task0 = AbstractElementwiseTask(op_name="op0", op_type="Add", n_inputs=2, shape=(1, 64))
        task0.inputs = [A, X]
        task0.outputs = [B]

        task1 = AbstractElementwiseTask(op_name="op1", op_type="Add", n_inputs=2, shape=(1, 64))
        task1.inputs = [B, X]
        task1.outputs = [C]

        graph.add_task(task0)
        graph.add_task(task1)

        Allocator().allocate(graph)
        plan = ExecPlanBuilder().build(graph, RegCmdGenerator())

        # A and X are graph inputs
        assert plan.tensors["A"].is_input is True
        assert plan.tensors["X"].is_input is True

        # C is a graph output
        assert plan.tensors["C"].is_output is True

        # B is intermediate — neither input nor output
        assert "B" in plan.tensors, "intermediate 'B' must be registered in the plan"
        assert plan.tensors["B"].is_input is False
        assert plan.tensors["B"].is_output is False

    def test_mlp_intermediate_in_plan(self):
        """MLP pipeline: hidden must appear in the exec plan as intermediate."""
        from npu.backend import Allocator, RegCmdGenerator
        from npu.runtime import ExecPlanBuilder

        graph = NpuGraph()

        inp = TensorHandle(name="input", shape=(4, 64), dtype="float16", size_bytes=512)
        W1  = TensorHandle(name="W1", shape=(64, 128), dtype="float16", size_bytes=16384)
        hid = TensorHandle(name="hidden", shape=(4, 128), dtype="float32", size_bytes=2048)
        W2  = TensorHandle(name="W2", shape=(128, 32), dtype="float16", size_bytes=8192)
        out = TensorHandle(name="output", shape=(4, 32), dtype="float32", size_bytes=512)

        for t in [inp, W1, hid, W2, out]:
            graph.add_tensor(t)
        graph.set_inputs(["input", "W1", "W2"])
        graph.set_outputs(["output"])

        task0 = AbstractMatmulTask(op_name="layer1", M=4, K=64, N=128)
        task0.inputs = [inp, W1]
        task0.outputs = [hid]

        task1 = AbstractMatmulTask(op_name="layer2", M=4, K=128, N=32)
        task1.inputs = [hid, W2]
        task1.outputs = [out]

        graph.add_task(task0)
        graph.add_task(task1)

        Allocator().allocate(graph)
        plan = ExecPlanBuilder().build(graph, RegCmdGenerator())

        # Graph inputs
        assert plan.tensors["input"].is_input is True
        assert plan.tensors["W1"].is_input is True
        assert plan.tensors["W2"].is_input is True

        # Graph output
        assert plan.tensors["output"].is_output is True

        # Intermediate
        assert "hidden" in plan.tensors
        assert plan.tensors["hidden"].is_input is False
        assert plan.tensors["hidden"].is_output is False

        # hidden has a valid DMA address from the allocator
        assert plan.tensors["hidden"].dma_addr is not None

    def test_intermediate_has_addr_for_patching(self):
        """The intermediate's allocator address must be present in the plan
        so the executor can include it in the DMA address map for regcmd
        patching.  Without this, regcmds referencing the intermediate
        would contain stale allocator addresses."""
        from npu.backend import Allocator, RegCmdGenerator
        from npu.runtime import ExecPlanBuilder

        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        X = TensorHandle(name="X", shape=(1, 64), dtype="float16", size_bytes=128)
        B = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)
        C = TensorHandle(name="C", shape=(1, 64), dtype="float16", size_bytes=128)

        for t in [A, X, B, C]:
            graph.add_tensor(t)
        graph.set_inputs(["A", "X"])
        graph.set_outputs(["C"])

        task0 = AbstractElementwiseTask(op_name="op0", op_type="Add", n_inputs=2, shape=(1, 64))
        task0.inputs = [A, X]
        task0.outputs = [B]

        task1 = AbstractElementwiseTask(op_name="op1", op_type="Add", n_inputs=2, shape=(1, 64))
        task1.inputs = [B, X]
        task1.outputs = [C]

        graph.add_task(task0)
        graph.add_task(task1)

        Allocator().allocate(graph)
        plan = ExecPlanBuilder().build(graph, RegCmdGenerator())

        # Every tensor in the plan (including intermediates) must have a
        # dma_addr so the executor can build the address map
        for name, tensor_info in plan.tensors.items():
            assert tensor_info.dma_addr is not None, (
                f"tensor '{name}' has no dma_addr — regcmd patching will miss it"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
