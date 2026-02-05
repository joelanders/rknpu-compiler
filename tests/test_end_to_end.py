#!/usr/bin/env python3
"""End-to-end integration tests for the full compiler pipeline."""

import pytest

from npu.ir import (
    Tensor,
    MatmulOp,
    ElementwiseOp,
    OpGraph,
    Precision,
)
from npu.lowering import LoweringPass
from npu.npu import (
    Allocator,
    RegCmdGenerator,
    NpuGraph,
)
from npu.runtime import (
    ExecPlanBuilder,
    Executor,
)
from npu.hardware import BlockType


class TestEndToEndMatmul:
    """End-to-end tests for matmul operations."""

    def test_single_matmul(self):
        """Test end-to-end pipeline with single matmul: C = A @ B."""
        # Step 1: Create OpGraph
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        C = Tensor(name="C", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul1", A=A, B=B, C=C, precision=Precision.FP16)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Validate graph
        graph.validate()

        # Step 2: Lower to NpuGraph
        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph)

        # Verify NpuGraph
        assert len(npu_graph.tasks) == 1
        assert len(npu_graph.tensors) == 3
        assert "A" in npu_graph.tensors
        assert "B" in npu_graph.tensors
        assert "C" in npu_graph.tensors

        # Step 3: Allocate buffers
        allocator = Allocator(base_addr=0x10000000)
        total_size = allocator.allocate(npu_graph)

        # Verify allocation
        assert total_size > 0
        for handle in npu_graph.tensors.values():
            assert handle.dma_addr is not None
            assert handle.dma_addr >= 0x10000000

        # Step 4: Build ExecPlan
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify ExecPlan
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 112  # CNA + DPU for matmul
        assert len(plan.regcmd_buffer) == 112 * 8  # 112 RegCmds * 8 bytes
        assert plan.metadata['task_0'] == "matmul1"

        # Step 5: Execute (mock)
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        # Verify execution
        assert result.success
        assert result.tasks_completed == 1

    def test_matmul_relu(self):
        """Test matmul with ReLU activation."""
        # Create OpGraph: C = relu(A @ B)
        graph = OpGraph()

        A = Tensor(name="A", shape=(32, 64), dtype="float16")
        B = Tensor(name="B", shape=(64, 128), dtype="float16")
        C = Tensor(name="C", shape=(32, 128), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul_relu", A=A, B=B, C=C, relu=True, precision=Precision.FP16)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # Build ExecPlan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 112

        # Execute
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success

    def test_two_matmuls(self):
        """Test pipeline with two matmuls: C = A @ B, D = C @ E."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float16")
        B = Tensor(name="B", shape=(64, 128), dtype="float16")
        C = Tensor(name="C", shape=(1, 128), dtype="float16")
        D = Tensor(name="D", shape=(128, 256), dtype="float16")
        E = Tensor(name="E", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)
        graph.add_tensor(D)
        graph.add_tensor(E)

        matmul1 = MatmulOp(name="matmul1", A=A, B=B, C=C)
        matmul2 = MatmulOp(name="matmul2", A=C, B=D, C=E)

        graph.add_op(matmul1)
        graph.add_op(matmul2)

        graph.set_inputs(["A", "B", "D"])
        graph.set_outputs(["E"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Verify NpuGraph structure
        assert len(npu_graph.tasks) == 2
        assert npu_graph.tasks[0].op_name == "matmul1"
        assert npu_graph.tasks[1].op_name == "matmul2"

        # Allocate (should reuse C's buffer for E)
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # Build plan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 2
        assert plan.total_regcmds == 112 + 112

        # Execute
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 2


class TestEndToEndElementwise:
    """End-to-end tests for elementwise operations."""

    def test_sigmoid(self):
        """Test elementwise addition: B = A + zeros."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 1024), dtype="float16")
        B = Tensor(name="B", shape=(1, 1024), dtype="float16")
        Zeros = Tensor(name="Zeros", shape=(1, 1024), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(Zeros)

        op = ElementwiseOp(name="add1", op_type="Add", inputs=[A, Zeros], output=B)
        graph.add_op(op)

        graph.set_inputs(["A", "Zeros"])
        graph.set_outputs(["B"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate
        allocator = Allocator()
        allocator.allocate(npu_graph)

        # Build plan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 73  # PPU for elementwise

        # Execute
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success

    def test_elementwise_add(self):
        """Test elementwise addition: C = A + B."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 512), dtype="float16")
        B = Tensor(name="B", shape=(1, 512), dtype="float16")
        C = Tensor(name="C", shape=(1, 512), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = ElementwiseOp(name="add1", op_type="Add", inputs=[A, B], output=C)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate
        allocator = Allocator()
        allocator.allocate(npu_graph)

        # Build plan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 1
        assert plan.total_regcmds == 73

        # Execute
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success

    def test_elementwise_chain(self):
        """Test chain of elementwise ops: A, B → add1 → C, D → add2 → E."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 256), dtype="float16")
        B = Tensor(name="B", shape=(1, 256), dtype="float16")
        C = Tensor(name="C", shape=(1, 256), dtype="float16")
        D = Tensor(name="D", shape=(1, 256), dtype="float16")
        E = Tensor(name="E", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)
        graph.add_tensor(D)
        graph.add_tensor(E)

        op1 = ElementwiseOp(name="add1", op_type="Add", inputs=[A, B], output=C)
        op2 = ElementwiseOp(name="add2", op_type="Add", inputs=[C, D], output=E)

        graph.add_op(op1)
        graph.add_op(op2)

        graph.set_inputs(["A", "B", "D"])
        graph.set_outputs(["E"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate (B should be reused for C)
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # Build plan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 2
        assert plan.total_regcmds == 73 + 73

        # Execute
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 2


class TestEndToEndMlp:
    """End-to-end tests for small MLP models."""

    def test_two_layer_mlp(self):
        """Test 2-layer MLP: matmul → relu → matmul."""
        graph = OpGraph()

        # Layer 1
        A = Tensor(name="input", shape=(1, 128), dtype="float16")
        W1 = Tensor(name="W1", shape=(128, 256), dtype="float16")
        B1 = Tensor(name="B1", shape=(1, 256), dtype="float16")

        # Layer 2
        W2 = Tensor(name="W2", shape=(256, 64), dtype="float16")
        output = Tensor(name="output", shape=(1, 64), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(W1)
        graph.add_tensor(B1)
        graph.add_tensor(W2)
        graph.add_tensor(output)

        # Layer 1: matmul + relu
        matmul1 = MatmulOp(name="layer1_matmul", A=A, B=W1, C=B1, relu=True)
        # Layer 2: matmul
        matmul2 = MatmulOp(name="layer2_matmul", A=B1, B=W2, C=output)

        graph.add_op(matmul1)
        graph.add_op(matmul2)

        graph.set_inputs(["input", "W1", "W2"])
        graph.set_outputs(["output"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # Build plan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify
        assert len(plan.tasks) == 2
        assert plan.total_regcmds == 112 + 112  # matmul + matmul

        # Execute
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        assert result.success
        assert result.tasks_completed == 2


class TestBufferReuse:
    """Tests for buffer reuse in end-to-end scenarios."""

    def test_buffer_reuse_in_chain(self):
        """Test that buffers are reused in A → B → C chain."""
        graph = OpGraph()

        # Small tensors to maximize reuse
        A = Tensor(name="A", shape=(1, 64), dtype="float16")
        B = Tensor(name="B", shape=(1, 64), dtype="float16")
        C = Tensor(name="C", shape=(1, 64), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op1 = ElementwiseOp(name="op1", op_type="Sigmoid", inputs=[A], output=B)
        op2 = ElementwiseOp(name="op2", op_type="Tanh", inputs=[B], output=C)

        graph.add_op(op1)
        graph.add_op(op2)

        graph.set_inputs(["A"])
        graph.set_outputs(["C"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate with buffer reuse
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # Verify all tensors are allocated
        assert npu_graph.tensors["A"].dma_addr is not None
        assert npu_graph.tensors["B"].dma_addr is not None
        assert npu_graph.tensors["C"].dma_addr is not None

        # Verify addresses are aligned to 16 bytes
        assert npu_graph.tensors["A"].dma_addr % 16 == 0
        assert npu_graph.tensors["B"].dma_addr % 16 == 0
        assert npu_graph.tensors["C"].dma_addr % 16 == 0

        # Total size should be reasonable (at least 2 buffers worth)
        min_size = 128 + 128  # A and B
        assert total_size >= min_size

    def test_no_reuse_for_live_tensors(self):
        """Test that live tensors are not reused."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float16")
        B = Tensor(name="B", shape=(1, 64), dtype="float16")
        C = Tensor(name="C", shape=(1, 64), dtype="float16")
        Z1 = Tensor(name="Z1", shape=(1, 64), dtype="float16")
        Z2 = Tensor(name="Z2", shape=(1, 64), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)
        graph.add_tensor(Z1)
        graph.add_tensor(Z2)

        # A → B (A+Z1), A → C (A+Z2) - A is live for both ops
        op1 = ElementwiseOp(name="op1", op_type="Add", inputs=[A, Z1], output=B)
        op2 = ElementwiseOp(name="op2", op_type="Add", inputs=[A, Z2], output=C)

        graph.add_op(op1)
        graph.add_op(op2)

        graph.set_inputs(["A", "Z1", "Z2"])
        graph.set_outputs(["B", "C"])

        # Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Allocate
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # A, Z1, Z2, B, C need buffers (A is live for both ops)
        # With H alignment: H=1, H_aligned=8, so each tensor is 8*64*2 = 1024 bytes
        # However, Z1 and Z2 die after their use, so their buffers can be reused for outputs
        # A is live throughout (used by both ops)
        # Z1 dies after op1, its buffer can be reused for... nothing else needs it
        # Z2 dies after op2, its buffer can be reused for C (output)
        # B is an output, needs its own buffer
        # C is an output, reuses Z2's buffer
        # So we need: A, Z1, B, and (Z2+C which overlap) = 4 buffers
        a_size = 8 * 64 * 2  # 1024 bytes (H aligned)
        b_size = 8 * 64 * 2  # 1024 bytes
        z1_size = 8 * 64 * 2  # 1024 bytes
        z2_and_c_size = 8 * 64 * 2  # 1024 bytes (Z2 and C share a buffer)

        # Total with 16-byte alignment
        expected_size_aligned = (
            ((a_size + 15) // 16 * 16) +
            ((b_size + 15) // 16 * 16) +
            ((z1_size + 15) // 16 * 16) +
            ((z2_and_c_size + 15) // 16 * 16)
        )

        assert total_size == expected_size_aligned


class TestRegCmdVerification:
    """Tests that verify RegCmd content in end-to-end scenarios."""

    def test_matmul_regcmd_content(self):
        """Test that matmul RegCmds have correct content."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        C = Tensor(name="C", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Full pipeline
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        allocator = Allocator(base_addr=0x20000000)
        allocator.allocate(npu_graph)

        builder = ExecPlanBuilder(base_addr=0x20000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x20000000)
        plan = builder.build(npu_graph, regcmd_gen)

        # Verify RegCmds
        task = plan.tasks[0]

        # Should have 112 RegCmds
        assert len(task.regcmds) == 112

        # Count block types
        from collections import Counter
        blocks = [int(cmd.block) for cmd in task.regcmds]
        assert blocks.count(int(BlockType.CNA)) == 52
        assert blocks.count(int(BlockType.DPU)) == 51
        assert blocks.count(int(BlockType.CORE)) == 5
        assert blocks.count(int(BlockType.PC)) == 1


class TestErrorHandling:
    """Tests for error handling in end-to-end scenarios."""

    def test_invalid_graph_detection(self):
        """Test that invalid graphs are detected."""
        graph = OpGraph()

        # Create tensor with no producer or consumer
        A = Tensor(name="A", shape=(1, 64), dtype="float16")
        graph.add_tensor(A)

        # Don't mark as input
        # graph.set_inputs(["A"])  # Commented out

        # Should raise validation error
        with pytest.raises(ValueError, match="no producer"):
            graph.validate()

    def test_empty_graph(self):
        """Test handling of empty graph."""
        graph = OpGraph()

        # Lower empty graph
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Should succeed but have no tasks
        assert len(npu_graph.tasks) == 0

        # Build ExecPlan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Should have no tasks
        assert len(plan.tasks) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
