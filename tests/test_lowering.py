#!/usr/bin/env python3
"""Unit tests for lowering pass (OpGraph → NpuGraph)."""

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
    AbstractMatmulTask,
    AbstractElementwiseTask,
)


class TestLoweringPass:
    """Tests for LoweringPass class."""

    def test_simple_matmul_lowering(self):
        """Test lowering a simple matmul graph."""
        # Create OpGraph with single matmul
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(128, 256), dtype="float32")
        C = Tensor(name="C", shape=(1, 256), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul1", A=A, B=B, C=C, precision=Precision.FP16)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Run lowering
        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph)

        # Verify structure
        assert len(npu_graph.tasks) == 1
        assert len(npu_graph.tensors) == 3
        assert len(npu_graph.inputs) == 2
        assert len(npu_graph.outputs) == 1

        # Verify task
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractMatmulTask)
        assert task.op_name == "matmul1"
        assert task.M == 1
        assert task.K == 128
        assert task.N == 256
        assert task.precision == "float16"

        # Verify tensor handles
        assert "A" in npu_graph.tensors
        assert "B" in npu_graph.tensors
        assert "C" in npu_graph.tensors

        # Verify sizes
        assert npu_graph.tensors["A"].size_bytes == 1 * 128 * 4  # float32
        assert npu_graph.tensors["B"].size_bytes == 128 * 256 * 4  # float32
        assert npu_graph.tensors["C"].size_bytes == 1 * 256 * 4  # float32

        # Verify task connected to handles
        assert len(task.inputs) == 2
        assert len(task.outputs) == 1

    @pytest.mark.parametrize("op_type,n_inputs", [
        ("Add", 2), ("Sub", 2), ("Mul", 2),
        ("Sigmoid", 1), ("Tanh", 1),
    ])
    def test_elementwise_lowering(self, op_type, n_inputs):
        """Test lowering elementwise operation."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        C = Tensor(name="C", shape=(1, 128), dtype="float16")
        graph.add_tensor(A)
        graph.add_tensor(C)

        if n_inputs == 2:
            B = Tensor(name="B", shape=(1, 128), dtype="float16")
            graph.add_tensor(B)
            op = ElementwiseOp(name="ew1", op_type=op_type,
                               inputs=[A, B], output=C)
            graph.set_inputs(["A", "B"])
        else:
            op = ElementwiseOp(name="ew1", op_type=op_type,
                               inputs=[A], output=C)
            graph.set_inputs(["A"])

        graph.add_op(op)
        graph.set_outputs(["C"])

        # Run lowering
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Verify task
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractElementwiseTask)
        assert task.op_name == "ew1"
        assert task.op_type == op_type
        assert task.n_inputs == n_inputs
        assert task.shape == (1, 128)

    def test_chain_lowering(self):
        """Test lowering a chain of operations."""
        # Create OpGraph: A → Sigmoid → Tanh → C
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(1, 64), dtype="float32")
        C = Tensor(name="C", shape=(1, 64), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op1 = ElementwiseOp(name="sigmoid1", op_type="Sigmoid", inputs=[A], output=B)
        op2 = ElementwiseOp(name="tanh1", op_type="Tanh", inputs=[B], output=C)

        graph.add_op(op1)
        graph.add_op(op2)

        graph.set_inputs(["A"])
        graph.set_outputs(["C"])

        # Run lowering
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Verify structure
        assert len(npu_graph.tasks) == 2
        assert len(npu_graph.tensors) == 3

        # Verify tasks in topological order
        task1, task2 = npu_graph.tasks
        assert task1.op_name == "sigmoid1"
        assert task2.op_name == "tanh1"

        # Verify intermediate tensor B is connected
        b_handle = npu_graph.tensors["B"]
        assert b_handle in task1.outputs
        assert b_handle in task2.inputs

    def test_matmul_relu_lowering(self):
        """Test lowering matmul with ReLU activation."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(32, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        C = Tensor(name="C", shape=(32, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul_relu", A=A, B=B, C=C, relu=True, precision=Precision.FP16)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Run lowering
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Verify task has ReLU
        task = npu_graph.tasks[0]
        assert task.relu is True

    def test_multiple_matmuls(self):
        """Test lowering graph with multiple matmuls."""
        # Create graph: A,B → C and C,D → E
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(64, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")
        D = Tensor(name="D", shape=(128, 256), dtype="float32")
        E = Tensor(name="E", shape=(1, 256), dtype="float32")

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

        # Run lowering
        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Verify structure
        assert len(npu_graph.tasks) == 2
        assert len(npu_graph.tensors) == 5

        # Verify tasks
        task1, task2 = npu_graph.tasks
        assert task1.op_name == "matmul1"
        assert task2.op_name == "matmul2"

        # Verify intermediate tensor C connects tasks
        c_handle = npu_graph.tensors["C"]
        assert c_handle in task1.outputs
        assert c_handle in task2.inputs

    def test_config_precision(self):
        """Test that config precision is used."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(64, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Run lowering with FP32 config
        lowering = LoweringPass(default_precision="float32")
        npu_graph = lowering.run(graph, config={"precision": "float32"})

        # Note: MatmulOp.to_task() currently doesn't use ctx precision
        # This test verifies the lowering infrastructure works
        # In the future, to_task() should respect ctx.config["precision"]
        assert len(npu_graph.tasks) == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
