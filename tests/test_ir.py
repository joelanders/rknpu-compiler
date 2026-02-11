#!/usr/bin/env python3
"""Unit tests for IR layer (Ops, Tensors, OpGraph)."""

import pytest

from npu.ir import (
    Tensor,
    Op,
    MatmulOp,
    ElementwiseOp,
    OpGraph,
    Precision,
)


class TestTensor:
    """Tests for Tensor class."""

    def test_tensor_creation(self):
        """Test creating a basic tensor."""
        tensor = Tensor(
            name="input",
            shape=(1, 128, 768),
            dtype="float32",
        )
        assert tensor.name == "input"
        assert tensor.shape == (1, 128, 768)
        assert tensor.dtype == "float32"

    def test_tensor_properties(self):
        """Test tensor property methods."""
        tensor = Tensor(name="x", shape=(2, 3, 4), dtype="float16")
        assert tensor.rank == 3
        assert tensor.ndim == 3
        assert tensor.size == 2 * 3 * 4

    def test_tensor_repr(self):
        """Test tensor string representation."""
        tensor = Tensor(name="hidden", shape=(1, 128), dtype="float32")
        repr_str = repr(tensor)
        assert "hidden" in repr_str
        assert "1×128" in repr_str
        assert "float32" in repr_str


class TestMatmulOp:
    """Tests for MatmulOp class."""

    def test_matmul_creation(self):
        """Test creating a matmul operation."""
        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(128, 256), dtype="float32")
        C = Tensor(name="C", shape=(1, 256), dtype="float32")

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)

        assert op.name == "matmul1"
        assert op.M == 1
        assert op.K == 128
        assert op.N == 256
        assert op.relu is False

    def test_matmul_dimensions(self):
        """Test dimension extraction."""
        A = Tensor(name="A", shape=(32, 128), dtype="float32")
        B = Tensor(name="B", shape=(128, 512), dtype="float32")
        C = Tensor(name="C", shape=(32, 512), dtype="float32")

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)

        assert op.M == 32
        assert op.K == 128
        assert op.N == 512

    def test_matmul_relu(self):
        """Test matmul with ReLU activation."""
        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(64, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")

        op = MatmulOp(name="matmul_relu", A=A, B=B, C=C, relu=True)

        assert op.relu is True
        assert "ReLU" in repr(op)

    def test_matmul_tensor_connections(self):
        """Test that matmul connects tensors correctly."""
        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(64, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)

        # A and B are inputs
        assert A in op.inputs
        assert B in op.inputs
        assert C in op.outputs

        # A and B have op as consumer
        assert op in A.users
        assert op in B.users

        # C has op as producer
        assert C.producer == op


class TestElementwiseOp:
    """Tests for ElementwiseOp class."""

    @pytest.mark.parametrize("op_type", ["Add", "Sub", "Mul", "Div"])
    def test_elementwise_binary(self, op_type):
        """Test binary elementwise operations."""
        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(1, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")

        op = ElementwiseOp(name=f"{op_type.lower()}1", op_type=op_type,
                           inputs=[A, B], output=C)

        assert op.op_type == op_type
        assert op.n_inputs == 2
        assert op.is_binary
        assert not op.is_unary

    @pytest.mark.parametrize("op_type", ["Sigmoid", "Tanh", "ReLU"])
    def test_elementwise_unary(self, op_type):
        """Test unary elementwise operations."""
        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(1, 128), dtype="float32")

        op = ElementwiseOp(name=f"{op_type.lower()}1", op_type=op_type,
                           inputs=[A], output=B)

        assert op.op_type == op_type
        assert op.n_inputs == 1
        assert op.is_unary
        assert not op.is_binary

    def test_elementwise_shape(self):
        """Test shape property."""
        A = Tensor(name="A", shape=(1, 64, 768), dtype="float32")
        B = Tensor(name="B", shape=(1, 64, 768), dtype="float32")

        op = ElementwiseOp(name="add1", op_type="Add", inputs=[A, B], output=B)

        assert op.shape == (1, 64, 768)


class TestOpGraph:
    """Tests for OpGraph class."""

    def test_graph_creation(self):
        """Test creating empty graph."""
        graph = OpGraph()
        assert len(graph.ops) == 0
        assert len(graph.tensors) == 0

    def test_add_op(self):
        """Test adding operation to graph."""
        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(128, 256), dtype="float32")
        C = Tensor(name="C", shape=(1, 256), dtype="float32")

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)
        graph = OpGraph()
        graph.add_op(op)

        assert len(graph.ops) == 1
        assert graph.ops[0] == op

    def test_add_tensor(self):
        """Test adding tensor to graph."""
        tensor = Tensor(name="input", shape=(1, 128), dtype="float32")
        graph = OpGraph()
        graph.add_tensor(tensor)

        assert "input" in graph.tensors
        assert graph.get_tensor("input") == tensor

    def test_set_inputs_outputs(self):
        """Test marking graph inputs and outputs."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(128, 256), dtype="float32")
        C = Tensor(name="C", shape=(1, 256), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        assert "A" in graph.inputs
        assert "B" in graph.inputs
        assert "C" in graph.outputs

    def test_simple_matmul_graph(self):
        """Test graph with single matmul operation."""
        graph = OpGraph()

        # Create tensors
        A = Tensor(name="A", shape=(1, 128), dtype="float32")
        B = Tensor(name="B", shape=(128, 256), dtype="float32")
        C = Tensor(name="C", shape=(1, 256), dtype="float32")

        # Add to graph
        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        # Add operation
        op = MatmulOp(name="matmul1", A=A, B=B, C=C)
        graph.add_op(op)

        # Mark inputs/outputs
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Verify structure
        assert len(graph.ops) == 1
        assert len(graph.inputs) == 2
        assert len(graph.outputs) == 1
        assert graph.get_tensor("C").producer == op

    def test_graph_validation(self):
        """Test graph validation."""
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

        # Should not raise
        graph.validate()

    def test_graph_validation_missing_producer(self):
        """Test validation fails when tensor has no producer."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(64, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        # Don't add any ops, don't mark inputs
        # C has no producer and is not an input

        with pytest.raises(ValueError, match="no producer"):
            graph.validate()

    def test_topological_sort(self):
        """Test topological sorting of operations."""
        graph = OpGraph()

        # Create chain: A → B → C
        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(1, 64), dtype="float32")
        C = Tensor(name="C", shape=(1, 64), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op1 = ElementwiseOp(name="op1", op_type="Sigmoid", inputs=[A], output=B)
        op2 = ElementwiseOp(name="op2", op_type="Tanh", inputs=[B], output=C)

        graph.add_op(op1)
        graph.add_op(op2)

        sorted_ops = graph.topological_sort()

        # op1 should come before op2
        assert sorted_ops[0] == op1
        assert sorted_ops[1] == op2

    def test_graph_repr(self):
        """Test graph string representation."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float32")
        B = Tensor(name="B", shape=(64, 128), dtype="float32")
        C = Tensor(name="C", shape=(1, 128), dtype="float32")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)
        graph.add_op(op)

        repr_str = repr(graph)
        assert "ops=1" in repr_str
        assert "tensors=3" in repr_str


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
