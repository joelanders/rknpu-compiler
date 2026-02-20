#!/usr/bin/env python3
"""Unit tests for NPU layer (AbstractTasks, TensorHandles, NpuGraph)."""

import pytest

from npu.backend import (
    Precision,
    AbstractTask,
    AbstractMatmulTask,
    AbstractElementwiseTask,
    TensorHandle,
    NpuGraph,
)


class TestTensorHandle:
    """Tests for TensorHandle class."""

    def test_tensor_handle_creation(self):
        """Test creating a tensor handle."""
        handle = TensorHandle(
            name="hidden",
            shape=(1, 128, 768),
            dtype="float32",
            size_bytes=1 * 128 * 768 * 4,  # 4 bytes per float32
            alignment=16,
        )

        assert handle.name == "hidden"
        assert handle.shape == (1, 128, 768)
        assert handle.dtype == "float32"
        assert handle.size_bytes == 393216
        assert handle.alignment == 16

    def test_tensor_handle_defaults(self):
        """Test tensor handle with default alignment."""
        handle = TensorHandle(
            name="x",
            shape=(1, 64),
            dtype="float16",
            size_bytes=1 * 64 * 2,  # 2 bytes per float16
        )

        assert handle.alignment == 16  # Default

    def test_tensor_handle_repr(self):
        """Test tensor handle string representation."""
        handle = TensorHandle(
            name="input",
            shape=(1, 128),
            dtype="float32",
            size_bytes=512,
        )

        repr_str = repr(handle)
        assert "input" in repr_str
        assert "512B" in repr_str

    def test_is_allocated(self):
        """Test is_allocated property."""
        handle = TensorHandle(
            name="x",
            shape=(1, 64),
            dtype="float32",
            size_bytes=256,
        )

        # No dma_addr → not allocated
        assert not handle.is_allocated

        # With dma_addr → allocated
        handle.dma_addr = 0x10000000
        assert handle.is_allocated


class TestAbstractMatmulTask:
    """Tests for AbstractMatmulTask class."""

    def test_abstract_matmul_creation(self):
        """Test creating an abstract matmul task."""
        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
            precision=Precision.FP16,
            relu=False,
        )

        assert task.op_name == "matmul1"
        assert task.M == 1
        assert task.K == 128
        assert task.N == 256
        assert task.precision == Precision.FP16
        assert task.relu is False

    def test_abstract_matmul_repr(self):
        """Test string representation."""
        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
            relu=False,
        )

        repr_str = repr(task)
        assert "AbstractMatmulTask" in repr_str
        assert "M=1" in repr_str
        assert "K=128" in repr_str
        assert "N=256" in repr_str
        assert "linear" in repr_str

    def test_abstract_matmul_relu_repr(self):
        """Test ReLU shows in repr."""
        task = AbstractMatmulTask(
            op_name="matmul_relu",
            M=1,
            K=64,
            N=128,
            relu=True,
        )

        repr_str = repr(task)
        assert "ReLU" in repr_str

    def test_abstract_matmul_tiled(self):
        """Test tiled matmul task."""
        task = AbstractMatmulTask(
            op_name="matmul_tiled",
            M=1,
            K=128,
            N=16384,
            N_tile=8192,
            is_ntile=True,
            n_offset=0,
        )

        assert task.is_tiled
        assert task.N_tile == 8192
        assert "tiled" in repr(task)

    def test_abstract_matmul_not_tiled(self):
        """Test non-tiled matmul task."""
        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
        )

        assert not task.is_tiled

    def test_allow_fuse_default(self):
        """Test allow_fuse defaults to True."""
        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
        )

        assert task.allow_fuse is True

    @pytest.mark.parametrize("M,K,N", [
        (1, 64, 128), (1, 128, 256), (4, 64, 128), (32, 128, 256), (1, 32, 16),
    ])
    def test_abstract_matmul_dimensions(self, M, K, N):
        """Test dimension extraction across various M, K, N."""
        task = AbstractMatmulTask(
            op_name="matmul_dims",
            M=M,
            K=K,
            N=N,
        )

        assert task.M == M
        assert task.K == K
        assert task.N == N


class TestAbstractElementwiseTask:
    """Tests for AbstractElementwiseTask class."""

    def test_elementwise_creation(self):
        """Test creating elementwise task."""
        task = AbstractElementwiseTask(
            op_name="add1",
            op_type="Add",
            n_inputs=2,
            shape=(1, 128, 768),
        )

        assert task.op_name == "add1"
        assert task.op_type == "Add"
        assert task.n_inputs == 2
        assert task.shape == (1, 128, 768)

    @pytest.mark.parametrize("op_type", ["Sigmoid", "Tanh", "ReLU"])
    def test_elementwise_unary(self, op_type):
        """Test unary elementwise operations."""
        task = AbstractElementwiseTask(
            op_name=f"{op_type.lower()}1",
            op_type=op_type,
            n_inputs=1,
            shape=(1, 128),
        )

        assert task.is_unary
        assert not task.is_binary

    @pytest.mark.parametrize("op_type", ["Add", "Sub", "Mul", "Div"])
    def test_elementwise_binary(self, op_type):
        """Test binary elementwise operations."""
        task = AbstractElementwiseTask(
            op_name=f"{op_type.lower()}1",
            op_type=op_type,
            n_inputs=2,
            shape=(1, 128),
        )

        assert task.is_binary
        assert not task.is_unary

    def test_elementwise_repr(self):
        """Test string representation."""
        task = AbstractElementwiseTask(
            op_name="relu1",
            op_type="ReLU",
            n_inputs=1,
            shape=(1, 64, 768),
        )

        repr_str = repr(task)
        assert "AbstractElementwiseTask" in repr_str
        assert "ReLU" in repr_str
        assert "1×64×768" in repr_str


class TestNpuGraph:
    """Tests for NpuGraph class."""

    def test_graph_creation(self):
        """Test creating empty NPU graph."""
        graph = NpuGraph()
        assert len(graph.tasks) == 0
        assert len(graph.tensors) == 0

    def test_add_task(self):
        """Test adding abstract task to graph."""
        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
        )
        graph = NpuGraph()
        graph.add_task(task)

        assert len(graph.tasks) == 1
        assert graph.tasks[0] == task

    def test_add_tensor_handle(self):
        """Test adding tensor handle to graph."""
        handle = TensorHandle(
            name="A",
            shape=(1, 128),
            dtype="float32",
            size_bytes=512,
        )
        graph = NpuGraph()
        graph.add_tensor(handle)

        assert "A" in graph.tensors
        assert graph.get_tensor("A") == handle

    def test_set_inputs_outputs(self):
        """Test marking inputs and outputs."""
        graph = NpuGraph()

        A = TensorHandle(name="A", shape=(1, 128), dtype="float32", size_bytes=512)
        B = TensorHandle(name="B", shape=(128, 256), dtype="float32", size_bytes=1024)
        C = TensorHandle(name="C", shape=(1, 256), dtype="float32", size_bytes=1024)

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        assert "A" in graph.inputs
        assert "B" in graph.inputs
        assert "C" in graph.outputs

    def test_total_regcmds(self):
        """Test counting total RegCmds."""
        graph = NpuGraph()

        # Add matmul task (112 regcmds)
        matmul = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
        )
        graph.add_task(matmul)

        # Add elementwise task (73 regcmds)
        elem = AbstractElementwiseTask(
            op_name="add1",
            op_type="Add",
            n_inputs=2,
            shape=(1, 256),
        )
        graph.add_task(elem)

        assert graph.total_regcmds == 112 + 73

    def test_graph_repr(self):
        """Test graph string representation."""
        graph = NpuGraph()

        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
        )
        graph.add_task(task)

        handle = TensorHandle(name="A", shape=(1, 128), dtype="float32", size_bytes=512)
        graph.add_tensor(handle)

        repr_str = repr(graph)
        assert "tasks=1" in repr_str
        assert "tensors=1" in repr_str


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
