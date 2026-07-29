#!/usr/bin/env python3
"""Unit tests for lowering pass (OpGraph → NpuGraph)."""

import pytest

from npu.ir import (
    Tensor,
    MatmulOp,
    ElementwiseOp,
    TransposeOp,
    SliceOp,
    OpGraph,
    Precision,
)
from npu.lowering import LoweringPass
from npu.backend import (
    AbstractMatmulTask,
    AbstractElementwiseTask,
    AbstractCpuTask,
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

    @pytest.mark.parametrize("op_type,n_inputs,expected_task,expected_cpu_op", [
        ("Add", 2, AbstractElementwiseTask, None),
        ("Mul", 2, AbstractElementwiseTask, None),
        ("Sub", 2, AbstractCpuTask, "sub"),
        ("Div", 2, AbstractCpuTask, "div"),
        ("Sigmoid", 1, AbstractCpuTask, "sigmoid"),
        ("Tanh", 1, AbstractCpuTask, "tanh"),
    ])
    def test_elementwise_lowering(self, op_type, n_inputs, expected_task, expected_cpu_op):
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
        assert isinstance(task, expected_task)
        assert task.op_name == "ew1"
        if isinstance(task, AbstractElementwiseTask):
            assert task.op_type == op_type
            assert task.n_inputs == n_inputs
            assert task.shape == (1, 128)
        else:
            assert task.cpu_op == expected_cpu_op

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
        """A supported precision passes straight through lowering."""
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float16")
        B = Tensor(name="B", shape=(64, 128), dtype="float16")
        C = Tensor(name="C", shape=(1, 128), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name="matmul1", A=A, B=B, C=C)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph, config={"precision": "float16"})

        assert len(npu_graph.tasks) == 1

    def test_config_precision_fp32_rejected(self):
        """fp32 must be rejected, not silently encoded as fp16.

        Regression test: ``regcmd_gen.precision_map.get(prec, PREC_FP16_CFG)``
        has no "float32" key, so an fp32 graph used to emit regcmds
        byte-identical to fp16 (0 of 112 words differed) — and so did the
        literal string "nonsense".
        """
        graph = OpGraph()

        A = Tensor(name="A", shape=(1, 64), dtype="float16")
        B = Tensor(name="B", shape=(64, 128), dtype="float16")
        C = Tensor(name="C", shape=(1, 128), dtype="float16")
        for t in (A, B, C):
            graph.add_tensor(t)
        graph.add_op(MatmulOp(name="matmul1", A=A, B=B, C=C))
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        with pytest.raises(ValueError, match="unsupported precision 'float32'"):
            LoweringPass(default_precision="float32").run(graph)

        with pytest.raises(ValueError, match="unsupported precision 'nonsense'"):
            LoweringPass().run(graph, config={"precision": "nonsense"})


    def test_transpose_zero_cost(self):
        """Test that TransposeOp (NCHW→NHWC) produces no tasks and sets alias."""
        graph = OpGraph()

        # After pattern matcher, input is HWC (8, 8, 3)
        inp = Tensor(name="input", shape=(8, 8, 3), dtype="float16")
        out = Tensor(name="output", shape=(8, 8, 3), dtype="float16")
        graph.add_tensor(inp)
        graph.add_tensor(out)

        op = TransposeOp(name="transpose1", input=inp, output=out, perm=(0, 2, 3, 1))
        graph.add_op(op)
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Zero-cost: no tasks generated
        assert len(npu_graph.tasks) == 0

        # Output aliases input
        out_handle = npu_graph.tensors["output"]
        inp_handle = npu_graph.tensors["input"]
        assert out_handle.alias_parent is inp_handle
        assert out_handle.alias_offset == 0

    def test_slice_channel_zero_cost(self):
        """Test that SliceOp on channel axis produces no tasks and correct alias offset."""
        graph = OpGraph()

        # HWC tensor: 16x16x64, slice channels [0:32]
        inp = Tensor(name="input", shape=(16, 16, 64), dtype="float16")
        out = Tensor(name="output", shape=(16, 16, 32), dtype="float16")
        graph.add_tensor(inp)
        graph.add_tensor(out)

        op = SliceOp(name="slice1", input=inp, output=out,
                     starts=(0,), ends=(32,), axes=(2,), steps=(1,))
        graph.add_op(op)
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        # Zero-cost: no tasks
        assert len(npu_graph.tasks) == 0

        # Output aliases input at offset 0 (start_c=0)
        out_handle = npu_graph.tensors["output"]
        inp_handle = npu_graph.tensors["input"]
        assert out_handle.alias_parent is inp_handle
        assert out_handle.alias_offset == 0
        # C_out=32, aligned to 8 → 32 * 16 * 16 * 2 = 16384
        assert out_handle.size_bytes == 32 * 16 * 16 * 2

    def test_slice_channel_offset(self):
        """Test SliceOp with non-zero start channel gives correct byte offset."""
        graph = OpGraph()

        # HWC tensor: 16x16x64, slice channels [32:64]
        inp = Tensor(name="input", shape=(16, 16, 64), dtype="float16")
        out = Tensor(name="output", shape=(16, 16, 32), dtype="float16")
        graph.add_tensor(inp)
        graph.add_tensor(out)

        op = SliceOp(name="slice1", input=inp, output=out,
                     starts=(32,), ends=(64,), axes=(2,), steps=(1,))
        graph.add_op(op)
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        lowering = LoweringPass()
        npu_graph = lowering.run(graph)

        assert len(npu_graph.tasks) == 0

        out_handle = npu_graph.tensors["output"]
        inp_handle = npu_graph.tensors["input"]
        assert out_handle.alias_parent is inp_handle
        # start_c=32, (32//8) * 16 * 16 * 8 * 2 = 4 * 16 * 16 * 8 * 2 = 16384
        assert out_handle.alias_offset == (32 // 8) * 16 * 16 * 8 * 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
