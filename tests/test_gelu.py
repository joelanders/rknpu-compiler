"""Tests for GELU activation op (IR, lowering, and hardware)."""

import numpy as np
import pytest

from npu.ir import Tensor, GeluOp, OpGraph
from npu.lowering import LoweringPass
from npu.backend.abstract import (
    AbstractLutUploadTask,
    AbstractLutExecuteTask,
    AbstractElementwiseTask,
)


def _npu_available():
    """Check if NPU device is accessible."""
    import os
    return os.path.exists("/dev/rknpu")


def _gelu_graph(M, N):
    """Build a simple GELU graph: x -> gelu -> y."""
    g = OpGraph()
    x = Tensor(name="x", shape=(M, N), dtype="float16")
    y = Tensor(name="y", shape=(M, N), dtype="float16")
    g.add_tensor(x)
    g.add_tensor(y)
    g.add_op(GeluOp(name="gelu", input=x, output=y))
    g.set_inputs(["x"])
    g.set_outputs(["y"])
    return g


def _gelu_reference(x_fp16):
    """Reference GELU: x * sigmoid(1.702 * x) in FP32."""
    x = x_fp16.astype(np.float32)
    return (x * (1.0 / (1.0 + np.exp(-1.702 * x)))).astype(np.float16)


class TestGeluIR:
    """IR-level tests for GeluOp."""

    def test_gelu_op_creation(self):
        x = Tensor(name="x", shape=(4, 384), dtype="float16")
        y = Tensor(name="y", shape=(4, 384), dtype="float16")
        op = GeluOp(name="gelu", input=x, output=y)
        assert op.input is x
        assert op.output is y
        assert "GeluOp" in repr(op)

    def test_gelu_graph(self):
        g = _gelu_graph(4, 384)
        assert len(g.ops) == 1
        assert isinstance(g.ops[0], GeluOp)


class TestGeluLowering:
    """Test that GeluOp lowers to 3 NPU tasks (upload + execute + mul)."""

    def test_lowers_to_three_tasks(self):
        g = _gelu_graph(4, 384)
        npu_graph = LoweringPass(default_precision="float16").run(g)
        tasks = npu_graph.tasks
        # 3 tasks: LUT upload, LUT execute, EW mul
        assert len(tasks) == 3
        assert isinstance(tasks[0], AbstractLutUploadTask)
        assert isinstance(tasks[1], AbstractLutExecuteTask)
        assert isinstance(tasks[2], AbstractElementwiseTask)

    def test_activation_is_gelu(self):
        g = _gelu_graph(4, 384)
        npu_graph = LoweringPass(default_precision="float16").run(g)
        upload = npu_graph.tasks[0]
        execute = npu_graph.tasks[1]
        assert upload.activation == 'gelu'
        assert execute.activation == 'gelu'


class TestGeluHardware:
    """Hardware test — run GELU on NPU and compare to reference."""

    @pytest.mark.skipif(
        not _npu_available(), reason="NPU hardware not available")
    def test_gelu_npu(self):
        from npu.runtime import CompiledModel

        M, N = 4, 384
        g = _gelu_graph(M, N)
        x = np.random.randn(M, N).astype(np.float16)
        ref = _gelu_reference(x)

        with CompiledModel(g, weights={}) as model:
            out = model(x=x)

        np.testing.assert_allclose(
            out["y"].astype(np.float32),
            ref.astype(np.float32),
            rtol=0.05, atol=0.01,
            err_msg="GELU NPU output differs from reference",
        )
