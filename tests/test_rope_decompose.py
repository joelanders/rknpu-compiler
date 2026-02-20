#!/usr/bin/env python3
"""Unit tests for RoPE decomposition pass."""

from npu.ir import (
    Tensor,
    OpGraph,
    RoPEOp,
    SliceOp,
    ElementwiseOp,
    ConcatOp,
    RoPEDecompositionPass,
)
from npu.lowering import LoweringPass
from npu.backend.abstract import AbstractCpuTask


def _make_rope_graph(d=8):
    graph = OpGraph()
    x = Tensor(name="x", shape=(1, d), dtype="float32")
    cos = Tensor(name="cos", shape=(1, d), dtype="float32")
    sin = Tensor(name="sin", shape=(1, d), dtype="float32")
    out = Tensor(name="out", shape=(1, d), dtype="float32")
    graph.add_tensor(x)
    graph.add_tensor(cos)
    graph.add_tensor(sin)
    graph.add_tensor(out)
    graph.add_op(RoPEOp(name="rope", input=x, cos=cos, sin=sin, output=out))
    graph.set_inputs(["x", "cos", "sin"])
    graph.set_outputs(["out"])
    return graph


def test_rope_decomposition_rewrites_to_primitives():
    graph = _make_rope_graph(8)
    RoPEDecompositionPass().run(graph)

    # RoPEOp removed, replaced with primitive ops.
    assert all(not isinstance(op, RoPEOp) for op in graph.ops)
    assert any(isinstance(op, SliceOp) for op in graph.ops)
    assert any(isinstance(op, ElementwiseOp) and op.op_type == "Mul" for op in graph.ops)
    assert any(isinstance(op, ElementwiseOp) and op.op_type == "Add" for op in graph.ops)
    assert any(isinstance(op, ElementwiseOp) and op.op_type == "Sub" for op in graph.ops)
    assert isinstance(graph.get_tensor("out").producer, ConcatOp)


def test_rope_decomposition_runs_via_lowering():
    graph = _make_rope_graph(8)
    npu_graph = LoweringPass().run(graph)

    # Decomposition should have happened, so there should be no direct rope cpu task.
    for task in npu_graph.tasks:
        if isinstance(task, AbstractCpuTask):
            assert task.cpu_op != "rope"
