#!/usr/bin/env python3
"""Tests for hardware softmax prototype gating/plumbing."""

import pytest

from npu.ir import Tensor, OpGraph, SoftmaxOp
from npu.lowering import LoweringPass
from npu.backend import Allocator, RegCmdGenerator, AbstractCpuTask
from npu.backend.abstract import AbstractLutUploadTask, AbstractLutExecuteTask
from npu.runtime.exec_plan import ExecPlanBuilder


def _softmax_graph():
    graph = OpGraph()
    inp = Tensor(name="input", shape=(1, 16), dtype="float32")
    out = Tensor(name="output", shape=(1, 16), dtype="float32")
    graph.add_tensor(inp)
    graph.add_tensor(out)
    graph.add_op(SoftmaxOp(name="sm1", input=inp, output=out, axis=-1))
    graph.set_inputs(["input"])
    graph.set_outputs(["output"])
    return graph


def test_softmax_default_cpu_path():
    graph = _softmax_graph()
    npu_graph = LoweringPass().run(graph)
    assert len(npu_graph.tasks) == 1
    assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
    assert npu_graph.tasks[0].cpu_op == "softmax"


def test_softmax_hw_gate_lowers_to_lut_tasks():
    """With enable_softmax_hw, softmax lowers to LUT upload + execute (2 tasks)."""
    graph = _softmax_graph()
    npu_graph = LoweringPass().run(graph, config={"enable_softmax_hw": True})
    assert len(npu_graph.tasks) == 2
    assert isinstance(npu_graph.tasks[0], AbstractLutUploadTask)
    assert npu_graph.tasks[0].activation == 'exp'
    assert isinstance(npu_graph.tasks[1], AbstractLutExecuteTask)
    assert npu_graph.tasks[1].activation == 'exp'


def test_softmax_hw_proto_plan_builds_lut_tasks():
    """LUT upload (1101 regcmds) + LUT execute (73 regcmds) produces a valid exec plan."""
    graph = _softmax_graph()
    npu_graph = LoweringPass().run(graph, config={"enable_softmax_hw": True})
    Allocator().allocate(npu_graph)

    plan = ExecPlanBuilder().build(npu_graph, RegCmdGenerator())
    # Should have 2 NPU tasks: LUT upload + LUT execute
    npu_tasks = [t for t in plan.tasks if hasattr(t, 'regcmds')]
    assert len(npu_tasks) == 2
    # LUT upload: 1101 regcmds
    assert len(npu_tasks[0].regcmds) == 1101
    # LUT execute: 73 regcmds
    assert len(npu_tasks[1].regcmds) == 73
