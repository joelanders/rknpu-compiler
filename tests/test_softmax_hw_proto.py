#!/usr/bin/env python3
"""Tests for hardware softmax prototype gating/plumbing."""

import pytest

from npu.ir import Tensor, OpGraph, SoftmaxOp
from npu.lowering import LoweringPass
from npu.backend import Allocator, RegCmdGenerator, AbstractCpuTask, AbstractSoftmaxTask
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


def test_softmax_hw_gate_lowers_to_prototype_task():
    graph = _softmax_graph()
    npu_graph = LoweringPass().run(graph, config={"enable_softmax_hw": True})
    assert len(npu_graph.tasks) == 1
    assert isinstance(npu_graph.tasks[0], AbstractSoftmaxTask)


def test_softmax_hw_proto_plan_builds_combined_lut():
    """generate_softmax_prototype() produces a valid exec plan with 1101 regcmds."""
    from npu.hardware import REGCMD_COUNT_COMBINED_LUT

    graph = _softmax_graph()
    npu_graph = LoweringPass().run(graph, config={"enable_softmax_hw": True})
    Allocator().allocate(npu_graph)

    plan = ExecPlanBuilder().build(npu_graph, RegCmdGenerator())
    # Should have at least one NPU task (the combined LUT)
    npu_tasks = [t for t in plan.tasks if hasattr(t, 'regcmds')]
    assert len(npu_tasks) >= 1
    # The combined LUT task should have exactly 1101 regcmds
    lut_task = npu_tasks[0]
    assert len(lut_task.regcmds) == REGCMD_COUNT_COMBINED_LUT
