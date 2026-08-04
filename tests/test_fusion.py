#!/usr/bin/env python3
"""Unit and hardware tests for the graph-level fusion pass."""

import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.ir import (
    Tensor,
    MatmulOp,
    Conv2DOp,
    ElementwiseOp,
    SigmoidOp,
    SiLUOp,
    RotaryEmbeddingOp,
    GroupQueryAttentionOp,
    OpGraph,
    FusionPass,
)
from npu.lowering import LoweringPass
from npu.backend import AbstractMatmulTask, AbstractElementwiseTask, AbstractCpuTask


# ===================================================================
# Helpers for building test graphs
# ===================================================================

def _make_matmul_relu_graph(M=1, K=128, N=256):
    """Build: matmul -> relu."""
    graph = OpGraph()

    A = Tensor(name="A", shape=(M, K), dtype="float16")
    B = Tensor(name="B", shape=(K, N), dtype="float16")
    mid = Tensor(name="mid", shape=(M, N), dtype="float16")
    out = Tensor(name="out", shape=(M, N), dtype="float16")

    graph.add_tensor(A)
    graph.add_tensor(B)
    graph.add_tensor(mid)
    graph.add_tensor(out)

    matmul = MatmulOp(name="matmul", A=A, B=B, C=mid)
    relu = ElementwiseOp(name="relu", op_type="Relu", inputs=[mid], output=out)

    graph.add_op(matmul)
    graph.add_op(relu)

    graph.set_inputs(["A", "B"])
    graph.set_outputs(["out"])
    return graph, matmul, relu


def _make_conv2d_relu_graph(H=32, W=32, C=3, N=16, kH=3, kW=3, stride=1):
    """Build: conv2d -> relu."""
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1
    graph = OpGraph()

    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, C, kH, kW), dtype="float16")
    mid = Tensor(name="mid", shape=(H_out, W_out, N), dtype="float16")
    out = Tensor(name="out", shape=(H_out, W_out, N), dtype="float16")

    graph.add_tensor(inp)
    graph.add_tensor(weight)
    graph.add_tensor(mid)
    graph.add_tensor(out)

    conv = Conv2DOp(
        name="conv2d", input=inp, weight=weight, output=mid,
        kernel_size=(kH, kW), strides=(stride, stride), padding="valid",
        mode=0,
    )
    relu = ElementwiseOp(name="relu", op_type="Relu", inputs=[mid], output=out)

    graph.add_op(conv)
    graph.add_op(relu)

    graph.set_inputs(["input", "weight"])
    graph.set_outputs(["out"])
    return graph, conv, relu


def _make_matmul_bias_graph(M=1, K=128, N=256):
    """Build: matmul -> add(bias)."""
    graph = OpGraph()

    A = Tensor(name="A", shape=(M, K), dtype="float16")
    B = Tensor(name="B", shape=(K, N), dtype="float16")
    mid = Tensor(name="mid", shape=(M, N), dtype="float16")
    bias = Tensor(name="bias", shape=(N,), dtype="float16")
    out = Tensor(name="out", shape=(M, N), dtype="float16")

    graph.add_tensor(A)
    graph.add_tensor(B)
    graph.add_tensor(mid)
    graph.add_tensor(bias)
    graph.add_tensor(out)

    matmul = MatmulOp(name="matmul", A=A, B=B, C=mid)
    add = ElementwiseOp(name="add_bias", op_type="Add", inputs=[mid, bias], output=out)

    graph.add_op(matmul)
    graph.add_op(add)

    graph.set_inputs(["A", "B", "bias"])
    graph.set_outputs(["out"])
    return graph, matmul, add


def _make_conv2d_bias_graph(H=32, W=32, C=3, N=16, kH=3, kW=3, stride=1):
    """Build: conv2d -> add(bias)."""
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1
    graph = OpGraph()

    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, C, kH, kW), dtype="float16")
    mid = Tensor(name="mid", shape=(H_out, W_out, N), dtype="float16")
    bias = Tensor(name="bias", shape=(N,), dtype="float16")
    out = Tensor(name="out", shape=(H_out, W_out, N), dtype="float16")

    graph.add_tensor(inp)
    graph.add_tensor(weight)
    graph.add_tensor(mid)
    graph.add_tensor(bias)
    graph.add_tensor(out)

    conv = Conv2DOp(
        name="conv2d", input=inp, weight=weight, output=mid,
        kernel_size=(kH, kW), strides=(stride, stride), padding="valid",
        mode=0,
    )
    add = ElementwiseOp(name="add_bias", op_type="Add", inputs=[mid, bias], output=out)

    graph.add_op(conv)
    graph.add_op(add)

    graph.set_inputs(["input", "weight", "bias"])
    graph.set_outputs(["out"])
    return graph, conv, add


# ===================================================================
# Unit tests — graph structure verification (no hardware)
# ===================================================================

class TestFusionPass:
    """Unit tests for FusionPass graph transformations."""

    def test_matmul_relu_fusion(self):
        """MatmulOp followed by ReLU ElementwiseOp should fuse."""
        graph, matmul, relu = _make_matmul_relu_graph()

        FusionPass().run(graph)

        # ReLU op should be gone
        assert len(graph.ops) == 1
        assert graph.ops[0] is matmul

        # MatmulOp should have relu=True
        assert matmul.relu is True

        # MatmulOp output should now be "out" (was "mid")
        assert matmul.C.name == "out"
        assert matmul.outputs[0].name == "out"

        # Intermediate tensor "mid" should be removed
        assert "mid" not in graph.tensors

        # "out" tensor should have matmul as producer
        out_tensor = graph.tensors["out"]
        assert out_tensor.producer is matmul

    def test_conv2d_relu_fusion(self):
        """Conv2DOp followed by ReLU ElementwiseOp should fuse."""
        graph, conv, relu = _make_conv2d_relu_graph()

        FusionPass().run(graph)

        assert len(graph.ops) == 1
        assert graph.ops[0] is conv
        assert conv.relu is True
        assert conv.output.name == "out"
        assert conv.outputs[0].name == "out"
        assert "mid" not in graph.tensors

    def test_clip_not_fused_into_matmul(self):
        """Clip(0, 6) must NOT fuse into a Matmul.

        AbstractMatmulTask has no clip_max field, so fusing would silently
        downgrade Clip(0, 6) to a plain ReLU — a wrong number, not an error.
        The Clip has to stay a separate op (which lowering then rejects
        loudly, because CPU_OPS has no 'clip' kernel either).
        """
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        mid = Tensor(name="mid", shape=(1, 256), dtype="float16")
        out = Tensor(name="out", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(mid)
        graph.add_tensor(out)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=mid)
        clip = ElementwiseOp(name="clip", op_type="Clip", inputs=[mid],
                             output=out, clip_min=0.0, clip_max=6.0)

        graph.add_op(matmul)
        graph.add_op(clip)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["out"])

        FusionPass().run(graph)

        assert len(graph.ops) == 2
        assert matmul.relu is False

    def test_no_fusion_multi_consumer(self):
        """Don't fuse ReLU if intermediate tensor has multiple consumers."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        mid = Tensor(name="mid", shape=(1, 256), dtype="float16")
        out_relu = Tensor(name="out_relu", shape=(1, 256), dtype="float16")
        out_sigmoid = Tensor(name="out_sigmoid", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(mid)
        graph.add_tensor(out_relu)
        graph.add_tensor(out_sigmoid)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=mid)
        relu = ElementwiseOp(name="relu", op_type="Relu", inputs=[mid], output=out_relu)
        sigmoid = ElementwiseOp(name="sigmoid", op_type="Sigmoid", inputs=[mid], output=out_sigmoid)

        graph.add_op(matmul)
        graph.add_op(relu)
        graph.add_op(sigmoid)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["out_relu", "out_sigmoid"])

        FusionPass().run(graph)

        # Should NOT fuse because mid has 2 consumers
        assert len(graph.ops) == 3
        assert matmul.relu is False

    def test_no_fusion_already_relu(self):
        """Don't double-fuse when producer already has relu=True."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        mid = Tensor(name="mid", shape=(1, 256), dtype="float16")
        out = Tensor(name="out", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(mid)
        graph.add_tensor(out)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=mid, relu=True)
        relu = ElementwiseOp(name="relu", op_type="Relu", inputs=[mid], output=out)

        graph.add_op(matmul)
        graph.add_op(relu)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["out"])

        FusionPass().run(graph)

        # Should NOT fuse because matmul already has relu=True
        assert len(graph.ops) == 2

    def test_silu_fusion_sigmoid_mul(self):
        """Sigmoid + Mul(x, sigmoid(x)) should fuse into SiLUOp."""
        graph = OpGraph()
        x = Tensor(name="x", shape=(1, 64), dtype="float16")
        sig = Tensor(name="sig", shape=(1, 64), dtype="float16")
        y = Tensor(name="y", shape=(1, 64), dtype="float16")

        graph.add_tensor(x)
        graph.add_tensor(sig)
        graph.add_tensor(y)

        sig_op = SigmoidOp(name="sigmoid", input=x, output=sig)
        mul_op = ElementwiseOp(name="mul", op_type="Mul", inputs=[x, sig], output=y)

        graph.add_op(sig_op)
        graph.add_op(mul_op)
        graph.set_inputs(["x"])
        graph.set_outputs(["y"])

        FusionPass().run(graph)

        assert len(graph.ops) == 1
        assert isinstance(graph.ops[0], SiLUOp)
        assert graph.ops[0].input.name == "x"
        assert graph.ops[0].output.name == "y"
        assert "sig" not in graph.tensors

    def test_matmul_bias_fusion(self):
        """MatmulOp followed by Add(bias) should fuse."""
        graph, matmul, add = _make_matmul_bias_graph()

        FusionPass().run(graph)

        # Add op should be gone
        assert len(graph.ops) == 1
        assert graph.ops[0] is matmul

        # MatmulOp should have bias set
        assert matmul.bias is not None
        assert matmul.bias.name == "bias"
        assert matmul.bias.shape == (256,)

        # MatmulOp output should now be "out"
        assert matmul.C.name == "out"
        assert "mid" not in graph.tensors

        # Bias tensor should be in matmul's inputs
        assert matmul.bias in matmul.inputs

    def test_conv2d_bias_fusion(self):
        """Conv2DOp followed by Add(bias) should fuse."""
        graph, conv, add = _make_conv2d_bias_graph()

        FusionPass().run(graph)

        assert len(graph.ops) == 1
        assert graph.ops[0] is conv
        assert conv.bias is not None
        assert conv.bias.name == "bias"
        assert conv.output.name == "out"
        assert "mid" not in graph.tensors

    def test_matmul_bias_relu_chain(self):
        """MatmulOp -> Add(bias) -> ReLU should fuse both."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        mid1 = Tensor(name="mid1", shape=(1, 256), dtype="float16")
        bias = Tensor(name="bias", shape=(256,), dtype="float16")
        mid2 = Tensor(name="mid2", shape=(1, 256), dtype="float16")
        out = Tensor(name="out", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(mid1)
        graph.add_tensor(bias)
        graph.add_tensor(mid2)
        graph.add_tensor(out)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=mid1)
        add = ElementwiseOp(name="add_bias", op_type="Add", inputs=[mid1, bias], output=mid2)
        relu = ElementwiseOp(name="relu", op_type="Relu", inputs=[mid2], output=out)

        graph.add_op(matmul)
        graph.add_op(add)
        graph.add_op(relu)

        graph.set_inputs(["A", "B", "bias"])
        graph.set_outputs(["out"])

        FusionPass().run(graph)

        # Both Add and ReLU should be fused
        assert len(graph.ops) == 1
        assert graph.ops[0] is matmul
        assert matmul.bias is not None
        assert matmul.relu is True
        assert matmul.C.name == "out"
        assert "mid1" not in graph.tensors
        assert "mid2" not in graph.tensors

    def test_graph_outputs_preserved(self):
        """Graph output set should be correct after fusion."""
        graph, matmul, relu = _make_matmul_relu_graph()

        FusionPass().run(graph)

        assert "out" in graph.outputs
        assert "mid" not in graph.outputs

    def test_bias_no_fusion_multi_consumer(self):
        """Don't fuse bias if compute output has multiple consumers."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        mid = Tensor(name="mid", shape=(1, 256), dtype="float16")
        bias = Tensor(name="bias", shape=(256,), dtype="float16")
        out_add = Tensor(name="out_add", shape=(1, 256), dtype="float16")
        out_sig = Tensor(name="out_sig", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(mid)
        graph.add_tensor(bias)
        graph.add_tensor(out_add)
        graph.add_tensor(out_sig)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=mid)
        add = ElementwiseOp(name="add_bias", op_type="Add", inputs=[mid, bias], output=out_add)
        sig = ElementwiseOp(name="sigmoid", op_type="Sigmoid", inputs=[mid], output=out_sig)

        graph.add_op(matmul)
        graph.add_op(add)
        graph.add_op(sig)

        graph.set_inputs(["A", "B", "bias"])
        graph.set_outputs(["out_add", "out_sig"])

        FusionPass().run(graph)

        # Should NOT fuse because mid has 2 consumers
        assert len(graph.ops) == 3
        assert matmul.bias is None

    def test_rotary_gqa_fusion(self):
        """RotaryEmbedding(q/k)+GQA should fuse into one GQA op with rotary inputs."""
        graph = OpGraph()
        q = Tensor(name="q", shape=(1, 1, 64), dtype="float32")
        k = Tensor(name="k", shape=(1, 1, 64), dtype="float32")
        v = Tensor(name="v", shape=(1, 1, 64), dtype="float32")
        pos = Tensor(name="pos", shape=(1, 1), dtype="int64")
        cos = Tensor(name="cos", shape=(8192, 32), dtype="float32")
        sin = Tensor(name="sin", shape=(8192, 32), dtype="float32")
        q_rot = Tensor(name="q_rot", shape=(1, 1, 64), dtype="float32")
        k_rot = Tensor(name="k_rot", shape=(1, 1, 64), dtype="float32")
        out = Tensor(name="out", shape=(1, 1, 64), dtype="float32")

        for t in [q, k, v, pos, cos, sin, q_rot, k_rot, out]:
            graph.add_tensor(t)

        rope_q = RotaryEmbeddingOp("rope_q", q, pos, cos, sin, q_rot)
        rope_k = RotaryEmbeddingOp("rope_k", k, pos, cos, sin, k_rot)
        gqa = GroupQueryAttentionOp(
            name="gqa",
            query=q_rot,
            key=k_rot,
            value=v,
            output=out,
            num_heads=2,
            kv_num_heads=2,
            scale=1.0,
        )
        graph.add_op(rope_q)
        graph.add_op(rope_k)
        graph.add_op(gqa)
        graph.set_inputs(["q", "k", "v", "pos", "cos", "sin"])
        graph.set_outputs(["out"])

        FusionPass().run(graph)
        assert len(graph.ops) == 1
        fused = graph.ops[0]
        assert isinstance(fused, GroupQueryAttentionOp)
        assert fused.query.name == "q"
        assert fused.key.name == "k"
        assert fused.rotary_position_ids is not None
        assert fused.rotary_cos_cache is not None
        assert fused.rotary_sin_cache is not None
        assert "q_rot" not in graph.tensors
        assert "k_rot" not in graph.tensors


# ===================================================================
# Lowering integration tests (no hardware — verify task structure)
# ===================================================================

class TestFusionLowering:
    """Verify fusion integrates correctly with the lowering pass."""

    def test_matmul_relu_lowered(self):
        """Fused matmul+relu lowers to single MatmulTask with relu=True."""
        graph, _, _ = _make_matmul_relu_graph()

        npu_graph = LoweringPass().run(graph)

        # Should be 1 task (fused matmul+relu)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractMatmulTask)
        assert task.relu is True

    def test_matmul_bias_lowered(self):
        """Fused matmul+bias lowers to MatmulTask + EW Add task."""
        graph, _, _ = _make_matmul_bias_graph()

        npu_graph = LoweringPass().run(graph)

        # Should be 2 tasks: compute + bias EW
        assert len(npu_graph.tasks) == 2
        compute_task = npu_graph.tasks[0]
        bias_task = npu_graph.tasks[1]

        assert isinstance(compute_task, AbstractMatmulTask)
        assert isinstance(bias_task, AbstractElementwiseTask)
        assert bias_task.op_type == "Add"
        assert bias_task.op_name == "matmul_bias"

        # Bias task should have 2 inputs (output buffer + bias) and 1 output
        assert len(bias_task.inputs) == 2
        assert len(bias_task.outputs) == 1

        # The bias task output should share the same handle as the compute output
        assert bias_task.outputs[0] is compute_task.outputs[0]

    def test_matmul_bias_relu_lowered(self):
        """Fused matmul+bias+relu lowers to MatmulTask(relu=True) + EW Add."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        mid1 = Tensor(name="mid1", shape=(1, 256), dtype="float16")
        bias = Tensor(name="bias", shape=(256,), dtype="float16")
        mid2 = Tensor(name="mid2", shape=(1, 256), dtype="float16")
        out = Tensor(name="out", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(mid1)
        graph.add_tensor(bias)
        graph.add_tensor(mid2)
        graph.add_tensor(out)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=mid1)
        add = ElementwiseOp(name="add_bias", op_type="Add", inputs=[mid1, bias], output=mid2)
        relu = ElementwiseOp(name="relu", op_type="Relu", inputs=[mid2], output=out)

        graph.add_op(matmul)
        graph.add_op(add)
        graph.add_op(relu)
        graph.set_inputs(["A", "B", "bias"])
        graph.set_outputs(["out"])

        npu_graph = LoweringPass().run(graph)

        # 2 tasks: fused matmul(relu=True) + bias EW
        assert len(npu_graph.tasks) == 2
        assert isinstance(npu_graph.tasks[0], AbstractMatmulTask)
        assert npu_graph.tasks[0].relu is True
        assert isinstance(npu_graph.tasks[1], AbstractElementwiseTask)
        assert npu_graph.tasks[1].op_type == "Add"

    def test_no_regression_standalone_matmul(self):
        """Standalone matmul (no fusion candidates) still works."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(1, 128), dtype="float16")
        B = Tensor(name="B", shape=(128, 256), dtype="float16")
        C = Tensor(name="C", shape=(1, 256), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        matmul = MatmulOp(name="matmul", A=A, B=B, C=C)
        graph.add_op(matmul)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        npu_graph = LoweringPass().run(graph)

        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractMatmulTask)
        assert npu_graph.tasks[0].relu is False

    def test_rotary_gqa_fused_lowers_to_single_cpu_task(self):
        """After fusion, rotary+gqa lowers to one CPU GQA task (with rotary flag)."""
        graph = OpGraph()
        q = Tensor(name="q", shape=(1, 1, 64), dtype="float32")
        k = Tensor(name="k", shape=(1, 1, 64), dtype="float32")
        v = Tensor(name="v", shape=(1, 1, 64), dtype="float32")
        pos = Tensor(name="pos", shape=(1, 1), dtype="int64")
        cos = Tensor(name="cos", shape=(8192, 32), dtype="float32")
        sin = Tensor(name="sin", shape=(8192, 32), dtype="float32")
        q_rot = Tensor(name="q_rot", shape=(1, 1, 64), dtype="float32")
        k_rot = Tensor(name="k_rot", shape=(1, 1, 64), dtype="float32")
        out = Tensor(name="out", shape=(1, 1, 64), dtype="float32")

        for t in [q, k, v, pos, cos, sin, q_rot, k_rot, out]:
            graph.add_tensor(t)

        graph.add_op(RotaryEmbeddingOp("rope_q", q, pos, cos, sin, q_rot))
        graph.add_op(RotaryEmbeddingOp("rope_k", k, pos, cos, sin, k_rot))
        graph.add_op(GroupQueryAttentionOp(
            name="gqa",
            query=q_rot,
            key=k_rot,
            value=v,
            output=out,
            num_heads=2,
            kv_num_heads=2,
            scale=1.0,
        ))
        graph.set_inputs(["q", "k", "v", "pos", "cos", "sin"])
        graph.set_outputs(["out"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == "group_query_attention"
        assert task.op_params.get("has_rotary", False) is True


# ===================================================================
# Hardware integration tests
# ===================================================================

@pytest.mark.hw
class TestFusionHardware:
    """Hardware integration tests for fusion pass."""

    def test_conv2d_relu_fused_matches_direct(self):
        """Conv2D+ReLU via fusion pass matches Conv2D(relu=True) direct."""
        from npu.runtime import CompiledModel
        from tests.conftest import conv2d_ref, conv2d_atol

        H, W, C, N, kH, kW, stride = 32, 32, 3, 16, 3, 3, 1
        np.random.seed(42)
        inp = (np.random.randn(H, W, C).astype(np.float32) * 0.5)
        weights = (np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1)

        ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride, relu=True)
        atol = conv2d_atol(C, kH, kW)

        # Build graph with separate conv2d + relu (fusion pass will merge them)
        graph, _, _ = _make_conv2d_relu_graph(H, W, C, N, kH, kW, stride)

        with CompiledModel(graph, weights={"weight": weights}) as model:
            result = model(input=inp)
            npu_out = result["out"]

        assert npu_out is not None
        assert npu_out.shape == ref.shape
        max_diff = float(np.max(np.abs(npu_out - ref)))
        assert max_diff < atol, f"max_diff={max_diff:.4f} (atol={atol})"

    def test_matmul_relu_fused(self):
        """Matmul+ReLU via fusion pass matches matmul(relu=True) direct."""
        from npu.runtime import CompiledModel

        M, K, N = 1, 128, 256
        np.random.seed(42)
        A_data = (np.random.randn(M, K).astype(np.float32) * 0.5)
        B_data = (np.random.randn(K, N).astype(np.float32) * 0.1)

        # CPU reference: matmul + relu
        ref = A_data.astype(np.float16).astype(np.float32) @ B_data.astype(np.float16).astype(np.float32)
        ref = np.maximum(ref, 0)

        # Build graph with separate matmul + relu
        graph, _, _ = _make_matmul_relu_graph(M, K, N)

        with CompiledModel(graph, weights={"B": B_data}) as model:
            result = model(A=A_data)
            npu_out = result["out"]

        assert npu_out is not None
        assert npu_out.shape == ref.shape
        max_diff = float(np.max(np.abs(npu_out - ref)))
        assert max_diff < 1.0, f"max_diff={max_diff:.4f}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
