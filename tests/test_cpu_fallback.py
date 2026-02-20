#!/usr/bin/env python3
"""Unit tests for CPU fallback infrastructure."""

import pytest
import numpy as np

from npu.runtime.cpu_ops import CPU_OPS
from npu.backend.abstract import AbstractCpuTask
from npu.backend.abstract import AbstractLutUploadTask, AbstractSigmoidTask
from npu.ir import (
    Tensor, OpGraph, SoftmaxOp, TransposeOp, SliceOp,
    GatherOp, ScatterNDOp, WhereOp, EqualOp, ConcatOp, RoPEOp,
    RMSNormOp, SkipRMSNormOp, GroupQueryAttentionOp, ShapeOp, ReduceSumOp, RotaryEmbeddingOp,
    PowOp, SqrtOp, SplitOp, LayerNormOp, SigmoidCpuOp, SigmoidOp,
)
from npu.lowering import LoweringPass


# =============================================================================
# CPU op unit tests
# =============================================================================

class TestCpuOps:
    """Tests for individual CPU op implementations."""

    def test_softmax(self):
        x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        [result] = CPU_OPS['softmax']([x], {'axis': -1})
        expected = np.exp(x - np.max(x)) / np.sum(np.exp(x - np.max(x)))
        np.testing.assert_allclose(result, expected, rtol=1e-5)
        # Sum to 1
        np.testing.assert_allclose(result.sum(), 1.0, rtol=1e-5)

    def test_softmax_2d(self):
        x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        [result] = CPU_OPS['softmax']([x], {'axis': 0})
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result.sum(axis=0), [1.0, 1.0], rtol=1e-5)

    def test_equal(self):
        a = np.array([1, 2, 3], dtype=np.float32)
        b = np.array([1, 0, 3], dtype=np.float32)
        [result] = CPU_OPS['equal']([a, b], {})
        np.testing.assert_array_equal(result, [True, False, True])

    def test_where(self):
        cond = np.array([True, False, True])
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        [result] = CPU_OPS['where']([cond, x, y], {})
        np.testing.assert_array_equal(result, [1.0, 5.0, 3.0])

    def test_gather(self):
        data = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        indices = np.array([0, 2], dtype=np.int64)
        [result] = CPU_OPS['gather']([data, indices], {'axis': 0})
        np.testing.assert_array_equal(result, [[1, 2], [5, 6]])

    def test_scatternd(self):
        data = np.zeros(8, dtype=np.float32)
        indices = np.array([[4], [3], [1], [7]], dtype=np.int64)
        updates = np.array([9, 10, 11, 12], dtype=np.float32)
        [result] = CPU_OPS['scatternd']([data, indices, updates], {})
        expected = np.array([0, 11, 0, 10, 9, 0, 0, 12], dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_transpose(self):
        x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        [result] = CPU_OPS['transpose']([x], {'perm': [1, 0]})
        np.testing.assert_array_equal(result, [[1, 4], [2, 5], [3, 6]])

    def test_slice(self):
        x = np.arange(10, dtype=np.float32)
        [result] = CPU_OPS['slice']([x], {
            'starts': [2], 'ends': [7], 'axes': [0], 'steps': [1],
        })
        np.testing.assert_array_equal(result, [2, 3, 4, 5, 6])

    def test_slice_step(self):
        x = np.arange(10, dtype=np.float32)
        [result] = CPU_OPS['slice']([x], {
            'starts': [0], 'ends': [10], 'axes': [0], 'steps': [2],
        })
        np.testing.assert_array_equal(result, [0, 2, 4, 6, 8])

    def test_pow(self):
        base = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        exp = np.array([2.0], dtype=np.float32)
        [result] = CPU_OPS['pow']([base, exp], {})
        np.testing.assert_allclose(result, [1.0, 4.0, 9.0])

    def test_pow_elementwise(self):
        base = np.array([2.0, 3.0, 4.0], dtype=np.float32)
        exp = np.array([3.0, 2.0, 0.5], dtype=np.float32)
        [result] = CPU_OPS['pow']([base, exp], {})
        np.testing.assert_allclose(result, [8.0, 9.0, 2.0])

    def test_sqrt(self):
        x = np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32)
        [result] = CPU_OPS['sqrt']([x], {})
        np.testing.assert_allclose(result, [1.0, 2.0, 3.0, 4.0])

    def test_split_equal(self):
        x = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.float32)
        results = CPU_OPS['split']([x], {'axis': 1, 'split_sizes': [2, 2, 2]})
        assert len(results) == 3
        np.testing.assert_array_equal(results[0], [[1, 2]])
        np.testing.assert_array_equal(results[1], [[3, 4]])
        np.testing.assert_array_equal(results[2], [[5, 6]])

    def test_split_unequal(self):
        x = np.arange(10, dtype=np.float32).reshape(1, 10)
        results = CPU_OPS['split']([x], {'axis': 1, 'split_sizes': [3, 3, 4]})
        assert len(results) == 3
        np.testing.assert_array_equal(results[0], [[0, 1, 2]])
        np.testing.assert_array_equal(results[1], [[3, 4, 5]])
        np.testing.assert_array_equal(results[2], [[6, 7, 8, 9]])

    def test_layer_norm_basic(self):
        """LayerNorm with weight and bias."""
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        weight = np.ones(4, dtype=np.float32)
        bias = np.zeros(4, dtype=np.float32)
        [result] = CPU_OPS['layer_norm']([x, weight, bias],
                                         {'eps': 1e-5, 'normalized_shape': [4]})
        assert result.dtype == np.float16
        expected = (x - 2.5) / np.sqrt(1.25 + 1e-5)
        np.testing.assert_allclose(result.astype(np.float32), expected, rtol=1e-3)

    def test_layer_norm_with_affine(self):
        """LayerNorm with non-trivial weight/bias."""
        x = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
        weight = np.array([2.0, 2.0, 2.0], dtype=np.float32)
        bias = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        [result] = CPU_OPS['layer_norm']([x, weight, bias],
                                         {'eps': 1e-5, 'normalized_shape': [3]})
        assert result.dtype == np.float16
        mean = 1.0
        var = 2.0 / 3.0
        normed = (x - mean) / np.sqrt(var + 1e-5)
        expected = normed * 2.0 + 1.0
        np.testing.assert_allclose(result.astype(np.float32), expected, rtol=1e-3)

    def test_layer_norm_no_affine(self):
        """LayerNorm without weight or bias."""
        x = np.array([[1.0, 3.0]], dtype=np.float32)
        [result] = CPU_OPS['layer_norm']([x],
                                         {'eps': 1e-5, 'normalized_shape': [2]})
        assert result.dtype == np.float16
        mean = 2.0
        var = 1.0
        expected = (x - mean) / np.sqrt(var + 1e-5)
        np.testing.assert_allclose(result.astype(np.float32), expected, rtol=1e-3)

    def test_sigmoid(self):
        """Sigmoid: 1/(1+exp(-x))."""
        x = np.array([[0.0, 1.0, -1.0, 10.0]], dtype=np.float32)
        [result] = CPU_OPS['sigmoid']([x], {})
        assert result.dtype == np.float16
        expected = 1.0 / (1.0 + np.exp(-x))
        np.testing.assert_allclose(result.astype(np.float32), expected, rtol=1e-3)

    def test_sigmoid_large(self):
        """Sigmoid on larger 2D input."""
        x = np.random.randn(4, 8).astype(np.float32)
        [result] = CPU_OPS['sigmoid']([x], {})
        assert result.shape == (4, 8)
        assert result.dtype == np.float16
        expected = 1.0 / (1.0 + np.exp(-x))
        np.testing.assert_allclose(result.astype(np.float32), expected, rtol=1e-3)

    def test_concat(self):
        a = np.array([[1.0, 2.0]], dtype=np.float32)
        b = np.array([[3.0, 4.0]], dtype=np.float32)
        [result] = CPU_OPS['concat']([a, b], {'axis': -1})
        np.testing.assert_array_equal(result, [[1.0, 2.0, 3.0, 4.0]])

    def test_rope(self):
        # x shape [1, 4], half=2
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        cos = np.ones_like(x, dtype=np.float32)
        sin = np.zeros_like(x, dtype=np.float32)
        [result] = CPU_OPS['rope']([x, cos, sin], {})
        np.testing.assert_array_equal(result, x)

    def test_rmsnorm(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        w = np.ones((4,), dtype=np.float32)
        [result] = CPU_OPS['rmsnorm']([x, w], {'eps': 0.0, 'axis': -1})
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
        expected = x / rms
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)

    def test_skip_rmsnorm_with_residual_out(self):
        x = np.array([[1.0, 2.0]], dtype=np.float32)
        skip = np.array([[0.5, -0.5]], dtype=np.float32)
        w = np.ones((2,), dtype=np.float32)
        normed, residual = CPU_OPS['skip_rmsnorm'](
            [x, skip, w], {'eps': 0.0, 'axis': -1, 'return_residual': True})
        expected_residual = x + skip
        np.testing.assert_allclose(residual, expected_residual, rtol=1e-5, atol=1e-5)
        rms = np.sqrt(np.mean(expected_residual * expected_residual, axis=-1, keepdims=True))
        expected_normed = expected_residual / rms
        np.testing.assert_allclose(normed, expected_normed, rtol=1e-5, atol=1e-5)

    def test_group_query_attention(self):
        # B=1, Sq=1, Hq=2, Hkv=1, D=2
        q = np.array([[[1.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
        k = np.array([[[1.0, 0.0]]], dtype=np.float32)
        v = np.array([[[0.5, 1.5]]], dtype=np.float32)
        [out] = CPU_OPS['group_query_attention'](
            [q, k, v],
            {'num_heads': 2, 'kv_num_heads': 1, 'scale': 1.0, 'output_count': 1},
        )
        assert out.shape == (1, 1, 4)

    def test_group_query_attention_matches_repeat_reference(self):
        """Grouped-head implementation should match legacy repeat-based reference."""
        rng = np.random.default_rng(0)
        B, Sq, Sk = 1, 2, 3
        num_heads, kv_heads, d = 4, 2, 8
        q = rng.standard_normal((B, Sq, num_heads * d), dtype=np.float32)
        k = rng.standard_normal((B, Sk, kv_heads * d), dtype=np.float32)
        v = rng.standard_normal((B, Sk, kv_heads * d), dtype=np.float32)
        scale = 1.0 / np.sqrt(d)

        [out] = CPU_OPS['group_query_attention'](
            [q, k, v],
            {'num_heads': num_heads, 'kv_num_heads': kv_heads, 'scale': scale, 'output_count': 1},
        )

        # Reference with explicit repeat across KV groups.
        qh = q.reshape(B, Sq, num_heads, d).transpose(0, 2, 1, 3)
        kh = k.reshape(B, Sk, kv_heads, d).transpose(0, 2, 1, 3)
        vh = v.reshape(B, Sk, kv_heads, d).transpose(0, 2, 1, 3)
        rep = num_heads // kv_heads
        kh_rep = np.repeat(kh, rep, axis=1)
        vh_rep = np.repeat(vh, rep, axis=1)
        scores = np.matmul(qh, np.swapaxes(kh_rep, -1, -2)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ref = np.matmul(probs, vh_rep).transpose(0, 2, 1, 3).reshape(B, Sq, num_heads * d)

        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    def test_shape(self):
        x = np.zeros((2, 3, 4), dtype=np.float32)
        [out] = CPU_OPS['shape']([x], {})
        np.testing.assert_array_equal(out, np.array([2, 3, 4], dtype=np.int64))

    def test_reducesum(self):
        x = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        [out] = CPU_OPS['reducesum']([x], {'axes': [2], 'keepdims': True})
        expected = np.sum(x, axis=2, keepdims=True)
        np.testing.assert_allclose(out, expected, rtol=1e-5)

    def test_sub_div_relu_tanh(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([0.5, 1.0, 1.5], dtype=np.float32)
        [sub] = CPU_OPS['sub']([a, b], {})
        [div] = CPU_OPS['div']([a, b], {})
        [relu] = CPU_OPS['relu']([np.array([-1.0, 0.0, 2.0], dtype=np.float32)], {})
        [tanh] = CPU_OPS['tanh']([a], {})
        np.testing.assert_allclose(sub, np.array([0.5, 1.0, 1.5], dtype=np.float32), rtol=1e-5)
        np.testing.assert_allclose(div, np.array([2.0, 2.0, 2.0], dtype=np.float32), rtol=1e-5)
        np.testing.assert_array_equal(relu, np.array([0.0, 0.0, 2.0], dtype=np.float32))
        np.testing.assert_allclose(tanh, np.tanh(a), rtol=1e-5)

    def test_rotary_embedding(self):
        x = np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32)  # groups=1, d_half=2
        pos = np.array([[0]], dtype=np.int64)
        cos = np.array([[1.0, 1.0]], dtype=np.float32)
        sin = np.array([[0.0, 0.0]], dtype=np.float32)
        [out] = CPU_OPS['rotary_embedding']([x, pos, cos, sin], {})
        np.testing.assert_allclose(out, x, rtol=1e-5, atol=1e-5)


# =============================================================================
# AbstractCpuTask tests
# =============================================================================

class TestAbstractCpuTask:
    """Tests for AbstractCpuTask dataclass."""

    def test_creation(self):
        task = AbstractCpuTask(
            op_name='test_softmax',
            cpu_op='softmax',
            op_params={'axis': -1},
            input_shapes=[(1, 10)],
            output_shapes=[(1, 10)],
        )
        assert task.op_name == 'test_softmax'
        assert task.cpu_op == 'softmax'
        assert task.op_params == {'axis': -1}
        assert task.allow_fuse is False
        assert task.inputs == []
        assert task.outputs == []

    def test_default_params(self):
        task = AbstractCpuTask(op_name='test', cpu_op='equal')
        assert task.op_params == {}
        assert task.input_shapes == []
        assert task.output_shapes == []

    def test_repr(self):
        task = AbstractCpuTask(
            op_name='my_op',
            cpu_op='gather',
            op_params={'axis': 0},
        )
        r = repr(task)
        assert 'my_op' in r
        assert 'gather' in r


# =============================================================================
# Lowering integration tests — ops produce correct AbstractCpuTask
# =============================================================================

class TestCpuOpsLowering:
    """Tests that CPU-fallback ops lower to AbstractCpuTask."""

    def test_softmax_lowers_to_cpu_task(self):
        graph = OpGraph()
        inp = Tensor(name="input", shape=(1, 10), dtype="float32")
        out = Tensor(name="output", shape=(1, 10), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(SoftmaxOp(name="sm1", input=inp, output=out, axis=-1))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'softmax'
        assert task.op_params == {'axis': -1}

    def test_equal_lowers_to_cpu_task(self):
        graph = OpGraph()
        a = Tensor(name="a", shape=(4, 5), dtype="float32")
        b = Tensor(name="b", shape=(4, 5), dtype="float32")
        out = Tensor(name="output", shape=(4, 5), dtype="float32")
        graph.add_tensor(a)
        graph.add_tensor(b)
        graph.add_tensor(out)
        graph.add_op(EqualOp(name="eq1", a=a, b=b, output=out))
        graph.set_inputs(["a", "b"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'equal'

    def test_gather_lowers_to_cpu_task(self):
        graph = OpGraph()
        inp = Tensor(name="data", shape=(10, 64), dtype="float32")
        idx = Tensor(name="indices", shape=(3,), dtype="int64")
        out = Tensor(name="output", shape=(3, 64), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(idx)
        graph.add_tensor(out)
        graph.add_op(GatherOp(name="g1", input=inp, indices=idx, output=out, axis=0))
        graph.set_inputs(["data", "indices"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'gather'
        assert npu_graph.tasks[0].op_params == {'axis': 0}

    def test_where_lowers_to_cpu_task(self):
        graph = OpGraph()
        cond = Tensor(name="cond", shape=(2, 3), dtype="bool")
        x = Tensor(name="x", shape=(2, 3), dtype="float32")
        y = Tensor(name="y", shape=(2, 3), dtype="float32")
        out = Tensor(name="output", shape=(2, 3), dtype="float32")
        graph.add_tensor(cond)
        graph.add_tensor(x)
        graph.add_tensor(y)
        graph.add_tensor(out)
        graph.add_op(WhereOp(name="w1", condition=cond, x=x, y=y, output=out))
        graph.set_inputs(["cond", "x", "y"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'where'

    def test_scatternd_lowers_to_cpu_task(self):
        graph = OpGraph()
        data = Tensor(name="data", shape=(8,), dtype="float32")
        idx = Tensor(name="indices", shape=(4, 1), dtype="int64")
        upd = Tensor(name="updates", shape=(4,), dtype="float32")
        out = Tensor(name="output", shape=(8,), dtype="float32")
        graph.add_tensor(data)
        graph.add_tensor(idx)
        graph.add_tensor(upd)
        graph.add_tensor(out)
        graph.add_op(ScatterNDOp(name="sn1", data=data, indices=idx, updates=upd, output=out))
        graph.set_inputs(["data", "indices", "updates"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'scatternd'

    def test_transpose_generic_lowers_to_cpu_task(self):
        """Non-NCHW→NHWC transpose should produce CPU task."""
        graph = OpGraph()
        inp = Tensor(name="input", shape=(2, 3), dtype="float32")
        out = Tensor(name="output", shape=(3, 2), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(TransposeOp(name="t1", input=inp, output=out, perm=(1, 0)))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'transpose'

    def test_slice_non_channel_lowers_to_cpu_task(self):
        """Non-channel-axis slice should produce CPU task."""
        graph = OpGraph()
        inp = Tensor(name="input", shape=(10,), dtype="float32")
        out = Tensor(name="output", shape=(5,), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(SliceOp(name="s1", input=inp, output=out,
                             starts=(2,), ends=(7,), axes=(0,), steps=(1,)))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'slice'

    def test_pow_lowers_to_cpu_task(self):
        graph = OpGraph()
        base = Tensor(name="base", shape=(2, 3), dtype="float32")
        exp = Tensor(name="exp", shape=(1,), dtype="float32")
        out = Tensor(name="output", shape=(2, 3), dtype="float32")
        graph.add_tensor(base)
        graph.add_tensor(exp)
        graph.add_tensor(out)
        graph.add_op(PowOp(name="pow1", base=base, exponent=exp, output=out))
        graph.set_inputs(["base", "exp"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'pow'

    def test_sqrt_lowers_to_cpu_task(self):
        graph = OpGraph()
        inp = Tensor(name="input", shape=(4, 5), dtype="float32")
        out = Tensor(name="output", shape=(4, 5), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(SqrtOp(name="sqrt1", input=inp, output=out))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'sqrt'

    def test_layernorm_lowers_to_cpu_task(self):
        """LayerNormOp should lower to AbstractCpuTask with cpu_op='layer_norm'."""
        graph = OpGraph()
        inp = Tensor(name="input", shape=(4, 8), dtype="float32")
        out = Tensor(name="output", shape=(4, 8), dtype="float32")
        w = Tensor(name="weight", shape=(8,), dtype="float32")
        b = Tensor(name="bias", shape=(8,), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_tensor(w)
        graph.add_tensor(b)
        graph.add_op(LayerNormOp(name="ln1", input=inp, output=out,
                                 normalized_shape=(8,), weight=w, bias=b, eps=1e-5))
        graph.set_inputs(["input", "weight", "bias"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'layer_norm'
        assert task.op_params['eps'] == 1e-5
        assert task.op_params['normalized_shape'] == [8]

    def test_sigmoid_cpu_lowers_to_cpu_task(self):
        """SigmoidCpuOp should lower to AbstractCpuTask with cpu_op='sigmoid'."""
        graph = OpGraph()
        inp = Tensor(name="input", shape=(4, 8), dtype="float32")
        out = Tensor(name="output", shape=(4, 8), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(SigmoidCpuOp(name="sig1", input=inp, output=out))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'sigmoid'

    def test_sigmoid_2d_lowers_to_npu_lut(self):
        """SigmoidOp on 2D input should lower to LUT upload + sigmoid tasks."""
        graph = OpGraph()
        inp = Tensor(name="input", shape=(4, 8), dtype="float32")
        out = Tensor(name="output", shape=(4, 8), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(SigmoidOp(name="sig1", input=inp, output=out))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 2
        assert isinstance(npu_graph.tasks[0], AbstractLutUploadTask)
        assert isinstance(npu_graph.tasks[1], AbstractSigmoidTask)

    def test_split_lowers_to_cpu_task(self):
        graph = OpGraph()
        inp = Tensor(name="input", shape=(1, 12), dtype="float32")
        o1 = Tensor(name="o1", shape=(1, 4), dtype="float32")
        o2 = Tensor(name="o2", shape=(1, 4), dtype="float32")
        o3 = Tensor(name="o3", shape=(1, 4), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(o1)
        graph.add_tensor(o2)
        graph.add_tensor(o3)
        graph.add_op(SplitOp(name="split1", input=inp, outputs=[o1, o2, o3],
                             axis=1, split_sizes=(4, 4, 4)))
        graph.set_inputs(["input"])
        graph.set_outputs(["o1", "o2", "o3"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'split'
        assert npu_graph.tasks[0].op_params == {'axis': 1, 'split_sizes': [4, 4, 4]}


# =============================================================================
# Segmented execution tests
# =============================================================================

class TestSegmentedExecution:
    """Tests for segmented NPU/CPU execution infrastructure."""

    def test_cpu_task_positions_tracked(self):
        """Verify cpu_task_positions is populated in ExecPlan metadata."""
        graph = OpGraph()
        inp = Tensor(name="input", shape=(1, 10), dtype="float32")
        out = Tensor(name="output", shape=(1, 10), dtype="float32")
        graph.add_tensor(inp)
        graph.add_tensor(out)
        graph.add_op(SoftmaxOp(name="sm1", input=inp, output=out, axis=-1))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)

        from npu.backend.allocator import Allocator
        from npu.runtime.exec_plan import ExecPlanBuilder
        from npu.backend.regcmd_gen import RegCmdGenerator

        BASE = 0xDEAD0000
        Allocator(base_addr=BASE).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=BASE).build(
            npu_graph, RegCmdGenerator(base_addr=BASE))

        assert 'cpu_task_positions' in plan.metadata
        assert len(plan.metadata['cpu_task_positions']) == 1
        assert plan.metadata['cpu_task_positions'][0] == 0

    def test_segment_building_mixed(self):
        """Verify segment building with NPU-CPU-NPU pattern."""
        from npu.ir import MatmulOp

        graph = OpGraph()
        inp_a = Tensor(name="A", shape=(1, 64), dtype="float32")
        inp_b1 = Tensor(name="B1", shape=(64, 64), dtype="float32")
        mid = Tensor(name="mid", shape=(1, 64), dtype="float32")
        softmax_out = Tensor(name="sm_out", shape=(1, 64), dtype="float32")
        inp_b2 = Tensor(name="B2", shape=(64, 32), dtype="float32")
        out = Tensor(name="output", shape=(1, 32), dtype="float32")

        for t in [inp_a, inp_b1, mid, softmax_out, inp_b2, out]:
            graph.add_tensor(t)

        graph.add_op(MatmulOp(name="mm1", A=inp_a, B=inp_b1, C=mid))
        graph.add_op(SoftmaxOp(name="sm1", input=mid, output=softmax_out, axis=-1))
        graph.add_op(MatmulOp(name="mm2", A=softmax_out, B=inp_b2, C=out))
        graph.set_inputs(["A", "B1", "B2"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)

        assert len(npu_graph.tasks) == 3
        assert isinstance(npu_graph.tasks[1], AbstractCpuTask)

        from npu.backend.allocator import Allocator
        from npu.runtime.exec_plan import ExecPlanBuilder
        from npu.backend.regcmd_gen import RegCmdGenerator

        BASE = 0xDEAD0000
        Allocator(base_addr=BASE).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=BASE).build(
            npu_graph, RegCmdGenerator(base_addr=BASE))

        assert plan.metadata['cpu_task_positions'][1] == 1
        assert len(plan.tasks) == 2
        assert len(plan.metadata['cpu_tasks']) == 1

    def test_no_cpu_fast_path(self):
        """Verify graphs without CPU tasks don't use segmented path."""
        from npu.ir import MatmulOp

        graph = OpGraph()
        inp_a = Tensor(name="A", shape=(1, 64), dtype="float32")
        inp_b = Tensor(name="B", shape=(64, 32), dtype="float32")
        out = Tensor(name="output", shape=(1, 32), dtype="float32")
        graph.add_tensor(inp_a)
        graph.add_tensor(inp_b)
        graph.add_tensor(out)
        graph.add_op(MatmulOp(name="mm1", A=inp_a, B=inp_b, C=out))
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["output"])

        npu_graph = LoweringPass().run(graph)

        from npu.backend.allocator import Allocator
        from npu.runtime.exec_plan import ExecPlanBuilder
        from npu.backend.regcmd_gen import RegCmdGenerator

        BASE = 0xDEAD0000
        Allocator(base_addr=BASE).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=BASE).build(
            npu_graph, RegCmdGenerator(base_addr=BASE))

        assert len(plan.metadata['cpu_tasks']) == 0
        assert len(plan.metadata['cpu_task_positions']) == 0

    def test_concat_2d_lowers_to_cpu_task(self):
        graph = OpGraph()
        a = Tensor(name="a", shape=(1, 4), dtype="float32")
        b = Tensor(name="b", shape=(1, 4), dtype="float32")
        out = Tensor(name="out", shape=(1, 8), dtype="float32")
        graph.add_tensor(a)
        graph.add_tensor(b)
        graph.add_tensor(out)
        graph.add_op(ConcatOp(name="cat1", concat_inputs=[a, b], output=out, axis=-1))
        graph.set_inputs(["a", "b"])
        graph.set_outputs(["out"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'concat'

    def test_rope_lowers_to_cpu_task_without_decompose(self):
        # Direct RoPEOp lowering path remains as a fallback.
        graph = OpGraph()
        x = Tensor(name="x", shape=(1, 8), dtype="float32")
        cos = Tensor(name="cos", shape=(1, 8), dtype="float32")
        sin = Tensor(name="sin", shape=(1, 8), dtype="float32")
        out = Tensor(name="out", shape=(1, 8), dtype="float32")
        graph.add_tensor(x)
        graph.add_tensor(cos)
        graph.add_tensor(sin)
        graph.add_tensor(out)
        rope = RoPEOp(name="rope1", input=x, cos=cos, sin=sin, output=out)
        # Call to_task directly (decomposition pass runs only in LoweringPass)
        tasks = rope.to_task({})
        assert len(tasks) == 1
        assert isinstance(tasks[0], AbstractCpuTask)
        assert tasks[0].cpu_op == 'rope'

    def test_rmsnorm_lowers_to_cpu_task(self):
        graph = OpGraph()
        x = Tensor(name="x", shape=(1, 16), dtype="float32")
        w = Tensor(name="w", shape=(16,), dtype="float32")
        y = Tensor(name="y", shape=(1, 16), dtype="float32")
        graph.add_tensor(x)
        graph.add_tensor(w)
        graph.add_tensor(y)
        graph.add_op(RMSNormOp(name="rms1", input=x, weight=w, output=y, eps=1e-5, axis=-1))
        graph.set_inputs(["x"])
        graph.set_outputs(["y"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'rmsnorm'

    def test_skip_rmsnorm_lowers_to_cpu_task(self):
        graph = OpGraph()
        x = Tensor(name="x", shape=(1, 16), dtype="float32")
        skip = Tensor(name="skip", shape=(1, 16), dtype="float32")
        w = Tensor(name="w", shape=(16,), dtype="float32")
        y = Tensor(name="y", shape=(1, 16), dtype="float32")
        y_res = Tensor(name="y_res", shape=(1, 16), dtype="float32")
        graph.add_tensor(x)
        graph.add_tensor(skip)
        graph.add_tensor(w)
        graph.add_tensor(y)
        graph.add_tensor(y_res)
        graph.add_op(SkipRMSNormOp(
            name="skip_rms1", input=x, residual=skip, weight=w,
            output=y, residual_out=y_res, eps=1e-5, axis=-1))
        graph.set_inputs(["x", "skip"])
        graph.set_outputs(["y", "y_res"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'skip_rmsnorm'

    def test_group_query_attention_lowers_to_cpu_task(self):
        graph = OpGraph()
        q = Tensor(name="q", shape=(1, 1, 16), dtype="float32")
        k = Tensor(name="k", shape=(1, 1, 8), dtype="float32")
        v = Tensor(name="v", shape=(1, 1, 8), dtype="float32")
        out = Tensor(name="out", shape=(1, 1, 16), dtype="float32")
        graph.add_tensor(q)
        graph.add_tensor(k)
        graph.add_tensor(v)
        graph.add_tensor(out)
        graph.add_op(GroupQueryAttentionOp(
            name="gqa1",
            query=q,
            key=k,
            value=v,
            past_key=None,
            past_value=None,
            attn_mask=None,
            seqlens_k=None,
            output=out,
            num_heads=4,
            kv_num_heads=2,
            scale=0.5,
        ))
        graph.set_inputs(["q", "k", "v"])
        graph.set_outputs(["out"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'group_query_attention'

    def test_shape_lowers_to_cpu_task(self):
        graph = OpGraph()
        x = Tensor(name="x", shape=(2, 3, 4), dtype="float32")
        y = Tensor(name="y", shape=(3,), dtype="int64")
        graph.add_tensor(x)
        graph.add_tensor(y)
        graph.add_op(ShapeOp(name="shape1", input=x, output=y))
        graph.set_inputs(["x"])
        graph.set_outputs(["y"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'shape'

    def test_reducesum_lowers_to_cpu_task(self):
        graph = OpGraph()
        x = Tensor(name="x", shape=(2, 3, 4), dtype="float32")
        y = Tensor(name="y", shape=(2, 3, 1), dtype="float32")
        graph.add_tensor(x)
        graph.add_tensor(y)
        graph.add_op(ReduceSumOp(name="rs1", input=x, output=y, axes=(2,), keepdims=True))
        graph.set_inputs(["x"])
        graph.set_outputs(["y"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'reducesum'

    def test_rotary_embedding_lowers_to_cpu_task(self):
        graph = OpGraph()
        x = Tensor(name="x", shape=(1, 1, 64), dtype="float32")
        pos = Tensor(name="pos", shape=(1, 1), dtype="int64")
        cos = Tensor(name="cos", shape=(8192, 32), dtype="float32")
        sin = Tensor(name="sin", shape=(8192, 32), dtype="float32")
        y = Tensor(name="y", shape=(1, 1, 64), dtype="float32")
        graph.add_tensor(x)
        graph.add_tensor(pos)
        graph.add_tensor(cos)
        graph.add_tensor(sin)
        graph.add_tensor(y)
        graph.add_op(RotaryEmbeddingOp(
            name="rope_ort1",
            input=x,
            position_ids=pos,
            cos_cache=cos,
            sin_cache=sin,
            output=y,
        ))
        graph.set_inputs(["x", "pos", "cos", "sin"])
        graph.set_outputs(["y"])

        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'rotary_embedding'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
