#!/usr/bin/env python3
"""End-to-end tests for SmolVLM vision encoder shard compilation.

SmolVLM's vision encoder (SigLIP ViT, 12 layers) is split into 24 shards
(12 attn + 12 MLP blocks). Each shard is a PyTorch UniversalBlock exported
to ONNX at opset 12.

At opset 12, F.layer_norm decomposes into 9 nodes:
    ReduceMean → Sub → Pow(2) → ReduceMean → Add(eps) → Sqrt → Div → Mul(γ) → Add(β)

The attention block also uses torch.chunk (→ Split op) and Softmax.

These tests verify:
1. MLP shard: LayerNorm fusion → fully NPU (no CPU ops needed)
2. Attn shard: LayerNorm fusion + Split/Softmax CPU fallback + segmented execution
"""

import pytest
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from npu.onnx import PatternMatcher
from npu.ir import (LayerNormOp, MatmulOp, ElementwiseOp, SoftmaxOp,
                    SplitOp, PowOp, SqrtOp, ReduceMeanOp)


def _make_decomposed_layernorm(prefix, input_name, output_name, hidden,
                                gamma_name, beta_name, eps=1e-5):
    """Create 9-node decomposed LayerNorm subgraph.

    Returns (nodes, initializers, value_infos).
    """
    eps_name = f'{prefix}_eps'
    exp_name = f'{prefix}_exp'

    eps_val = np.array([eps], dtype=np.float32)
    exp_val = np.array([2.0], dtype=np.float32)

    initializers = [
        helper.make_tensor(eps_name, TensorProto.FLOAT, [1], eps_val),
        helper.make_tensor(exp_name, TensorProto.FLOAT, [1], exp_val),
    ]

    mean_name = f'{prefix}_mean'
    centered_name = f'{prefix}_centered'
    squared_name = f'{prefix}_squared'
    var_name = f'{prefix}_var'
    var_eps_name = f'{prefix}_var_eps'
    std_name = f'{prefix}_std'
    normed_name = f'{prefix}_normed'
    scaled_name = f'{prefix}_scaled'

    nodes = [
        helper.make_node('ReduceMean', [input_name], [mean_name],
                         name=f'{prefix}_rm1', axes=[-1], keepdims=1),
        helper.make_node('Sub', [input_name, mean_name], [centered_name],
                         name=f'{prefix}_sub'),
        helper.make_node('Pow', [centered_name, exp_name], [squared_name],
                         name=f'{prefix}_pow'),
        helper.make_node('ReduceMean', [squared_name], [var_name],
                         name=f'{prefix}_rm2', axes=[-1], keepdims=1),
        helper.make_node('Add', [var_name, eps_name], [var_eps_name],
                         name=f'{prefix}_add_eps'),
        helper.make_node('Sqrt', [var_eps_name], [std_name],
                         name=f'{prefix}_sqrt'),
        helper.make_node('Div', [centered_name, std_name], [normed_name],
                         name=f'{prefix}_div'),
        helper.make_node('Mul', [normed_name, gamma_name], [scaled_name],
                         name=f'{prefix}_mul_gamma'),
        helper.make_node('Add', [scaled_name, beta_name], [output_name],
                         name=f'{prefix}_add_beta'),
    ]

    value_infos = [
        helper.make_tensor_value_info(mean_name, TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info(centered_name, TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info(squared_name, TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info(var_name, TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info(var_eps_name, TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info(std_name, TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info(normed_name, TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info(scaled_name, TensorProto.FLOAT, [1, hidden]),
    ]

    return nodes, initializers, value_infos


def create_mlp_shard_onnx(hidden=384, mlp_dim=1536, eps=1e-5):
    """Create ONNX model for SmolVLM MLP shard.

    MLP shard structure:
        LayerNorm → Linear1 (hidden→mlp_dim) → GELU → Linear2 (mlp_dim→hidden)

    At opset 12, LayerNorm decomposes to 9 nodes.
    GELU is approximated as x * sigmoid(1.702 * x) at export time, which
    becomes Mul → Sigmoid → Mul.

    For simplicity we use ReLU instead of GELU (structure is the same).
    """
    np.random.seed(42)

    inp = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, hidden])
    out = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, hidden])

    # LayerNorm weights
    gamma_val = np.ones(hidden, dtype=np.float32)
    gamma = helper.make_tensor('ln_gamma', TensorProto.FLOAT, [hidden], gamma_val)
    beta_val = np.zeros(hidden, dtype=np.float32)
    beta = helper.make_tensor('ln_beta', TensorProto.FLOAT, [hidden], beta_val)

    # MLP weights
    w1_val = np.random.randn(hidden, mlp_dim).astype(np.float32) * 0.02
    w1 = helper.make_tensor('W1', TensorProto.FLOAT, [hidden, mlp_dim], w1_val.flatten())
    w2_val = np.random.randn(mlp_dim, hidden).astype(np.float32) * 0.02
    w2 = helper.make_tensor('W2', TensorProto.FLOAT, [mlp_dim, hidden], w2_val.flatten())

    # Build LayerNorm subgraph (9 nodes)
    ln_nodes, ln_inits, ln_vis = _make_decomposed_layernorm(
        'ln', 'input', 'ln_out', hidden, 'ln_gamma', 'ln_beta', eps)

    # MLP nodes: Linear1 → Relu → Linear2
    mlp_nodes = [
        helper.make_node('MatMul', ['ln_out', 'W1'], ['mlp_hidden'], name='linear1'),
        helper.make_node('Relu', ['mlp_hidden'], ['mlp_act'], name='relu1'),
        helper.make_node('MatMul', ['mlp_act', 'W2'], ['output'], name='linear2'),
    ]

    mlp_vis = [
        helper.make_tensor_value_info('ln_out', TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info('mlp_hidden', TensorProto.FLOAT, [1, mlp_dim]),
        helper.make_tensor_value_info('mlp_act', TensorProto.FLOAT, [1, mlp_dim]),
    ]

    all_nodes = ln_nodes + mlp_nodes
    all_inits = [gamma, beta, w1, w2] + ln_inits

    graph = helper.make_graph(all_nodes, 'mlp_shard', [inp], [out], all_inits)
    graph.value_info.extend(ln_vis + mlp_vis)

    model = helper.make_model(graph)
    model.opset_import[0].version = 12
    return model


def create_attn_shard_onnx(hidden=384, num_heads=6, eps=1e-5):
    """Create ONNX model for SmolVLM attention shard (simplified).

    Attn shard structure (simplified):
        LayerNorm → Linear_QKV → Split(3) → [Q, K, V]
        → MatMul(Q, K^T) → Scale → Softmax → MatMul(attn, V)
        → Linear_out

    At opset 12, LayerNorm decomposes to 9 nodes.
    Split comes from torch.chunk(qkv, 3, dim=-1).
    """
    np.random.seed(42)
    head_dim = hidden // num_heads

    inp = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, hidden])
    out = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, hidden])

    # LayerNorm weights
    gamma_val = np.ones(hidden, dtype=np.float32)
    gamma = helper.make_tensor('ln_gamma', TensorProto.FLOAT, [hidden], gamma_val)
    beta_val = np.zeros(hidden, dtype=np.float32)
    beta = helper.make_tensor('ln_beta', TensorProto.FLOAT, [hidden], beta_val)

    # QKV projection: hidden → 3*hidden
    wqkv_val = np.random.randn(hidden, 3 * hidden).astype(np.float32) * 0.02
    wqkv = helper.make_tensor('W_qkv', TensorProto.FLOAT, [hidden, 3 * hidden], wqkv_val.flatten())

    # Output projection: hidden → hidden
    wout_val = np.random.randn(hidden, hidden).astype(np.float32) * 0.02
    wout = helper.make_tensor('W_out', TensorProto.FLOAT, [hidden, hidden], wout_val.flatten())

    # Scale factor
    scale_val = np.array([1.0 / np.sqrt(head_dim)], dtype=np.float32)
    scale = helper.make_tensor('scale', TensorProto.FLOAT, [1], scale_val)

    # Build LayerNorm subgraph
    ln_nodes, ln_inits, ln_vis = _make_decomposed_layernorm(
        'ln', 'input', 'ln_out', hidden, 'ln_gamma', 'ln_beta', eps)

    # QKV projection
    qkv_nodes = [
        helper.make_node('MatMul', ['ln_out', 'W_qkv'], ['qkv'], name='qkv_proj'),
    ]

    # Split into Q, K, V (opset 12 uses split attribute)
    split_node = helper.make_node(
        'Split', ['qkv'], ['Q', 'K', 'V'],
        name='split_qkv', axis=1, split=[hidden, hidden, hidden],
    )

    # Attention: Q @ K^T, scale, softmax, @ V
    attn_nodes = [
        # Transpose K: [1, hidden] → [hidden, 1]
        helper.make_node('Transpose', ['K'], ['K_T'], name='transpose_k', perm=[1, 0]),
        # Q @ K^T: [1, hidden] @ [hidden, 1] → [1, 1]
        helper.make_node('MatMul', ['Q', 'K_T'], ['attn_scores'], name='qk_matmul'),
        # Scale
        helper.make_node('Mul', ['attn_scores', 'scale'], ['attn_scaled'], name='scale_attn'),
        # Softmax
        helper.make_node('Softmax', ['attn_scaled'], ['attn_probs'], name='softmax', axis=-1),
        # Attn @ V: [1, 1] @ [1, hidden] → [1, hidden]
        helper.make_node('MatMul', ['attn_probs', 'V'], ['attn_out'], name='av_matmul'),
        # Output projection
        helper.make_node('MatMul', ['attn_out', 'W_out'], ['output'], name='out_proj'),
    ]

    all_nodes = ln_nodes + qkv_nodes + [split_node] + attn_nodes
    all_inits = [gamma, beta, wqkv, wout, scale] + ln_inits

    # Value infos for intermediates
    vis = ln_vis + [
        helper.make_tensor_value_info('ln_out', TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info('qkv', TensorProto.FLOAT, [1, 3 * hidden]),
        helper.make_tensor_value_info('Q', TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info('K', TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info('V', TensorProto.FLOAT, [1, hidden]),
        helper.make_tensor_value_info('K_T', TensorProto.FLOAT, [hidden, 1]),
        helper.make_tensor_value_info('attn_scores', TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info('attn_scaled', TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info('attn_probs', TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info('attn_out', TensorProto.FLOAT, [1, hidden]),
    ]

    graph = helper.make_graph(all_nodes, 'attn_shard', [inp], [out], all_inits)
    graph.value_info.extend(vis)

    model = helper.make_model(graph)
    model.opset_import[0].version = 12
    return model


class TestSmolVLMMlpShard:
    """Tests for MLP shard compilation."""

    def test_mlp_shard_layernorm_fused(self):
        """MLP shard: LayerNorm should be fused, no leftover Pow/Sqrt."""
        model = create_mlp_shard_onnx(hidden=384, mlp_dim=1536)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        # Verify LayerNorm fusion
        op_types = [type(op).__name__ for op in graph.ops]
        assert 'LayerNormOp' in op_types, f"Expected LayerNormOp, got {op_types}"
        assert 'PowOp' not in op_types, f"Pow should be fused, got {op_types}"
        assert 'SqrtOp' not in op_types, f"Sqrt should be fused, got {op_types}"
        assert 'ReduceMeanOp' not in op_types, f"ReduceMean should be fused, got {op_types}"

    def test_mlp_shard_ops(self):
        """MLP shard should produce: LayerNorm + MatMul + Relu + MatMul."""
        model = create_mlp_shard_onnx(hidden=384, mlp_dim=1536)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        op_types = [type(op).__name__ for op in graph.ops]
        assert op_types == ['MatmulOp', 'ElementwiseOp', 'MatmulOp', 'LayerNormOp'], \
            f"Unexpected ops: {op_types}"

        # Verify shapes
        ln_ops = [op for op in graph.ops if isinstance(op, LayerNormOp)]
        assert len(ln_ops) == 1
        assert ln_ops[0].normalized_shape == (384,)

        matmul_ops = [op for op in graph.ops if isinstance(op, MatmulOp)]
        assert len(matmul_ops) == 2
        assert matmul_ops[0].N == 1536  # hidden → mlp_dim
        assert matmul_ops[1].N == 384   # mlp_dim → hidden

    def test_mlp_shard_cpu_ops(self):
        """MLP shard LayerNorm decomposes to NPU tasks + CPU tiling helpers."""
        model = create_mlp_shard_onnx(hidden=384, mlp_dim=1536)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        cpu_ops = {t.cpu_op for t in cpu_tasks}
        # LayerNorm with 32-aligned K decomposes to NPU matmul/EW tasks
        # plus a CPU rsqrt that computes 1/sqrt(var+eps) on [M,16]
        assert cpu_ops == {'rsqrt'}, \
            f"MLP shard should have only rsqrt CPU helper, got {cpu_ops}"


class TestSmolVLMAttnShard:
    """Tests for attention shard compilation."""

    def test_attn_shard_layernorm_fused(self):
        """Attn shard: LayerNorm should be fused."""
        model = create_attn_shard_onnx(hidden=384, num_heads=6)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        op_types = [type(op).__name__ for op in graph.ops]
        assert 'LayerNormOp' in op_types, f"Expected LayerNormOp in {op_types}"
        assert 'PowOp' not in op_types, f"Pow should be fused"
        assert 'SqrtOp' not in op_types, f"Sqrt should be fused"

    def test_attn_shard_has_expected_ops(self):
        """Attn shard should produce: LayerNorm + MatMul + Split + Transpose + MatMul + Mul + Softmax + MatMul + MatMul."""
        model = create_attn_shard_onnx(hidden=384, num_heads=6)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        op_types = [type(op).__name__ for op in graph.ops]
        assert 'SplitOp' in op_types, f"Expected SplitOp in {op_types}"
        assert 'SoftmaxOp' in op_types, f"Expected SoftmaxOp in {op_types}"
        assert 'TransposeOp' in op_types, f"Expected TransposeOp in {op_types}"
        assert 'LayerNormOp' in op_types, f"Expected LayerNormOp in {op_types}"

    def test_attn_shard_has_cpu_tasks(self):
        """Attn shard should have CPU tasks (LayerNorm rsqrt, Split, Softmax, Transpose)."""
        model = create_attn_shard_onnx(hidden=384, num_heads=6)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        cpu_ops = {t.cpu_op for t in cpu_tasks}
        # LayerNorm decomposes to NPU tasks + CPU rsqrt helper
        assert 'rsqrt' in cpu_ops, f"Expected rsqrt CPU task, got {cpu_ops}"
        assert 'softmax' in cpu_ops, f"Expected softmax CPU task, got {cpu_ops}"
        assert 'split' in cpu_ops, f"Expected split CPU task, got {cpu_ops}"
        assert 'transpose' in cpu_ops, f"Expected transpose CPU task, got {cpu_ops}"

    def test_attn_shard_segmented_exec_plan(self):
        """Attn shard lowering should produce a mix of HW and CPU tasks.

        LayerNorm now routes to CPU fallback, so all non-matmul/EW tasks
        are CPU tasks. This test verifies the lowering stage produces
        the correct task mix for segmented execution.
        """
        model = create_attn_shard_onnx(hidden=384, num_heads=6)

        matcher = PatternMatcher()
        graph = matcher.match(model)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        # Verify we have a mix of task types
        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        hw_tasks = [t for t in npu_graph.tasks
                    if not isinstance(t, AbstractCpuTask)]

        assert len(cpu_tasks) > 0, "Expected CPU tasks (layer_norm, softmax, split, transpose)"
        assert len(hw_tasks) > 0, "Expected HW tasks (matmul, elementwise)"

        # Verify CPU ops include expected types
        cpu_ops = {t.cpu_op for t in cpu_tasks}
        assert 'softmax' in cpu_ops, f"Expected softmax CPU task, got {cpu_ops}"
        # LayerNorm decomposes to NPU tasks + CPU rsqrt
        assert 'rsqrt' in cpu_ops, f"Expected rsqrt CPU task, got {cpu_ops}"

        # The task ordering should interleave HW and CPU (needed for segmented execution)
        task_types = []
        for t in npu_graph.tasks:
            if isinstance(t, AbstractCpuTask):
                task_types.append('cpu')
            else:
                task_types.append('hw')
        # Should not be all-hw-then-all-cpu — should be interleaved
        has_hw_after_cpu = False
        seen_cpu = False
        for tt in task_types:
            if tt == 'cpu':
                seen_cpu = True
            elif seen_cpu:
                has_hw_after_cpu = True
                break
        assert has_hw_after_cpu, (
            f"Expected interleaved HW/CPU tasks for segmented execution, "
            f"got: {task_types}"
        )


# =============================================================================
# LLM Decoder Component Tests (RMSNorm, SkipRMSNorm, SiLU 2D)
# =============================================================================

from npu.ir import RMSNormOp, SkipRMSNormOp, SiLUOp
from npu.ir.tensors import Tensor
from npu.ir.graph import OpGraph


class TestDecoderRMSNorm:
    """Tests for RMSNormOp NPU decomposition."""

    def _make_rmsnorm_graph(self, M, K, eps=1e-5):
        """Build an OpGraph with a single RMSNormOp."""
        inp = Tensor("input", (M, K), "float16")
        weight = Tensor("rms_weight", (K,), "float16")
        out = Tensor("output", (M, K), "float16")

        graph = OpGraph()
        graph.add_tensor(inp)
        graph.add_tensor(weight)
        graph.add_op(RMSNormOp(
            name="rms", input=inp, weight=weight,
            output=out, eps=eps,
        ))
        graph.set_inputs(["input", "rms_weight"])
        graph.set_outputs(["output"])
        return graph

    def test_rmsnorm_decomposes_to_npu(self):
        """RMSNorm with 32-aligned K should decompose fully to NPU tasks (rsqrt via LUT)."""
        graph = self._make_rmsnorm_graph(1, 576)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        hw_tasks = [t for t in npu_graph.tasks if not isinstance(t, AbstractCpuTask)]

        # rsqrt is now done via NPU LUT — no CPU tasks
        assert len(cpu_tasks) == 0, \
            f"Expected 0 CPU tasks (rsqrt via LUT), got {[t.cpu_op for t in cpu_tasks]}"

        # Should have NPU tasks: sq(EW), var(matmul), lut_upload, rsqrt_lut(exec), tile(matmul), norm_mul(EW), scale_mul(EW)
        assert len(hw_tasks) >= 7

    def test_rmsnorm_cpu_fallback_unaligned_k(self):
        """RMSNorm with non-32-aligned K should fall back to CPU."""
        graph = self._make_rmsnorm_graph(1, 100)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        assert len(cpu_tasks) == 1
        assert cpu_tasks[0].cpu_op == 'rmsnorm'

    def test_rmsnorm_task_count(self):
        """RMSNorm should produce 7 tasks (3 EW + 2 matmul + 1 LUT upload + 1 LUT exec) for small M."""
        graph = self._make_rmsnorm_graph(1, 128)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)
        total = len(npu_graph.tasks)
        cpu_count = sum(1 for t in npu_graph.tasks if isinstance(t, AbstractCpuTask))

        # 3 EW + 2 matmul + 1 LUT upload + 1 LUT exec = 7 tasks minimum (all HW)
        assert total >= 7, f"Expected >= 7 tasks, got {total}"
        assert cpu_count == 0, f"Expected 0 CPU tasks (rsqrt via LUT), got {cpu_count}"

    def test_rmsnorm_derived_weights(self):
        """RMSNorm should create derived weights (w_pos_mean, w_tile, weight_tiled)."""
        graph = self._make_rmsnorm_graph(1, 128)

        from npu.lowering import LoweringPass
        npu_graph = LoweringPass().run(graph)

        dw = npu_graph.derived_weights
        assert any('w_pos_mean' in k for k in dw), f"Missing w_pos_mean in {list(dw.keys())}"
        assert any('w_tile' in k for k in dw), f"Missing w_tile in {list(dw.keys())}"
        assert any('weight_tiled' in k for k in dw), f"Missing weight_tiled in {list(dw.keys())}"


class TestDecoderSkipRMSNorm:
    """Tests for SkipRMSNormOp NPU decomposition."""

    def _make_skip_rmsnorm_graph(self, M, K, eps=1e-5, with_residual_out=True):
        """Build an OpGraph with a single SkipRMSNormOp."""
        inp = Tensor("input", (M, K), "float16")
        residual = Tensor("residual", (M, K), "float16")
        weight = Tensor("rms_weight", (K,), "float16")
        out = Tensor("output", (M, K), "float16")
        res_out = Tensor("residual_out", (M, K), "float16") if with_residual_out else None

        graph = OpGraph()
        graph.add_tensor(inp)
        graph.add_tensor(residual)
        graph.add_tensor(weight)
        graph.add_op(SkipRMSNormOp(
            name="skip_rms", input=inp, residual=residual, weight=weight,
            output=out, residual_out=res_out, eps=eps,
        ))
        inputs = ["input", "residual", "rms_weight"]
        outputs = ["output"]
        if with_residual_out:
            outputs.append("residual_out")
        graph.set_inputs(inputs)
        graph.set_outputs(outputs)
        return graph

    def test_skip_rmsnorm_decomposes_to_npu(self):
        """SkipRMSNorm with 32-aligned K should decompose fully to NPU tasks (rsqrt via LUT)."""
        graph = self._make_skip_rmsnorm_graph(1, 576)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        hw_tasks = [t for t in npu_graph.tasks if not isinstance(t, AbstractCpuTask)]

        # rsqrt is now done via NPU LUT — no CPU tasks
        assert len(cpu_tasks) == 0, \
            f"Expected 0 CPU tasks (rsqrt via LUT), got {[t.cpu_op for t in cpu_tasks]}"

        # Should have: add_residual(EW) + sq(EW) + var(matmul) + lut_upload + rsqrt_lut(exec) + tile(matmul) + norm_mul(EW) + scale_mul(EW) = 8 HW
        assert len(hw_tasks) >= 8

    def test_skip_rmsnorm_has_add_task(self):
        """SkipRMSNorm should start with an EW Add for the residual connection."""
        graph = self._make_skip_rmsnorm_graph(1, 128)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractElementwiseTask

        npu_graph = LoweringPass().run(graph)

        # First task should be the add
        first_task = npu_graph.tasks[0]
        assert isinstance(first_task, AbstractElementwiseTask)
        assert first_task.op_type == 'Add'

    def test_skip_rmsnorm_cpu_fallback_unaligned(self):
        """SkipRMSNorm with non-32-aligned K should fall back to CPU."""
        graph = self._make_skip_rmsnorm_graph(1, 100)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)
        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        assert len(cpu_tasks) == 1
        assert cpu_tasks[0].cpu_op == 'skip_rmsnorm'

    def test_skip_rmsnorm_task_count(self):
        """SkipRMSNorm should produce 8 tasks (4 EW + 2 matmul + 1 LUT upload + 1 LUT exec) for small M."""
        graph = self._make_skip_rmsnorm_graph(1, 128)

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)
        total = len(npu_graph.tasks)
        cpu_count = sum(1 for t in npu_graph.tasks if isinstance(t, AbstractCpuTask))

        # 4 EW + 2 matmul + 1 LUT upload + 1 LUT exec = 8 tasks minimum (all HW)
        assert total >= 8, f"Expected >= 8 tasks, got {total}"
        assert cpu_count == 0, f"Expected 0 CPU tasks (rsqrt via LUT), got {cpu_count}"


class TestDecoderSiLU2D:
    """Tests for SiLUOp 2D input support."""

    def _make_silu_graph(self, shape):
        """Build an OpGraph with a single SiLUOp."""
        inp = Tensor("input", shape, "float16")
        out = Tensor("output", shape, "float16")

        graph = OpGraph()
        graph.add_tensor(inp)
        graph.add_op(SiLUOp(name="silu", input=inp, output=out))
        graph.set_inputs(["input"])
        graph.set_outputs(["output"])
        return graph

    def test_silu_2d_routes_to_npu(self):
        """SiLU with 2D [M, N] input should produce NPU tasks (not CPU fallback)."""
        graph = self._make_silu_graph((1, 1536))

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        assert len(cpu_tasks) == 0, f"Expected no CPU tasks for 2D SiLU, got {[t.cpu_op for t in cpu_tasks]}"

    def test_silu_2d_task_structure(self):
        """SiLU 2D should produce 3 tasks: LUT upload, sigmoid exec, EW mul."""
        graph = self._make_silu_graph((1, 1536))

        from npu.lowering import LoweringPass
        from npu.backend.abstract import (AbstractLutUploadTask, AbstractSigmoidTask,
                                       AbstractElementwiseTask)

        npu_graph = LoweringPass().run(graph)

        assert len(npu_graph.tasks) == 3
        assert isinstance(npu_graph.tasks[0], AbstractLutUploadTask)
        assert isinstance(npu_graph.tasks[1], AbstractSigmoidTask)
        assert isinstance(npu_graph.tasks[2], AbstractElementwiseTask)

    def test_silu_3d_still_works(self):
        """SiLU with 3D [H, W, C] should still produce NPU tasks."""
        graph = self._make_silu_graph((64, 64, 384))

        from npu.lowering import LoweringPass
        from npu.backend.abstract import AbstractCpuTask

        npu_graph = LoweringPass().run(graph)

        cpu_tasks = [t for t in npu_graph.tasks if isinstance(t, AbstractCpuTask)]
        assert len(cpu_tasks) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
