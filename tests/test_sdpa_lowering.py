#!/usr/bin/env python3
"""Unit tests for SDPA NPU acceleration lowering."""

import pytest
import numpy as np

from npu.runtime.cpu_ops import CPU_OPS
from npu.backend.abstract import (AbstractCpuTask, AbstractMatmulTask,
                                  AbstractLutUploadTask, AbstractLutExecuteTask,
                                  AbstractElementwiseTask)
from npu.ir import Tensor, OpGraph, GroupQueryAttentionOp
from npu.lowering import LoweringPass


# =============================================================================
# Lowering tests
# =============================================================================

class TestSdpaLowering:
    """Tests for SDPA lowering dispatch and task generation."""

    def _make_gqa_graph(self, S=2, H=4, kv_H=2, D=8, S_k=None):
        """Helper: build OpGraph with a single GQA op."""
        if S_k is None:
            S_k = S
        graph = OpGraph()
        q = Tensor(name="q", shape=(1, S, H * D), dtype="float16")
        k = Tensor(name="k", shape=(1, S_k, kv_H * D), dtype="float16")
        v = Tensor(name="v", shape=(1, S_k, kv_H * D), dtype="float16")
        out = Tensor(name="out", shape=(1, S, H * D), dtype="float16")
        for t in (q, k, v, out):
            graph.add_tensor(t)
        graph.add_op(GroupQueryAttentionOp(
            name="gqa",
            query=q, key=k, value=v, output=out,
            num_heads=H, kv_num_heads=kv_H,
            scale=1.0 / np.sqrt(D),
        ))
        graph.set_inputs(["q", "k", "v"])
        graph.set_outputs(["out"])
        return graph

    def test_gqa_default_cpu_fallback(self):
        """Without enable_sdpa_npu flag, GQA lowers to a single CPU task."""
        graph = self._make_gqa_graph()
        npu_graph = LoweringPass().run(graph)
        assert len(npu_graph.tasks) == 1
        task = npu_graph.tasks[0]
        assert isinstance(task, AbstractCpuTask)
        assert task.cpu_op == 'group_query_attention'

    def test_gqa_sdpa_npu_produces_matmul_tasks(self):
        """With enable_sdpa_npu, GQA produces AbstractMatmulTask instances."""
        graph = self._make_gqa_graph()
        npu_graph = LoweringPass().run(graph, config={'enable_sdpa_npu': True})
        matmul_tasks = [t for t in npu_graph.tasks
                        if isinstance(t, AbstractMatmulTask)]
        assert len(matmul_tasks) > 0, "Expected NPU matmul tasks in SDPA decomposition"
        # Should have at least 2 matmuls per head group (Q@K^T and attn@V)
        # With kv_H=2, at least 4 matmul tasks (possibly more if M-tiled)
        assert len(matmul_tasks) >= 4

    def test_gqa_sdpa_npu_produces_lut_tasks(self):
        """With enable_sdpa_npu, GQA produces LUT upload + execute tasks for exp() and reciprocal."""
        graph = self._make_gqa_graph()
        npu_graph = LoweringPass().run(graph, config={'enable_sdpa_npu': True})
        upload_tasks = [t for t in npu_graph.tasks
                        if isinstance(t, AbstractLutUploadTask)]
        execute_tasks = [t for t in npu_graph.tasks
                         if isinstance(t, AbstractLutExecuteTask)]
        # Two LUT uploads: 1 exp + 1 reciprocal
        assert len(upload_tasks) == 2, (
            f"Expected 2 LUT upload tasks, got {len(upload_tasks)}")
        assert upload_tasks[0].activation == 'exp_neg'
        assert upload_tasks[1].activation == 'reciprocal'
        # LUT executes: kv_H exp + kv_H reciprocal = 4 for kv_H=2
        assert len(execute_tasks) == 4, (
            f"Expected 4 LUT execute tasks (kv_H=2), got {len(execute_tasks)}")
        exp_execs = [t for t in execute_tasks if t.activation == 'exp_neg']
        recip_execs = [t for t in execute_tasks if t.activation == 'reciprocal']
        assert len(exp_execs) == 2
        assert len(recip_execs) == 2

    def test_gqa_sdpa_npu_fallback_with_kv_cache(self):
        """With past_key present, SDPA falls back to CPU even if flag is set."""
        graph = OpGraph()
        q = Tensor(name="q", shape=(1, 1, 32), dtype="float16")
        k = Tensor(name="k", shape=(1, 1, 16), dtype="float16")
        v = Tensor(name="v", shape=(1, 1, 16), dtype="float16")
        past_k = Tensor(name="past_k", shape=(1, 2, 4, 8), dtype="float16")
        past_v = Tensor(name="past_v", shape=(1, 2, 4, 8), dtype="float16")
        out = Tensor(name="out", shape=(1, 1, 32), dtype="float16")
        for t in (q, k, v, past_k, past_v, out):
            graph.add_tensor(t)
        graph.add_op(GroupQueryAttentionOp(
            name="gqa",
            query=q, key=k, value=v, output=out,
            past_key=past_k, past_value=past_v,
            num_heads=4, kv_num_heads=2, scale=0.5,
        ))
        graph.set_inputs(["q", "k", "v", "past_k", "past_v"])
        graph.set_outputs(["out"])

        npu_graph = LoweringPass().run(graph, config={'enable_sdpa_npu': True})
        assert len(npu_graph.tasks) == 1
        assert isinstance(npu_graph.tasks[0], AbstractCpuTask)
        assert npu_graph.tasks[0].cpu_op == 'group_query_attention'

    def test_sdpa_task_count(self):
        """kv_H=8 produces 107 tasks (6-phase with NPU normalize).

        Phase 1 (CPU): 8 * (slice_q + pack_k + pack_v) = 24
        Phase 2a (NPU): 1 exp LUT upload + 8 QK matmuls = 9
        Phase 2b (CPU): 8 max_subtract = 8
        Phase 2c (NPU): 8 * (exp_exec + av_matmul + rowsum_matmul) = 24
        Phase 2d (NPU): 1 recip LUT upload + 8 recip_exec
                        + 8 * 3 Newton-step EW (mul, sub, mul) + 8 EW MUL = 41
        Phase 3 (CPU): 1 gather = 1
        Total = 24 + 9 + 8 + 24 + 41 + 1 = 107
        """
        graph = self._make_gqa_graph(S=2, H=32, kv_H=8, D=64)
        npu_graph = LoweringPass().run(graph, config={'enable_sdpa_npu': True})
        assert len(npu_graph.tasks) == 107

    def test_sdpa_phase_ordering(self):
        """Tasks are emitted in 6 phases: 2 NPU blocks split by CPU max-subtract.

        Phase 2c and 2d are consecutive NPU tasks forming one block.
        """
        graph = self._make_gqa_graph(S=2, H=4, kv_H=2, D=8)
        npu_graph = LoweringPass().run(graph, config={'enable_sdpa_npu': True})

        # Collect task types in order
        types = []
        for t in npu_graph.tasks:
            if isinstance(t, (AbstractMatmulTask, AbstractLutUploadTask,
                              AbstractLutExecuteTask, AbstractElementwiseTask)):
                types.append('npu')
            elif isinstance(t, AbstractCpuTask):
                types.append('cpu')

        npu_indices = [i for i, tt in enumerate(types) if tt == 'npu']
        # Phase 2a: 1 exp upload + 2 QK matmuls = 3
        # Phase 2c: 2 exp exec + 2 AV + 2 rowsum = 6
        # Phase 2d: 1 recip upload + 2 recip exec + 2 EW MUL = 5
        # Total: 14 NPU tasks
        assert len(npu_indices) >= 14, (
            f"Expected at least 14 NPU tasks, got {len(npu_indices)}")

        # NPU tasks should form exactly 2 contiguous blocks
        # Block 1: Phase 2a (exp upload + QK matmuls)
        # Block 2: Phase 2c + 2d (exp exec + AV + rowsum + recip upload + recip exec + EW MUL)
        npu_blocks = 1
        for i in range(1, len(npu_indices)):
            if npu_indices[i] != npu_indices[i - 1] + 1:
                npu_blocks += 1
        assert npu_blocks == 2, (
            f"Expected 2 contiguous NPU blocks (split by CPU max-subtract), "
            f"got {npu_blocks}. NPU indices: {npu_indices}"
        )


# =============================================================================
# CPU op numerical correctness tests
# =============================================================================

class TestSdpaCpuOps:
    """Test SDPA CPU ops match the reference _cpu_group_query_attention."""

    def test_sdpa_slice_q(self):
        """sdpa_slice_q extracts correct Q channels and reshapes."""
        S, H, kv_H, D = 3, 4, 2, 8
        rep = H // kv_H
        q = np.random.randn(S, H * D).astype(np.float32)

        for g in range(kv_H):
            [result] = CPU_OPS['sdpa_slice_q'](
                [q], {'group': g, 'rep': rep, 'D': D, 'S': S, 'num_heads': H})
            expected = q[:, g * rep * D:(g + 1) * rep * D].reshape(S * rep, D)
            np.testing.assert_allclose(
                result.astype(np.float32), expected, rtol=1e-3, atol=1e-3)

    def test_sdpa_pack_kv_no_transpose(self):
        """sdpa_pack_kv without transpose extracts K channels."""
        S_k, kv_H, D = 4, 2, 8
        k = np.random.randn(S_k, kv_H * D).astype(np.float32)
        g = 1
        [result] = CPU_OPS['sdpa_pack_kv'](
            [k], {'group': g, 'D': D, 'kv_num_heads': kv_H, 'is_transpose': False})
        expected = k[:, g * D:(g + 1) * D]
        np.testing.assert_allclose(
            result.astype(np.float32), expected, rtol=1e-3, atol=1e-3)
        assert result.shape == (S_k, D)

    def test_sdpa_pack_kv_transpose(self):
        """sdpa_pack_kv with transpose extracts V and transposes."""
        S_k, kv_H, D = 4, 2, 8
        v = np.random.randn(S_k, kv_H * D).astype(np.float32)
        g = 0
        [result] = CPU_OPS['sdpa_pack_kv'](
            [v], {'group': g, 'D': D, 'kv_num_heads': kv_H, 'is_transpose': True})
        expected = v[:, g * D:(g + 1) * D].T
        np.testing.assert_allclose(
            result.astype(np.float32), expected, rtol=1e-3, atol=1e-3)
        assert result.shape == (D, S_k)

    def test_sdpa_scale_softmax(self):
        """sdpa_scale_softmax applies scale and numerically-stable softmax."""
        M, N = 4, 8
        scores = np.random.randn(M, N).astype(np.float32)
        scale = 0.125
        [result] = CPU_OPS['sdpa_scale_softmax']([scores], {'scale': scale})

        # Reference
        s = scores * scale
        s -= np.max(s, axis=-1, keepdims=True)
        e = np.exp(s)
        expected = e / np.sum(e, axis=-1, keepdims=True)
        np.testing.assert_allclose(
            result.astype(np.float32), expected, rtol=1e-3, atol=1e-3)
        # Rows sum to 1
        np.testing.assert_allclose(
            result.astype(np.float32).sum(axis=-1),
            np.ones(M), rtol=1e-3, atol=1e-3)

    def test_sdpa_normalize(self):
        """sdpa_normalize divides unnorm_out by pre-computed row_sums."""
        M, D = 4, 16
        rng = np.random.default_rng(42)
        row_sums = np.abs(rng.standard_normal((M, 1))).astype(np.float32) + 0.1
        unnorm_out = rng.standard_normal((M, D)).astype(np.float32)

        [result] = CPU_OPS['sdpa_normalize']([row_sums, unnorm_out], {})

        expected = unnorm_out / row_sums
        np.testing.assert_allclose(
            result.astype(np.float32), expected, rtol=1e-3, atol=1e-3)

    def test_sdpa_gather_output(self):
        """sdpa_gather_output concats per-group results correctly."""
        S, rep, D, kv_H = 3, 2, 8, 4
        chunks = [np.random.randn(S * rep, D).astype(np.float32)
                  for _ in range(kv_H)]
        [result] = CPU_OPS['sdpa_gather_output'](
            chunks, {'rep': rep, 'D': D, 'S': S, 'kv_num_heads': kv_H})
        assert result.shape == (S, kv_H * rep * D)
        # Verify each group's slice
        for g in range(kv_H):
            expected_chunk = chunks[g].reshape(S, rep * D)
            actual_chunk = result[:, g * rep * D:(g + 1) * rep * D]
            np.testing.assert_allclose(
                actual_chunk.astype(np.float32), expected_chunk,
                rtol=1e-3, atol=1e-3)

    def test_sdpa_cpu_ops_numerical(self):
        """Full SDPA decomposition on CPU matches reference GQA implementation."""
        rng = np.random.default_rng(42)
        B, S, S_k = 1, 2, 3
        H, kv_H, D = 4, 2, 8
        rep = H // kv_H
        scale = 1.0 / np.sqrt(D)

        q = rng.standard_normal((B, S, H * D)).astype(np.float32)
        k = rng.standard_normal((B, S_k, kv_H * D)).astype(np.float32)
        v = rng.standard_normal((B, S_k, kv_H * D)).astype(np.float32)

        # Reference
        [ref_out] = CPU_OPS['group_query_attention'](
            [q, k, v],
            {'num_heads': H, 'kv_num_heads': kv_H, 'scale': scale,
             'output_count': 1})

        # Manual SDPA decomposition using CPU ops (OLD 2-submit path)
        q_2d = q.reshape(S, H * D)
        k_2d = k.reshape(S_k, kv_H * D)
        v_2d = v.reshape(S_k, kv_H * D)

        out_groups = []
        for g in range(kv_H):
            [q_g] = CPU_OPS['sdpa_slice_q'](
                [q_2d], {'group': g, 'rep': rep, 'D': D, 'S': S, 'num_heads': H})
            [k_g] = CPU_OPS['sdpa_pack_kv'](
                [k_2d], {'group': g, 'D': D, 'kv_num_heads': kv_H,
                         'is_transpose': False})
            # Q_g @ K_g^T
            scores = q_g.astype(np.float32) @ k_g.astype(np.float32).T
            [attn] = CPU_OPS['sdpa_scale_softmax'](
                [scores.astype(np.float16)], {'scale': scale})
            [v_g] = CPU_OPS['sdpa_pack_kv'](
                [v_2d], {'group': g, 'D': D, 'kv_num_heads': kv_H,
                         'is_transpose': True})
            # attn @ V_g (V_g is [D, S_k], but matmul does A @ W^T, so attn @ V_g^T = attn @ [S_k, D])
            out_g = attn.astype(np.float32) @ v_g.astype(np.float32).T
            out_groups.append(out_g.astype(np.float32))

        [decomposed_out] = CPU_OPS['sdpa_gather_output'](
            out_groups,
            {'rep': rep, 'D': D, 'S': S, 'kv_num_heads': kv_H})

        ref_2d = ref_out.reshape(S, H * D)
        np.testing.assert_allclose(
            decomposed_out.astype(np.float32), ref_2d,
            rtol=0.05, atol=0.05,
            err_msg="SDPA decomposition should match CPU GQA reference")

    def test_sdpa_post_normalize_numerical(self):
        """1-submit path (exp + normalize) matches reference GQA implementation."""
        rng = np.random.default_rng(42)
        B, S, S_k = 1, 2, 3
        H, kv_H, D = 4, 2, 8
        rep = H // kv_H
        scale = 1.0 / np.sqrt(D)

        q = rng.standard_normal((B, S, H * D)).astype(np.float32)
        k = rng.standard_normal((B, S_k, kv_H * D)).astype(np.float32)
        v = rng.standard_normal((B, S_k, kv_H * D)).astype(np.float32)

        # Reference
        [ref_out] = CPU_OPS['group_query_attention'](
            [q, k, v],
            {'num_heads': H, 'kv_num_heads': kv_H, 'scale': scale,
             'output_count': 1})

        # Post-normalization path: exp(scores*scale) → unnorm_out → normalize
        q_2d = q.reshape(S, H * D)
        k_2d = k.reshape(S_k, kv_H * D)
        v_2d = v.reshape(S_k, kv_H * D)

        out_groups = []
        for g in range(kv_H):
            [q_g] = CPU_OPS['sdpa_slice_q'](
                [q_2d], {'group': g, 'rep': rep, 'D': D, 'S': S, 'num_heads': H})
            [k_g] = CPU_OPS['sdpa_pack_kv'](
                [k_2d], {'group': g, 'D': D, 'kv_num_heads': kv_H,
                         'is_transpose': False})
            [v_g] = CPU_OPS['sdpa_pack_kv'](
                [v_2d], {'group': g, 'D': D, 'kv_num_heads': kv_H,
                         'is_transpose': False})

            # Q_g @ K_g^T → scores
            scores = q_g.astype(np.float32) @ k_g.astype(np.float32).T

            # exp(scores * scale) — simulates NPU exp() LUT
            exp_scores = np.exp(scores * scale).astype(np.float16)

            # exp_scores @ V_g → unnorm_out (V_g NOT transposed for matmul)
            unnorm_out = exp_scores.astype(np.float32) @ v_g.astype(np.float32)

            # row_sums = exp_scores @ ones — simulates NPU row_sum matmul
            row_sums = np.sum(exp_scores.astype(np.float32), axis=-1, keepdims=True).astype(np.float16)

            # Post-normalize using pre-computed row_sums
            [out_g] = CPU_OPS['sdpa_normalize'](
                [row_sums, unnorm_out.astype(np.float16)], {})
            out_groups.append(out_g.astype(np.float32))

        [decomposed_out] = CPU_OPS['sdpa_gather_output'](
            out_groups,
            {'rep': rep, 'D': D, 'S': S, 'kv_num_heads': kv_H})

        ref_2d = ref_out.reshape(S, H * D)
        np.testing.assert_allclose(
            decomposed_out.astype(np.float32), ref_2d,
            rtol=0.05, atol=0.05,
            err_msg="Post-normalize SDPA path should match CPU GQA reference")
