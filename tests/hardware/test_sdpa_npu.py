#!/usr/bin/env python3
"""Test SDPA NPU acceleration on hardware.

Validates that the decomposed SDPA (Q@K^T on NPU + CPU softmax + attn@V on NPU)
produces results matching the CPU GQA reference within FP16 tolerance.

Tests:
  1. Single KV head group — verify Q@K^T + softmax + attn@V for one group
  2. Full multi-group attention — full decomposed SDPA vs CPU reference
  3. SmolVLM dimensions — H=32, kv_H=8, D=64

Usage:
    python3 tests/hardware/test_sdpa_npu.py
"""
import sys
import numpy as np
import pytest

from npu.ir.tensors import Tensor
from npu.ir.ops import GroupQueryAttentionOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel
from npu.runtime.cpu_ops import CPU_OPS


def _cpu_gqa_reference(q, k, v, num_heads, kv_num_heads, scale):
    """Run CPU GQA reference and return [B, S, H*D] output."""
    [out] = CPU_OPS['group_query_attention'](
        [q, k, v],
        {'num_heads': num_heads, 'kv_num_heads': kv_num_heads,
         'scale': scale, 'output_count': 1})
    return out


MAX_ERR_TOL = 0.1
MEAN_ERR_TOL = 0.02

# (S, S_k, num_heads, kv_num_heads, D, label)
SDPA_CASES = [
    (2, 3, 2, 1, 32, "Single head group (H=2, kv_H=1)"),
    (2, 4, 4, 2, 32, "Multi-group (H=4, kv_H=2)"),
    (1, 2, 32, 8, 64, "SmolVLM dims (H=32, kv_H=8, D=64)"),
]


def _run_sdpa_test(S, S_k, num_heads, kv_num_heads, D, label=""):
    """Run SDPA NPU test and compare against CPU reference."""
    print(f"\n=== SDPA NPU Test: {label} ===")
    print(f"    S={S}, S_k={S_k}, H={num_heads}, kv_H={kv_num_heads}, D={D}")

    B = 1
    scale = 1.0 / np.sqrt(D)

    # Build graph
    q_t = Tensor(name="q", shape=(B, S, num_heads * D), dtype="float16")
    k_t = Tensor(name="k", shape=(B, S_k, kv_num_heads * D), dtype="float16")
    v_t = Tensor(name="v", shape=(B, S_k, kv_num_heads * D), dtype="float16")
    out_t = Tensor(name="out", shape=(B, S, num_heads * D), dtype="float16")

    graph = OpGraph()
    for t in (q_t, k_t, v_t, out_t):
        graph.add_tensor(t)
    graph.add_op(GroupQueryAttentionOp(
        name="gqa",
        query=q_t, key=k_t, value=v_t, output=out_t,
        num_heads=num_heads, kv_num_heads=kv_num_heads, scale=scale,
    ))
    graph.set_inputs(["q", "k", "v"])
    graph.set_outputs(["out"])

    # Test data (moderate values to avoid FP16 overflow)
    np.random.seed(42)
    q_data = (np.random.randn(B, S, num_heads * D) * 0.5).astype(np.float16)
    k_data = (np.random.randn(B, S_k, kv_num_heads * D) * 0.5).astype(np.float16)
    v_data = (np.random.randn(B, S_k, kv_num_heads * D) * 0.5).astype(np.float16)

    # CPU reference
    expected = _cpu_gqa_reference(
        q_data.astype(np.float32), k_data.astype(np.float32),
        v_data.astype(np.float32), num_heads, kv_num_heads, scale)

    # Compile with SDPA NPU enabled
    print("  Compiling...")
    model = CompiledModel(
        graph,
        weights={},
        config={'enable_sdpa_npu': True},
        trace=True,
    )

    n_tasks = model._num_tasks
    has_cpu = model._has_cpu_tasks
    n_segments = len(model._exec_segments) if has_cpu else 0
    print(f"  {n_tasks} HW tasks, {'segmented' if has_cpu else 'fast'} path"
          f" ({n_segments} segments)")

    # 5-phase SDPA: 2 NPU segments (Phase 2a: QK matmuls, Phase 2c: exp+AV+rowsum)
    # separated by CPU Phase 2b (max_subtract for numerical stability)
    if has_cpu:
        n_npu_segments = sum(1 for seg in model._exec_segments if seg[0] == 'npu')
        print(f"  NPU segments: {n_npu_segments}")
        assert n_npu_segments <= 2, (
            f"Expected at most 2 NPU segments, got {n_npu_segments}")

    # Run inference
    print("  Running inference...")
    result = model(q=q_data, k=k_data, v=v_data)
    output = result["out"]

    model.close()

    # Compare
    out_f32 = output.astype(np.float32)
    exp_f32 = expected.astype(np.float32).reshape(out_f32.shape)
    abs_err = np.abs(out_f32 - exp_f32)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    ref_abs = np.abs(exp_f32) + 1e-6
    rel_err = abs_err / ref_abs
    max_rel = rel_err.max()
    mean_rel = rel_err.mean()

    print(f"  Max absolute error:  {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")
    print(f"  Max relative error:  {max_rel:.4%}")
    print(f"  Mean relative error: {mean_rel:.4%}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  Expected range: [{expected.min():.4f}, {expected.max():.4f}]")

    # FP16 matmul tolerance: more relaxed than norm tests
    ok = max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL
    print(f"  Result: {'PASS' if ok else 'FAIL'}")

    return max_err, mean_err, n_tasks


@pytest.mark.hw
@pytest.mark.parametrize("S,S_k,num_heads,kv_num_heads,D,label", SDPA_CASES)
def test_sdpa_npu(S, S_k, num_heads, kv_num_heads, D, label):
    """NPU SDPA must match the CPU GQA reference within FP16 tolerance."""
    max_err, mean_err, _ = _run_sdpa_test(
        S=S, S_k=S_k, num_heads=num_heads, kv_num_heads=kv_num_heads, D=D,
        label=label)
    assert max_err < MAX_ERR_TOL, (
        f"SDPA ({label}): max abs error {max_err:.6f} exceeds {MAX_ERR_TOL}")
    assert mean_err < MEAN_ERR_TOL, (
        f"SDPA ({label}): mean abs error {mean_err:.6f} exceeds "
        f"{MEAN_ERR_TOL}")


if __name__ == "__main__":
    results = []

    for S, S_k, H, kv_H, D, label in SDPA_CASES:
        max_err, mean_err, nt = _run_sdpa_test(
            S=S, S_k=S_k, num_heads=H, kv_num_heads=kv_H, D=D, label=label)
        results.append((label,
                        max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL, nt))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_ok = True
    for label, ok, nt in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status}: {label} — {nt} HW tasks")
        if not ok:
            all_ok = False

    if all_ok:
        print("\nALL TESTS PASSED: SDPA NPU acceleration works")
    else:
        print("\nSOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)
