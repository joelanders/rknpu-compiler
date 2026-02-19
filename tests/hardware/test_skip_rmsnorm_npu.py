#!/usr/bin/env python3
"""Test NPU SkipRMSNorm decomposition.

Validates that the 7-task NPU SkipRMSNorm (residual add + RMSNorm)
decomposition produces results matching the CPU reference within FP16
tolerance. Tests both the normalized output and the residual output.

Tests:
  1. Small: [1, 576]  — SmolVLM decoder hidden dim, decode mode (S=1)
  2. Medium: [64, 576] — batch/prefill scenario
  3. Tiny: [1, 128]   — minimal 32-aligned K

Usage:
    python3 tests/hardware/test_skip_rmsnorm_npu.py
"""
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from npu.ir.tensors import Tensor
from npu.ir.ops import SkipRMSNormOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


def cpu_skip_rmsnorm(x, residual, weight, eps=1e-5):
    """Reference SkipRMSNorm in float32. Returns (normed, summed)."""
    x32 = x.astype(np.float32)
    r32 = residual.astype(np.float32)
    w32 = weight.astype(np.float32)
    summed = x32 + r32
    rms = np.sqrt((summed ** 2).mean(axis=-1, keepdims=True) + eps)
    normed = summed / rms * w32
    return normed.astype(np.float32), summed.astype(np.float32)


def test_skip_rmsnorm(M, K, eps=1e-5, label=""):
    """Test NPU SkipRMSNorm decomposition against CPU reference."""
    print(f"\n=== SkipRMSNorm NPU Test: {label} (M={M}, K={K}) ===")

    # Build graph
    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    residual_t = Tensor(name="residual", shape=(M, K), dtype="float16")
    weight_t = Tensor(name="rms_weight", shape=(K,), dtype="float16")
    out = Tensor(name="output", shape=(M, K), dtype="float16")
    res_out = Tensor(name="residual_out", shape=(M, K), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(residual_t)
    graph.add_tensor(weight_t)
    graph.add_op(SkipRMSNormOp(
        name="skip_rms",
        input=inp,
        residual=residual_t,
        weight=weight_t,
        output=out,
        residual_out=res_out,
        eps=eps,
    ))
    graph.set_inputs(["input", "residual", "rms_weight"])
    graph.set_outputs(["output", "residual_out"])

    # Test data
    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)
    test_residual = np.random.randn(M, K).astype(np.float16)
    test_weight = np.random.randn(K).astype(np.float16) * 0.1 + 1.0

    # CPU reference
    expected_normed, expected_summed = cpu_skip_rmsnorm(
        test_input, test_residual, test_weight, eps)

    # Compile and run
    print("  Compiling...")
    model = CompiledModel(
        graph,
        weights={"rms_weight": test_weight},
        trace=True,
    )

    n_tasks = model._num_tasks
    n_groups = len(model._submit_groups)
    has_cpu = model._has_cpu_tasks
    n_segments = len(model._exec_segments) if has_cpu else 0

    print(f"  {n_tasks} HW tasks, {n_groups} submit groups, "
          f"{'segmented' if has_cpu else 'fast'} path "
          f"({n_segments} segments)")

    for i, (gs, gc) in enumerate(model._submit_groups):
        meta = model._plan.metadata.get(f'task_{gs}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        print(f"    Group {i}: start={gs}, count={gc} [{name}]")

    print("  Running inference...")
    result = model(input=test_input, residual=test_residual)
    output = result["output"]
    residual_output = result["residual_out"]

    model.close()

    # Compare normed output
    abs_err = np.abs(output.astype(np.float32) - expected_normed)
    max_err = abs_err.max()
    mean_err = abs_err.mean()
    print(f"  Normed output:")
    print(f"    Max absolute error:  {max_err:.6f}")
    print(f"    Mean absolute error: {mean_err:.6f}")
    normed_ok = max_err < 0.02 and mean_err < 0.005

    # Compare residual output (should be exact or near-exact since it's just an add)
    res_err = np.abs(residual_output.astype(np.float32) - expected_summed)
    res_max = res_err.max()
    res_mean = res_err.mean()
    print(f"  Residual output:")
    print(f"    Max absolute error:  {res_max:.6f}")
    print(f"    Mean absolute error: {res_mean:.6f}")
    residual_ok = res_max < 0.01

    ok = normed_ok and residual_ok
    print(f"  Result: {'PASS' if ok else 'FAIL'}")

    return ok, n_tasks, n_groups


if __name__ == "__main__":
    results = []

    # Test 1: SmolVLM decoder decode mode
    ok1, nt1, ng1 = test_skip_rmsnorm(1, 576, label="Decode (SmolVLM)")
    results.append(("Decode [1,576]", ok1, nt1, ng1))

    # Test 2: Prefill/batch
    ok2, nt2, ng2 = test_skip_rmsnorm(64, 576, label="Prefill (SmolVLM)")
    results.append(("Prefill [64,576]", ok2, nt2, ng2))

    # Test 3: Minimal K
    ok3, nt3, ng3 = test_skip_rmsnorm(1, 128, label="Minimal K")
    results.append(("Minimal [1,128]", ok3, nt3, ng3))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_ok = True
    for label, ok, nt, ng in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status}: {label} — {nt} HW tasks, {ng} submit groups")
        if not ok:
            all_ok = False

    if all_ok:
        print("\nALL TESTS PASSED: NPU SkipRMSNorm decomposition works")
    else:
        print("\nSOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)
