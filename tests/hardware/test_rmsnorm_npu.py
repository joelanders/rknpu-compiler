#!/usr/bin/env python3
"""Test NPU RMSNorm decomposition.

Validates that the 6-task NPU RMSNorm decomposition produces results
matching the CPU reference within FP16 tolerance.

Tests:
  1. Small: [1, 576]  — SmolVLM decoder hidden dim, decode mode (S=1)
  2. Medium: [64, 576] — batch/prefill scenario
  3. Tiny: [1, 128]   — minimal 32-aligned K

Usage:
    python3 tests/hardware/test_rmsnorm_npu.py
"""
import sys
import numpy as np
import pytest

from conftest import cpu_rmsnorm, as_2d

from npu.ir.tensors import Tensor
from npu.ir.ops import RMSNormOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


MAX_ERR_TOL = 0.02
MEAN_ERR_TOL = 0.005

# (M, K, label) — the shapes the runners actually use.
RMSNORM_CASES = [
    (1, 576, "Decode (SmolVLM)"),
    (64, 576, "Prefill (SmolVLM)"),
    (1, 128, "Minimal K"),
    (1, 2048, "SmolVLM2 decode (K=2048)"),
]


def _run_rmsnorm(M, K, eps=1e-5, label=""):
    """Run NPU RMSNorm against the CPU reference.

    Returns (max_err, mean_err, n_tasks, n_groups).
    """
    print(f"\n=== RMSNorm NPU Test: {label} (M={M}, K={K}) ===")

    # Build graph
    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    weight_t = Tensor(name="rms_weight", shape=(K,), dtype="float16")
    out = Tensor(name="output", shape=(M, K), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(weight_t)
    graph.add_op(RMSNormOp(
        name="rms",
        input=inp,
        weight=weight_t,
        output=out,
        eps=eps,
    ))
    graph.set_inputs(["input", "rms_weight"])
    graph.set_outputs(["output"])

    # Test data
    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)
    test_weight = np.random.randn(K).astype(np.float16) * 0.1 + 1.0

    # CPU reference
    expected = cpu_rmsnorm(test_input, test_weight, eps)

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

    for i, (gs, gc, gm) in enumerate(model._submit_groups):
        meta = model._plan.metadata.get(f'task_{gs}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        print(f"    Group {i}: start={gs}, count={gc}, core_mask=0x{gm:x} [{name}]")

    print("  Running inference...")
    result = model(input=test_input)
    output = as_2d(result["output"], M, K)

    model.close()

    # Compare
    abs_err = np.abs(output - expected)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    ref_abs = np.abs(expected) + 1e-6
    rel_err = (abs_err / ref_abs)
    max_rel = rel_err.max()
    mean_rel = rel_err.mean()

    print(f"  Max absolute error:  {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")
    print(f"  Max relative error:  {max_rel:.4%}")
    print(f"  Mean relative error: {mean_rel:.4%}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  Expected range: [{expected.min():.4f}, {expected.max():.4f}]")

    ok = max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL
    print(f"  Result: {'PASS' if ok else 'FAIL'}")

    return max_err, mean_err, n_tasks, n_groups


@pytest.mark.hw
@pytest.mark.parametrize("M,K,label", RMSNORM_CASES)
def test_rmsnorm_npu(M, K, label):
    """The 6-task NPU RMSNorm decomposition must match the CPU reference."""
    max_err, mean_err, _, _ = _run_rmsnorm(M, K, label=label)
    assert max_err < MAX_ERR_TOL, (
        f"RMSNorm [{M},{K}] ({label}): max abs error {max_err:.6f} exceeds "
        f"{MAX_ERR_TOL}")
    assert mean_err < MEAN_ERR_TOL, (
        f"RMSNorm [{M},{K}] ({label}): mean abs error {mean_err:.6f} exceeds "
        f"{MEAN_ERR_TOL}")


if __name__ == "__main__":
    results = []
    for M, K, label in RMSNORM_CASES:
        max_err, mean_err, nt, ng = _run_rmsnorm(M, K, label=label)
        ok = max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL
        results.append((f"{label} [{M},{K}]", ok, nt, ng))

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
        print("\nALL TESTS PASSED: NPU RMSNorm decomposition works")
    else:
        print("\nSOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)
