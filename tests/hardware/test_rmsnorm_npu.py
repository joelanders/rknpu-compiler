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
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from npu.ir.tensors import Tensor
from npu.ir.ops import RMSNormOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


def cpu_rmsnorm(x, weight, eps=1e-5):
    """Reference RMSNorm in float32."""
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    rms = np.sqrt((x32 ** 2).mean(axis=-1, keepdims=True) + eps)
    return (x32 / rms * w32).astype(np.float32)


def test_rmsnorm(M, K, eps=1e-5, label=""):
    """Test NPU RMSNorm decomposition against CPU reference."""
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

    for i, (gs, gc) in enumerate(model._submit_groups):
        meta = model._plan.metadata.get(f'task_{gs}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        print(f"    Group {i}: start={gs}, count={gc} [{name}]")

    print("  Running inference...")
    result = model(input=test_input)
    output = result["output"]

    model.close()

    # Compare
    abs_err = np.abs(output.astype(np.float32) - expected)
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

    ok = max_err < 0.02 and mean_err < 0.005
    print(f"  Result: {'PASS' if ok else 'FAIL'}")

    return ok, n_tasks, n_groups


if __name__ == "__main__":
    results = []

    # Test 1: SmolVLM decoder decode mode
    ok1, nt1, ng1 = test_rmsnorm(1, 576, label="Decode (SmolVLM)")
    results.append(("Decode [1,576]", ok1, nt1, ng1))

    # Test 2: Prefill/batch
    ok2, nt2, ng2 = test_rmsnorm(64, 576, label="Prefill (SmolVLM)")
    results.append(("Prefill [64,576]", ok2, nt2, ng2))

    # Test 3: Minimal K
    ok3, nt3, ng3 = test_rmsnorm(1, 128, label="Minimal K")
    results.append(("Minimal [1,128]", ok3, nt3, ng3))

    # Test 4: SmolVLM2 decode dimensions (K=2048)
    ok4, nt4, ng4 = test_rmsnorm(1, 2048, label="SmolVLM2 decode (K=2048)")
    results.append(("SmolVLM2 [1,2048]", ok4, nt4, ng4))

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
