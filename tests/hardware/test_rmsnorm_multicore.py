#!/usr/bin/env python3
"""RMSNorm must be numerically identical under every legal core_mask.

Multi-task submit groups are PC-chained dependency chains, so the runtime
serialises them onto a single core (see npu/runtime/_model_setup.py).  This
test is the regression guard for that: before the fix, 0x3 and 0x7 returned
all zeros here while reporting success.
"""
import sys
import warnings

import numpy as np
import pytest

from conftest import cpu_rmsnorm

from npu.ir.tensors import Tensor
from npu.ir.ops import RMSNormOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


MAX_ERR_TOL = 0.02
MEAN_ERR_TOL = 0.005
CORE_MASKS = [0x1, 0x2, 0x4, 0x3, 0x7]


def _run_rmsnorm(M, K, core_mask, label=""):
    """Returns (max_err, mean_err, nonzero_fraction, group_masks)."""
    print(f"\n=== RMSNorm (M={M}, K={K}) core_mask=0x{core_mask:x} {label} ===")

    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    weight_t = Tensor(name="rms_weight", shape=(K,), dtype="float16")
    out = Tensor(name="output", shape=(M, K), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(weight_t)
    graph.add_op(RMSNormOp(name="rms", input=inp, weight=weight_t, output=out))
    graph.set_inputs(["input", "rms_weight"])
    graph.set_outputs(["output"])

    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)
    test_weight = np.random.randn(K).astype(np.float16) * 0.1 + 1.0
    expected = cpu_rmsnorm(test_input, test_weight)

    with warnings.catch_warnings():
        # The downgrade warning is the point of this test, not a failure.
        warnings.simplefilter("ignore")
        model = CompiledModel(graph, weights={"rms_weight": test_weight},
                              core_mask=core_mask)
    group_masks = sorted({m for _, _, m in model._submit_groups})
    print(f"  per-group core masks: {[hex(m) for m in group_masks]} "
          f"(requested 0x{core_mask:x})")
    result = model(input=test_input)
    output = result["output"]
    model.close()

    abs_err = np.abs(output.astype(np.float32) - expected)
    nonzero = np.count_nonzero(output)
    print(f"  Nonzero: {nonzero}/{output.size}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  Max error: {abs_err.max():.6f}, Mean error: {abs_err.mean():.6f}")

    ok = abs_err.max() < MAX_ERR_TOL and abs_err.mean() < MEAN_ERR_TOL
    print(f"  Result: {'PASS' if ok else 'FAIL'}")
    return abs_err.max(), abs_err.mean(), nonzero / output.size, group_masks


@pytest.mark.hw
@pytest.mark.parametrize("core_mask", CORE_MASKS)
def test_rmsnorm_core_mask(core_mask):
    """RMSNorm must be correct under every legal core_mask."""
    max_err, mean_err, nonzero_frac, group_masks = _run_rmsnorm(
        1, 2048, core_mask, label=f"mask 0x{core_mask:x}")
    assert nonzero_frac > 0.5, (
        f"core_mask=0x{core_mask:x}: only {nonzero_frac:.1%} of the output is "
        f"non-zero — the classic signature of a PC chain split across cores")
    assert max_err < MAX_ERR_TOL, (
        f"core_mask=0x{core_mask:x}: max abs error {max_err:.6f} exceeds "
        f"{MAX_ERR_TOL}")
    assert mean_err < MEAN_ERR_TOL, (
        f"core_mask=0x{core_mask:x}: mean abs error {mean_err:.6f} exceeds "
        f"{MEAN_ERR_TOL}")
    for m in group_masks:
        assert m in (0x1, 0x2, 0x4), (
            f"core_mask=0x{core_mask:x}: submit group kept multi-core mask "
            f"0x{m:x}; PC-chained groups must be serialised onto one core")


@pytest.mark.parametrize("core_mask", [0x0, 0x5, 0x6, 0x8])
def test_illegal_core_mask_rejected(core_mask):
    """Non-contiguous / empty masks must raise, not return a bare EINVAL."""
    from npu.runtime.device import resolve_core_mask
    with pytest.raises(ValueError):
        resolve_core_mask(core_mask, 1)


if __name__ == "__main__":
    results = []
    for cm in CORE_MASKS:
        max_err, mean_err, nz, _ = _run_rmsnorm(1, 2048, cm, f"mask 0x{cm:x}")
        ok = (max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL and nz > 0.5)
        results.append((f"0x{cm:x}", ok))

    print("\n" + "=" * 50)
    for label, ok in results:
        print(f"  {label}: {'PASS' if ok else 'FAIL'}")

    sys.exit(0 if all(ok for _, ok in results) else 1)
