#!/usr/bin/env python3
"""GELU LUT hardware test — NPU GELU vs the FP32 reference.

Was a print-only diagnostic: it ran on hardware and reported max_diff but
never failed.  Now asserts, on a full-scale criterion (1% of the reference
output range) plus NMSE, so a broken LUT is visible in a pytest run.
"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import as_2d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)


def gelu_ref(x):
    """Reference GELU in FP32."""
    x32 = x.astype(np.float32)
    return (x32 * (1.0 / (1.0 + np.exp(-1.702 * x32)))).astype(np.float16)


# 1% of the reference output range, plus a small FP16 floor.
FULL_SCALE_FRAC = 0.01
ABS_FLOOR = 0.01
NMSE_TOL = 1e-4


def _known_values():
    return [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0,
            -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0,
            6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 15.0,
            -7.0, -8.0, -9.0, -10.0, -12.0, -14.0, -15.0, -16.0]


def _case_known(M, N):
    x = np.zeros((M, N), dtype=np.float16)
    for r in range(min(M, 2)):
        for i, v in enumerate(_known_values()):
            x[r, i] = v
    return x


def _case_uniform(M, N, lo, hi, seed=42):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, (M, N)).astype(np.float16)


# (label, x_factory)
GELU_CASES = [
    ("Known values [4,32]", lambda: _case_known(4, 32)),
    ("Known values [8,32]", lambda: _case_known(8, 32)),
    ("Random [-10,10] [4,384]", lambda: _case_uniform(4, 384, -10, 10)),
    ("Random [-10,10] [750,1536] (encoder)",
     lambda: _case_uniform(750, 1536, -10, 10)),
    ("Random [-6,2] [1,1536] (decoder)",
     lambda: _case_uniform(1, 1536, -6, 2)),
]


def _nmse(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    denom = np.mean(ref ** 2)
    if denom == 0:
        return float(np.mean(got ** 2))
    return float(np.mean((got - ref) ** 2) / denom)


def _gelu_tolerance(ref):
    return FULL_SCALE_FRAC * float(ref.max() - ref.min()) + ABS_FLOOR


def _run_gelu(M, N, x_data, label):
    """Build a GELU graph, run on NPU, compare to reference."""
    from npu.ir import Tensor, GeluOp, OpGraph
    from npu.runtime import CompiledModel

    g = OpGraph()
    x = Tensor(name="x", shape=(M, N), dtype="float16")
    y = Tensor(name="y", shape=(M, N), dtype="float16")
    g.add_tensor(x)
    g.add_tensor(y)
    g.add_op(GeluOp(name="gelu", input=x, output=y))
    g.set_inputs(["x"])
    g.set_outputs(["y"])

    ref = gelu_ref(x_data)

    with CompiledModel(g, weights={}) as model:
        out = model(x=x_data)

    npu_out = as_2d(out["y"], M, N)
    max_diff = np.abs(npu_out - ref.astype(np.float32)).max()
    print(f"\n{label} (shape [{M},{N}]):")
    print(f"  max_diff = {max_diff:.6f}")
    print(f"  input range:  [{x_data.min():.4f}, {x_data.max():.4f}]")
    print(f"  NPU range:    [{npu_out.min():.4f}, {npu_out.max():.4f}]")
    print(f"  ref range:    [{ref.min():.4f}, {ref.max():.4f}]")

    # Show individual values for small arrays
    if M * N <= 64:
        for i in range(min(M * N, 32)):
            xi = x_data.flat[i]
            ni = npu_out.flat[i]
            ri = ref.flat[i]
            err = abs(float(ni) - float(ri))
            flag = " <<< ERROR" if err > 0.1 else ""
            print(f"  x={float(xi):+8.4f}  NPU={float(ni):+8.4f}  ref={float(ri):+8.4f}  err={err:.4f}{flag}")

    return max_diff, _nmse(npu_out, ref.astype(np.float32)), ref


@pytest.mark.hw
@pytest.mark.parametrize("label,factory", GELU_CASES,
                         ids=[c[0] for c in GELU_CASES])
def test_gelu_lut_npu(label, factory):
    """The DPU GELU LUT must match x*sigmoid(1.702x) within 1% of full scale."""
    x = factory()
    M, N = x.shape
    max_diff, nmse, ref = _run_gelu(M, N, x, label)
    tol = _gelu_tolerance(ref)
    assert max_diff <= tol, (
        f"GELU LUT ({label}): max abs error {max_diff:.6f} exceeds "
        f"{tol:.6f} (1% of the {float(ref.max() - ref.min()):.3f} reference "
        f"output range)")
    assert nmse < NMSE_TOL, (
        f"GELU LUT ({label}): NMSE {nmse:.3e} exceeds {NMSE_TOL:.0e}")


@pytest.mark.hw
def test_gelu_lut_repeated_runs():
    """The LUT must survive re-execution with different data (LUT SRAM reuse)."""
    from npu.ir import Tensor, GeluOp, OpGraph
    from npu.runtime import CompiledModel

    g = OpGraph()
    xt = Tensor(name="x", shape=(4, 384), dtype="float16")
    yt = Tensor(name="y", shape=(4, 384), dtype="float16")
    g.add_tensor(xt); g.add_tensor(yt)
    g.add_op(GeluOp(name="gelu", input=xt, output=yt))
    g.set_inputs(["x"]); g.set_outputs(["y"])

    rng = np.random.default_rng(7)
    x_a = rng.standard_normal((4, 384)).astype(np.float16)
    x_b = rng.uniform(-10, 10, (4, 384)).astype(np.float16)

    with CompiledModel(g, weights={}) as model:
        runs = [("run1 randn", x_a), ("run2 uniform", x_b),
                ("run3 randn again", x_a)]
        for name, xd in runs:
            out = as_2d(model(x=xd)["y"], 4, 384)
            ref = gelu_ref(xd).astype(np.float32)
            d = np.abs(out - ref).max()
            tol = _gelu_tolerance(ref)
            assert d <= tol, (
                f"GELU LUT {name}: max abs error {d:.6f} exceeds {tol:.6f}")


def main():
    print("=== GELU LUT Hardware Diagnostic ===\n")

    # Test 1: Small values (should work)
    M, N = 4, 32
    x = np.zeros((M, N), dtype=np.float16)
    test_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0,
                 -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0,
                 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 15.0,
                 -7.0, -8.0, -9.0, -10.0, -12.0, -14.0, -15.0, -16.0]
    for i, v in enumerate(test_vals):
        x[0, i] = v
    # Fill remaining rows with zeros
    _run_gelu(M, N, x, "Test 1: Known values")

    # Test 2: Larger M (like encoder)
    M2, N2 = 8, 32
    x2 = np.zeros((M2, N2), dtype=np.float16)
    for i, v in enumerate(test_vals):
        x2[0, i] = v
        x2[1, i] = v  # duplicate in row 1
    _run_gelu(M2, N2, x2, "Test 2: Same values, M=8")

    # Test 3: Random in [-10, 10]
    np.random.seed(42)
    M3, N3 = 4, 384
    x3 = (np.random.uniform(-10, 10, (M3, N3))).astype(np.float16)
    _run_gelu(M3, N3, x3, "Test 3: Random [-10,10], M=4, N=384")

    # Test 4: Random in [-10, 10], M=750 (encoder size)
    M4, N4 = 750, 1536
    x4 = (np.random.uniform(-10, 10, (M4, N4))).astype(np.float16)
    _run_gelu(M4, N4, x4, "Test 4: Random [-10,10], M=750, N=1536 (encoder)")

    # Test 5: M=1 (decoder size)
    M5, N5 = 1, 1536
    x5 = (np.random.uniform(-6, 2, (M5, N5))).astype(np.float16)
    _run_gelu(M5, N5, x5, "Test 5: Random [-6,2], M=1, N=1536 (decoder)")

    # Test 6: Run same model twice with different data
    print("\n\n=== Test 6: Same model, two runs ===")
    from npu.ir import Tensor, GeluOp, OpGraph
    from npu.runtime import CompiledModel

    g = OpGraph()
    xt = Tensor(name="x", shape=(4, 384), dtype="float16")
    yt = Tensor(name="y", shape=(4, 384), dtype="float16")
    g.add_tensor(xt); g.add_tensor(yt)
    g.add_op(GeluOp(name="gelu", input=xt, output=yt))
    g.set_inputs(["x"]); g.set_outputs(["y"])

    with CompiledModel(g, weights={}) as model:
        # Run 1: small values
        x_a = np.random.randn(4, 384).astype(np.float16)
        out_a = model(x=x_a)
        ref_a = gelu_ref(x_a)
        d1 = np.abs(as_2d(out_a["y"], 4, 384) - ref_a.astype(np.float32)).max()
        print(f"  Run 1 (randn): max_diff = {d1:.6f}")

        # Run 2: larger values
        x_b = (np.random.uniform(-10, 10, (4, 384))).astype(np.float16)
        out_b = model(x=x_b)
        ref_b = gelu_ref(x_b)
        d2 = np.abs(as_2d(out_b["y"], 4, 384) - ref_b.astype(np.float32)).max()
        print(f"  Run 2 (uniform[-10,10]): max_diff = {d2:.6f}")

        # Run 3: same as run 1 again
        out_c = model(x=x_a)
        d3 = np.abs(as_2d(out_c["y"], 4, 384) - ref_a.astype(np.float32)).max()
        print(f"  Run 3 (same as run 1): max_diff = {d3:.6f}")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
