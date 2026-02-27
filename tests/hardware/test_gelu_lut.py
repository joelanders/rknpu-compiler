#!/usr/bin/env python3
"""Focused GELU LUT diagnostic — test specific input values on NPU hardware."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)


def gelu_ref(x):
    """Reference GELU in FP32."""
    x32 = x.astype(np.float32)
    return (x32 * (1.0 / (1.0 + np.exp(-1.702 * x32)))).astype(np.float16)


def test_gelu(M, N, x_data, label):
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

    npu_out = out["y"][:M, :N]
    max_diff = np.abs(npu_out.astype(np.float32) - ref.astype(np.float32)).max()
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

    return max_diff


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
    test_gelu(M, N, x, "Test 1: Known values")

    # Test 2: Larger M (like encoder)
    M2, N2 = 8, 32
    x2 = np.zeros((M2, N2), dtype=np.float16)
    for i, v in enumerate(test_vals):
        x2[0, i] = v
        x2[1, i] = v  # duplicate in row 1
    test_gelu(M2, N2, x2, "Test 2: Same values, M=8")

    # Test 3: Random in [-10, 10]
    np.random.seed(42)
    M3, N3 = 4, 384
    x3 = (np.random.uniform(-10, 10, (M3, N3))).astype(np.float16)
    test_gelu(M3, N3, x3, "Test 3: Random [-10,10], M=4, N=384")

    # Test 4: Random in [-10, 10], M=750 (encoder size)
    M4, N4 = 750, 1536
    x4 = (np.random.uniform(-10, 10, (M4, N4))).astype(np.float16)
    test_gelu(M4, N4, x4, "Test 4: Random [-10,10], M=750, N=1536 (encoder)")

    # Test 5: M=1 (decoder size)
    M5, N5 = 1, 1536
    x5 = (np.random.uniform(-6, 2, (M5, N5))).astype(np.float16)
    test_gelu(M5, N5, x5, "Test 5: Random [-6,2], M=1, N=1536 (decoder)")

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
        d1 = np.abs(out_a["y"][:4,:384].astype(np.float32) - ref_a.astype(np.float32)).max()
        print(f"  Run 1 (randn): max_diff = {d1:.6f}")

        # Run 2: larger values
        x_b = (np.random.uniform(-10, 10, (4, 384))).astype(np.float16)
        out_b = model(x=x_b)
        ref_b = gelu_ref(x_b)
        d2 = np.abs(out_b["y"][:4,:384].astype(np.float32) - ref_b.astype(np.float32)).max()
        print(f"  Run 2 (uniform[-10,10]): max_diff = {d2:.6f}")

        # Run 3: same as run 1 again
        out_c = model(x=x_a)
        d3 = np.abs(out_c["y"][:4,:384].astype(np.float32) - ref_a.astype(np.float32)).max()
        print(f"  Run 3 (same as run 1): max_diff = {d3:.6f}")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
