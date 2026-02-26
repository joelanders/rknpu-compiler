#!/usr/bin/env python3
"""Narrow down the exact M threshold where matmul precision breaks."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from npu.ir.graph import OpGraph
from npu.ir.tensors import Tensor
from npu.ir.ops import MatmulOp
from npu.runtime.compiled import CompiledModel
from npu.runtime.device import Device
from npu.backend.tiling import compute_m_tile


def _t(name, shape):
    return Tensor(name, shape, "float16")


def build_matmul_graph(M, K, N):
    g = OpGraph()
    A = _t("A", (M, K))
    B = _t("B", (K, N))
    C = _t("C", (M, N))
    for t in [A, B, C]:
        g.add_tensor(t)
    g.add_op(MatmulOp(name="mm", A=A, B=B, C=C))
    g.set_inputs(["A"])
    g.set_outputs(["C"])
    return g, B


def test_matmul(device, M, K, N):
    np.random.seed(42)
    A = np.random.randn(M, K).astype(np.float16)
    B_data = np.random.randn(K, N).astype(np.float16)

    cpu_out = (A.astype(np.float32) @ B_data.astype(np.float32)).astype(np.float16)

    graph, B_tensor = build_matmul_graph(M, K, N)
    weights = {B_tensor.name: B_data}
    model = CompiledModel(graph, weights=weights, device=device)
    model.write_input("A", A)
    model.execute()
    npu_raw = model.read_output("C")
    npu_out = np.ascontiguousarray(npu_raw).reshape(M, N)
    model.close()

    diff = np.abs(npu_out.astype(np.float32) - cpu_out.astype(np.float32))
    max_diff = diff.max()

    row_diffs = diff.max(axis=1)
    worst_row = row_diffs.argmax()
    # Find first row with large error
    bad_rows = np.where(row_diffs > 1.0)[0]
    first_bad = int(bad_rows[0]) if len(bad_rows) > 0 else -1

    return max_diff, worst_row, first_bad, npu_out, cpu_out


def main():
    device = Device()
    K, N = 384, 384

    # Part 1: Binary search for threshold
    print(f"=== Binary search for M threshold (K={K}, N={N}) ===")
    # We know M=200 is fine, M=400 is broken
    for M in [200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400]:
        max_diff, worst_row, first_bad, _, _ = test_matmul(device, M, K, N)
        marker = " *** BROKEN ***" if max_diff > 1.0 else ""
        print(f"  M={M:4d}: max_diff={max_diff:10.4f} worst_row={worst_row} first_bad_row={first_bad}{marker}")

    # Part 2: For M=400, examine the error pattern in detail
    print(f"\n=== Error pattern analysis M=400 K={K} N={N} ===")
    max_diff, worst_row, first_bad, npu_out, cpu_out = test_matmul(device, 400, K, N)
    diff = np.abs(npu_out.astype(np.float32) - cpu_out.astype(np.float32))
    row_diffs = diff.max(axis=1)
    col_diffs = diff.max(axis=0)

    # Row error histogram
    print(f"Row errors (max per row):")
    for bucket_start in range(0, 400, 40):
        bucket_end = min(bucket_start + 40, 400)
        bucket_max = row_diffs[bucket_start:bucket_end].max()
        bucket_mean = row_diffs[bucket_start:bucket_end].mean()
        print(f"  rows {bucket_start:3d}-{bucket_end-1:3d}: max={bucket_max:10.4f} mean={bucket_mean:8.4f}")

    # Column error histogram
    print(f"\nColumn errors (max per col):")
    for bucket_start in range(0, 384, 48):
        bucket_end = min(bucket_start + 48, 384)
        bucket_max = col_diffs[bucket_start:bucket_end].max()
        bucket_mean = col_diffs[bucket_start:bucket_end].mean()
        print(f"  cols {bucket_start:3d}-{bucket_end-1:3d}: max={bucket_max:10.4f} mean={bucket_mean:8.4f}")

    # Check if errors are in specific channel groups (groups of 8 cols)
    print(f"\nErrors by output channel group (8-wide):")
    for g in range(N // 8):
        g_cols = slice(g*8, (g+1)*8)
        g_diff = diff[:, g_cols]
        g_max = g_diff.max()
        if g_max > 1.0:
            g_worst_row = g_diff.max(axis=1).argmax()
            print(f"  group {g:2d} (cols {g*8:3d}-{g*8+7:3d}): max={g_max:10.4f} worst_row={g_worst_row}")

    # Part 3: Also check K=1536 threshold
    print(f"\n=== Binary search for M threshold (K=1536, N={N}) ===")
    for M in [4, 8, 16, 32, 48, 64, 80, 100]:
        max_diff, worst_row, first_bad, _, _ = test_matmul(device, M, 1536, N)
        marker = " *** BROKEN ***" if max_diff > 1.0 else ""
        print(f"  M={M:4d}: max_diff={max_diff:10.4f} worst_row={worst_row} first_bad_row={first_bad}{marker}")

    device.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
