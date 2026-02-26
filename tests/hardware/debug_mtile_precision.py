#!/usr/bin/env python3
"""Test NPU matmul precision at various M sizes to isolate M-tiling errors."""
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


def test_matmul(device, M, K, N, label=""):
    np.random.seed(42)
    A = np.random.randn(M, K).astype(np.float16)
    B_data = np.random.randn(K, N).astype(np.float16)

    # CPU reference (FP32 accumulation)
    cpu_out = (A.astype(np.float32) @ B_data.astype(np.float32)).astype(np.float16)

    # NPU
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
    mean_diff = diff.mean()

    # Find worst row
    row_diffs = diff.max(axis=1)
    worst_row = row_diffs.argmax()

    m_tile = compute_m_tile(K, M if M > 1 else None)
    n_tiles = (M + m_tile - 1) // m_tile if M > 1 else 1

    print(f"  M={M:5d} K={K:3d} N={N:3d} {label:20s}: "
          f"max={max_diff:8.4f} mean={mean_diff:8.6f} "
          f"worst_row={worst_row:5d} "
          f"m_tile={m_tile:4d} n_tiles={n_tiles}")
    return max_diff


def main():
    device = Device()
    K, N = 384, 384

    print(f"Matmul precision sweep: K={K}, N={N}")
    print(f"  m_tile for K={K}: {compute_m_tile(K)}")
    print()

    # Test various M values
    m_values = [
        (1, "trivial"),
        (4, "min pad"),
        (8, "2 rows"),
        (100, "small"),
        (200, "medium"),
        (400, "near 1 tile"),
        (468, "exactly 1 tile"),
        (469, "1 tile + 1 row"),
        (472, "1 tile + 4 rows"),
        (500, "1.07 tiles"),
        (750, "1.6 tiles"),
        (936, "2 tiles exact"),
        (1000, "2.14 tiles"),
        (1500, "3.2 tiles (encoder)"),
    ]

    for M, label in m_values:
        test_matmul(device, M, K, N, label)

    # Also test with K=1536 (MLP FC2 size)
    print(f"\nMatmul precision sweep: K=1536, N={N}")
    print(f"  m_tile for K=1536: {compute_m_tile(1536)}")
    print()

    m_values_mlp = [
        (1, "decoder MLP"),
        (4, "small"),
        (100, "medium"),
        (1500, "encoder MLP"),
    ]
    for M, label in m_values_mlp:
        test_matmul(device, M, 1536, N, label)

    device.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
