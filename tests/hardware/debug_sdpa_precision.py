#!/usr/bin/env python3
"""Debug SDPA precision at S=1500 by testing each internal operation."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

D = 384
HEAD_DIM = 64
N_HEADS = 6
S = 1500
SCALE = 1.0 / np.sqrt(float(HEAD_DIM))


def test_matmul(M, K, N, label):
    """Test a single matmul at given dimensions."""
    from npu.ir.graph import OpGraph
    from npu.ir.ops import MatmulOp
    from npu.ir.tensors import Tensor
    from npu.runtime.compiled import CompiledModel

    g = OpGraph()
    A = Tensor("A", (M, K), "float16")
    B = Tensor("B", (K, N), "float16")
    C = Tensor("C", (M, N), "float16")
    for t in [A, B, C]:
        g.add_tensor(t)
    g.add_op(MatmulOp(name="mm", A=A, B=B, C=C))
    g.set_inputs(["A"])
    g.set_outputs(["C"])

    np.random.seed(42)
    a = np.random.randn(M, K).astype(np.float16)
    b = np.random.randn(K, N).astype(np.float16)

    model = CompiledModel(g, weights={"B": b})
    model.write_input("A", a)
    model.execute()
    npu_out = model.read_output("C").reshape(M, N)
    model.close()

    cpu_out = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
    diff = np.abs(npu_out.astype(np.float32) - cpu_out.astype(np.float32))
    print(f"  {label} [{M},{K}]@[{K},{N}]: max={diff.max():.4f} mean={diff.mean():.6f}")

    # Check specific rows for errors
    row_max = diff.max(axis=1)
    bad_rows = np.where(row_max > 1.0)[0]
    if len(bad_rows) > 0:
        print(f"    BAD rows (diff>1.0): {bad_rows[:10]}... (total {len(bad_rows)})")
    return diff.max()


def test_sdpa_cpu_reference(S, S_k):
    """Test full SDPA: NPU vs CPU reference."""
    from npu.ir.graph import OpGraph
    from npu.ir.ops import GroupQueryAttentionOp
    from npu.ir.tensors import Tensor
    from npu.runtime.compiled import CompiledModel

    g = OpGraph()
    q = Tensor("q", (1, S, D), "float16")
    k = Tensor("k", (1, S_k, D), "float16")
    v = Tensor("v", (1, S_k, D), "float16")
    out = Tensor("out", (1, S, D), "float16")
    for t in [q, k, v, out]:
        g.add_tensor(t)
    g.add_op(GroupQueryAttentionOp(
        name="sdpa", query=q, key=k, value=v, output=out,
        num_heads=N_HEADS, kv_num_heads=N_HEADS, scale=SCALE,
    ))
    g.set_inputs(["q", "k", "v"])
    g.set_outputs(["out"])

    np.random.seed(42)
    q_data = np.random.randn(1, S, D).astype(np.float16) * 0.1
    k_data = np.random.randn(1, S_k, D).astype(np.float16) * 0.1
    v_data = np.random.randn(1, S_k, D).astype(np.float16) * 0.1

    model = CompiledModel(g, weights={},
                         config={'enable_sdpa_npu': True})
    model.write_input("q", q_data)
    model.write_input("k", k_data)
    model.write_input("v", v_data)
    model.execute()
    npu_out = model.read_output("out").reshape(S, D)
    model.close()

    # CPU SDPA reference (per head)
    q_flat = q_data.reshape(S, D).astype(np.float32)
    k_flat = k_data.reshape(S_k, D).astype(np.float32)
    v_flat = v_data.reshape(S_k, D).astype(np.float32)

    cpu_out = np.zeros((S, D), dtype=np.float32)
    for h in range(N_HEADS):
        qh = q_flat[:, h*HEAD_DIM:(h+1)*HEAD_DIM]
        kh = k_flat[:, h*HEAD_DIM:(h+1)*HEAD_DIM]
        vh = v_flat[:, h*HEAD_DIM:(h+1)*HEAD_DIM]
        scores = qh @ kh.T * SCALE
        scores -= scores.max(axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        attn = exp_s / exp_s.sum(axis=-1, keepdims=True)
        cpu_out[:, h*HEAD_DIM:(h+1)*HEAD_DIM] = attn @ vh

    cpu_out = cpu_out.astype(np.float16)
    diff = np.abs(npu_out.astype(np.float32) - cpu_out.astype(np.float32))
    print(f"  SDPA S={S} S_k={S_k}: max={diff.max():.4f} mean={diff.mean():.6f}")

    # Check per-head
    for h in range(N_HEADS):
        hd = diff[:, h*HEAD_DIM:(h+1)*HEAD_DIM]
        print(f"    Head {h}: max={hd.max():.4f} mean={hd.mean():.6f}")


def main():
    print("=== Testing SDPA component matmuls ===")
    print("\nQK matmul (S*rep x D) @ (D x S_k):")
    test_matmul(S, HEAD_DIM, S, "QK")

    print("\nAV matmul (S*rep x S_k) @ (S_k x D):")
    test_matmul(S, S, HEAD_DIM, "AV")

    print("\nRowSum matmul (S*rep x S_k) @ (S_k x D):")
    test_matmul(S, S, HEAD_DIM, "RowSum")

    # Test smaller SDPA first
    print("\n=== Testing SDPA at various sizes ===")
    for s in [64, 128, 256, 512, 750, 1500]:
        print(f"\nS={s}:")
        try:
            test_sdpa_cpu_reference(s, s)
        except Exception as e:
            print(f"  FAILED: {e}")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
