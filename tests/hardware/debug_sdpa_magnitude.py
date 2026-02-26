#!/usr/bin/env python3
"""Test SDPA with various input magnitudes to check if precision degrades."""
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


def test_sdpa(S, S_k, scale_factor, label):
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
    q_data = (np.random.randn(1, S, D) * scale_factor).astype(np.float16)
    k_data = (np.random.randn(1, S_k, D) * scale_factor).astype(np.float16)
    v_data = (np.random.randn(1, S_k, D) * scale_factor).astype(np.float16)

    model = CompiledModel(g, weights={}, config={'enable_sdpa_npu': True})
    model.write_input("q", q_data)
    model.write_input("k", k_data)
    model.write_input("v", v_data)
    model.execute()
    npu_out = model.read_output("out").reshape(S, D)
    model.close()

    # CPU SDPA reference
    q_flat = q_data.reshape(S, D).astype(np.float32)
    k_flat = k_data.reshape(S_k, D).astype(np.float32)
    v_flat = v_data.reshape(S_k, D).astype(np.float32)

    q3 = q_flat.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    k3 = k_flat.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    v3 = v_flat.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    scores = q3 @ k3.transpose(0, 2, 1) * SCALE
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    cpu_out = (attn @ v3).transpose(1, 0, 2).reshape(S, D).astype(np.float16)

    diff = np.abs(npu_out.astype(np.float32) - cpu_out.astype(np.float32))
    print(f"  {label} scale={scale_factor}: max={diff.max():.4f} mean={diff.mean():.6f} "
          f"q_range=[{q_data.min():.1f},{q_data.max():.1f}]")


def main():
    print("=== SDPA at S=1500 with various input magnitudes ===")
    for s in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        test_sdpa(S, S, s, f"S={S}")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
