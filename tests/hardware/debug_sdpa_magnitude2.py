#!/usr/bin/env python3
"""Narrow down SDPA magnitude threshold and investigate root cause."""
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


def test_sdpa_detailed(S, S_k, scale_factor):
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

    # CPU reference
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
    max_diff = diff.max()

    # Also check: CPU softmax in FP16 precision (to see if the issue is softmax precision)
    # Recompute attention using FP16 intermediate scores
    q3_16 = q_data.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    k3_16 = k_data.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    v3_16 = v_data.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    scores_16 = (q3_16 @ k3_16.transpose(0, 2, 1) * SCALE)
    # Truncate to FP16 (simulating NPU matmul output)
    scores_16 = scores_16.astype(np.float16).astype(np.float32)
    scores_16 -= scores_16.max(axis=-1, keepdims=True)
    attn_16 = np.exp(scores_16)
    attn_16 /= attn_16.sum(axis=-1, keepdims=True)
    cpu_out_16 = (attn_16 @ v3_16).transpose(1, 0, 2).reshape(S, D).astype(np.float16)

    diff_16 = np.abs(cpu_out_16.astype(np.float32) - cpu_out.astype(np.float32))
    max_diff_16 = diff_16.max()

    print(f"  scale={scale_factor:.2f}: npu_vs_cpu={max_diff:.4f}  "
          f"fp16_trunc_vs_fp32={max_diff_16:.4f}")

    return max_diff


def main():
    print("=== Narrowing SDPA magnitude threshold ===")
    print("(Comparing NPU vs FP32-CPU and FP16-truncated-CPU vs FP32-CPU)")
    for s in [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 5.0]:
        test_sdpa_detailed(S, S, s)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
