#!/usr/bin/env python3
"""Step-by-step SDPA debug: trace each internal phase and compare with CPU."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

D = 384; HEAD_DIM = 64; N_HEADS = 6; S = 1500
SCALE = 1.0 / np.sqrt(float(HEAD_DIM))

def test_qk_matmul(scale_factor):
    """Test QK matmul precision: q[S,HD] @ k_scaled[HD,S] → scores[S,S]."""
    from npu.ir.graph import OpGraph
    from npu.ir.ops import MatmulOp
    from npu.ir.tensors import Tensor
    from npu.runtime.compiled import CompiledModel

    np.random.seed(42)
    # For one head group (rep=1, one head at a time)
    q = (np.random.randn(S, HEAD_DIM) * scale_factor).astype(np.float16)
    k = (np.random.randn(S, HEAD_DIM) * scale_factor).astype(np.float16)
    # Scale baked into K (transposed: K^T * scale)
    k_scaled = (k.astype(np.float32) * SCALE).astype(np.float16).T  # [HD, S]

    g = OpGraph()
    A = Tensor("A", (S, HEAD_DIM), "float16")
    B = Tensor("B", (HEAD_DIM, S), "float16")
    C = Tensor("C", (S, S), "float16")
    for t in [A, B, C]: g.add_tensor(t)
    g.add_op(MatmulOp(name="qk", A=A, B=B, C=C))
    g.set_inputs(["A"])
    g.set_outputs(["C"])

    model = CompiledModel(g, weights={"B": k_scaled})
    model.write_input("A", q)
    model.execute()
    npu_scores = model.read_output("C").reshape(S, S)
    model.close()

    cpu_scores = (q.astype(np.float32) @ k_scaled.astype(np.float32)).astype(np.float16)
    diff = np.abs(npu_scores.astype(np.float32) - cpu_scores.astype(np.float32))
    print(f"  QK matmul: max_diff={diff.max():.4f} mean={diff.mean():.6f}")
    print(f"    score_range=[{npu_scores.min():.2f}, {npu_scores.max():.2f}]")

    # Check max-subtracted range
    row_max = npu_scores.max(axis=-1, keepdims=True)
    shifted = npu_scores.astype(np.float32) - row_max.astype(np.float32)
    below_neg8 = (shifted < -8.0).sum()
    total = shifted.size
    print(f"    after max-subtract: min={shifted.min():.2f} max={shifted.max():.2f}")
    print(f"    entries < -8: {below_neg8}/{total} ({100*below_neg8/total:.1f}%)")

    return npu_scores, cpu_scores


def test_exp_precision(scores_fp16):
    """Test exp LUT precision on shifted scores."""
    from npu.ir.graph import OpGraph
    from npu.ir.ops import SiLUOp  # We don't have a standalone exp op, but we can check
    # Actually, let's just compute what the CPU max-subtract gives us
    scores = scores_fp16.astype(np.float32)
    row_max = scores.max(axis=-1, keepdims=True)
    shifted = (scores - row_max).astype(np.float16).astype(np.float32)

    # Exp in FP32 (reference)
    exp_true = np.exp(shifted)

    # Simulate exp LUT: values < -8 get clamped to exp(-8)
    exp_lut_sim = np.exp(np.maximum(shifted, -8.0))

    diff = np.abs(exp_lut_sim - exp_true)
    # Only check where there's meaningful difference
    mask = exp_true > 1e-10
    print(f"  Exp LUT sim: max_diff={diff.max():.6f} mean={diff[mask].mean():.8f}")
    print(f"    exp_true range: [{exp_true.min():.6e}, {exp_true.max():.6e}]")

    # Compute attention output difference
    exp_sum_true = exp_true.sum(axis=-1, keepdims=True)
    exp_sum_lut = exp_lut_sim.sum(axis=-1, keepdims=True)
    sum_diff = np.abs(exp_sum_true - exp_sum_lut)
    print(f"    row_sum_diff: max={sum_diff.max():.4f} mean={sum_diff.mean():.6f}")

    attn_true = exp_true / exp_sum_true
    attn_lut = exp_lut_sim / exp_sum_lut
    attn_diff = np.abs(attn_true - attn_lut)
    print(f"    attn_weight_diff: max={attn_diff.max():.6f} mean={attn_diff.mean():.8f}")


def test_reproducibility():
    """Check if SDPA produces identical results on two runs."""
    from npu.ir.graph import OpGraph
    from npu.ir.ops import GroupQueryAttentionOp
    from npu.ir.tensors import Tensor
    from npu.runtime.compiled import CompiledModel

    np.random.seed(42)
    q_data = (np.random.randn(1, S, D) * 2.0).astype(np.float16)
    k_data = (np.random.randn(1, S, D) * 2.0).astype(np.float16)
    v_data = (np.random.randn(1, S, D) * 2.0).astype(np.float16)

    results = []
    for run_idx in range(2):
        g = OpGraph()
        q = Tensor("q", (1, S, D), "float16")
        k = Tensor("k", (1, S, D), "float16")
        v = Tensor("v", (1, S, D), "float16")
        out = Tensor("out", (1, S, D), "float16")
        for t in [q, k, v, out]: g.add_tensor(t)
        g.add_op(GroupQueryAttentionOp(
            name="sdpa", query=q, key=k, value=v, output=out,
            num_heads=N_HEADS, kv_num_heads=N_HEADS, scale=SCALE,
        ))
        g.set_inputs(["q", "k", "v"])
        g.set_outputs(["out"])

        model = CompiledModel(g, weights={}, config={'enable_sdpa_npu': True})
        model.write_input("q", q_data)
        model.write_input("k", k_data)
        model.write_input("v", v_data)
        model.execute()
        results.append(model.read_output("out").copy())
        model.close()

    diff = np.abs(results[0].astype(np.float32) - results[1].astype(np.float32))
    print(f"  Reproducibility (2 runs, scale=2.0): max_diff={diff.max():.6f}")


def main():
    print("=== SDPA Step-by-Step Debug ===\n")

    print("1. Reproducibility check:")
    test_reproducibility()

    for sf in [1.0, 2.0]:
        print(f"\n2. QK matmul (scale_factor={sf}):")
        npu_scores, cpu_scores = test_qk_matmul(sf)

        print(f"\n3. Exp LUT analysis (scale_factor={sf}):")
        test_exp_precision(npu_scores)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
