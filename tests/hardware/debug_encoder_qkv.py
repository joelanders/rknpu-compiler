#!/usr/bin/env python3
"""Debug: isolate encoder LN+QKV accuracy issue at M=1500.

Tests:
1. Standalone matmul [1500, 384] @ [384, 384] + bias on NPU vs CPU
2. Combined LN+matmul on NPU vs CPU
3. Compares actual Whisper layer 0 weights
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")

D = 384
ENCODER_SEQ = 1500

from npu.ir.tensors import Tensor
from npu.ir.graph import OpGraph
from npu.ir.ops import MatmulOp, LayerNormOp, ElementwiseOp
from npu.runtime.compiled import CompiledModel
from npu.runtime.device import Device

def _t(name, shape):
    return Tensor(name, shape, "float16")

def _r(arr, *shape):
    return np.ascontiguousarray(arr).reshape(*shape)


def build_matmul_bias_graph(M, K, N):
    """Matmul + bias: [M,K] @ [K,N] + [N] → [M,N]."""
    g = OpGraph()
    A = _t("A", (M, K))
    B = _t("B", (K, N))
    bias = _t("bias", (N,))
    C = _t("C", (M, N))
    for t in [A, B, bias]:
        g.add_tensor(t)
    g.add_op(MatmulOp(name="mm", A=A, B=B, C=C,
                       precision="float16", bias=bias))
    g.set_inputs(["A", "B", "bias"])
    g.set_outputs(["C"])
    return g


def build_matmul_nobias_graph(M, K, N):
    """Matmul no bias: [M,K] @ [K,N] → [M,N]."""
    g = OpGraph()
    A = _t("A", (M, K))
    B = _t("B", (K, N))
    C = _t("C", (M, N))
    for t in [A, B]:
        g.add_tensor(t)
    g.add_op(MatmulOp(name="mm", A=A, B=B, C=C,
                       precision="float16"))
    g.set_inputs(["A", "B"])
    g.set_outputs(["C"])
    return g


def build_ln_plus_matmul_graph(M, K, N, has_bias=True):
    """LN([M,K]) → matmul [K,N] + optional bias → [M,N]."""
    g = OpGraph()
    x = _t("x", (M, K))
    ln_w = _t("ln_w", (K,))
    ln_b = _t("ln_b", (K,))
    ln_out = _t("ln_out", (M, K))
    B = _t("B", (K, N))
    C = _t("C", (M, N))

    inp = [x, ln_w, ln_b, B]

    bias = None
    if has_bias:
        bias = _t("bias", (N,))
        inp.append(bias)

    for t in inp:
        g.add_tensor(t)

    g.add_op(LayerNormOp(name="ln", input=x, output=ln_out,
                          normalized_shape=(K,), weight=ln_w, bias=ln_b))
    g.add_op(MatmulOp(name="mm", A=ln_out, B=B, C=C,
                       precision="float16", bias=bias))

    input_names = ["x", "ln_w", "ln_b", "B"]
    if has_bias:
        input_names.append("bias")
    g.set_inputs(input_names)
    g.set_outputs(["C"])
    return g


def cpu_layernorm(x_fp16, w_fp16, b_fp16):
    """CPU reference layernorm in float32."""
    x = x_fp16.astype(np.float32)
    w = w_fp16.astype(np.float32)
    b = b_fp16.astype(np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    ln = (x - mean) / np.sqrt(var + 1e-5) * w + b
    return ln.astype(np.float16)


def cpu_matmul(A_fp16, B_fp16, bias_fp16=None):
    """CPU reference matmul in float32."""
    A = A_fp16.astype(np.float32)
    B = B_fp16.astype(np.float32)
    C = A @ B
    if bias_fp16 is not None:
        C = C + bias_fp16.astype(np.float32)
    return C.astype(np.float16)


def compare(name, npu, cpu):
    diff = np.abs(npu.astype(np.float32) - cpu.astype(np.float32))
    print(f"  {name}: max_diff={diff.max():.4f}, mean_diff={diff.mean():.4f}")
    print(f"    NPU range: [{npu.min():.3f}, {npu.max():.3f}]")
    print(f"    CPU range: [{cpu.min():.3f}, {cpu.max():.3f}]")
    if np.isnan(npu).any():
        print(f"    *** NaN in NPU output! ***")
    if np.isinf(npu).any():
        print(f"    *** Inf in NPU output! ***")
    return diff.max()


def main():
    print("Loading weights...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}

    # Get layer 0 encoder attention weights
    prefix = 'encoder.blocks.0'
    W_q = params[f'{prefix}.attn.query.weight'].T.copy()  # [D, D]
    b_q = params[f'{prefix}.attn.query.bias']              # [D]
    W_k = params[f'{prefix}.attn.key.weight'].T.copy()     # [D, D]
    W_v = params[f'{prefix}.attn.value.weight'].T.copy()   # [D, D]
    b_v = params[f'{prefix}.attn.value.bias']              # [D]
    ln_w = params[f'{prefix}.attn_ln.weight']              # [D]
    ln_b = params[f'{prefix}.attn_ln.bias']                # [D]

    print(f"  W_q shape: {W_q.shape}, dtype: {W_q.dtype}")
    print(f"  b_q shape: {b_q.shape}")
    print(f"  ln_w range: [{ln_w.min():.4f}, {ln_w.max():.4f}]")

    # Generate realistic test input (use pos_embed-like values)
    np.random.seed(42)
    x_test = np.random.randn(ENCODER_SEQ, D).astype(np.float16) * 0.5

    device = Device()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 1: Standalone matmul with bias  [1500, 384] @ [384, 384]
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 1: Standalone matmul + bias [1500, 384] @ [384, 384]")
    print("=" * 60)

    model1 = CompiledModel(
        build_matmul_bias_graph(ENCODER_SEQ, D, D),
        weights={'B': W_q.astype(np.float16), 'bias': b_q.astype(np.float16)},
        device=device)
    npu_q = _r(model1(A=x_test)["C"], ENCODER_SEQ, D)
    cpu_q = cpu_matmul(x_test, W_q.astype(np.float16), b_q.astype(np.float16))
    compare("Q (standalone matmul+bias)", npu_q, cpu_q)
    model1.close()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 2: Standalone matmul without bias [1500, 384] @ [384, 384]
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 2: Standalone matmul no bias [1500, 384] @ [384, 384]")
    print("=" * 60)

    model2 = CompiledModel(
        build_matmul_nobias_graph(ENCODER_SEQ, D, D),
        weights={'B': W_k.astype(np.float16)},
        device=device)
    npu_k = _r(model2(A=x_test)["C"], ENCODER_SEQ, D)
    cpu_k = cpu_matmul(x_test, W_k.astype(np.float16))
    compare("K (standalone matmul no bias)", npu_k, cpu_k)
    model2.close()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 3: LN then matmul (separate models)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 3: LN + matmul (SEPARATE models)")
    print("=" * 60)

    from npu.ir.ops import LayerNormOp as _LN
    ln_graph = OpGraph()
    _x = _t("x", (ENCODER_SEQ, D))
    _lw = _t("ln_w", (D,))
    _lb = _t("ln_b", (D,))
    _lo = _t("out", (ENCODER_SEQ, D))
    for t in [_x, _lw, _lb]:
        ln_graph.add_tensor(t)
    ln_graph.add_op(_LN(name="ln", input=_x, output=_lo,
                         normalized_shape=(D,), weight=_lw, bias=_lb))
    ln_graph.set_inputs(["x", "ln_w", "ln_b"])
    ln_graph.set_outputs(["out"])

    ln_model = CompiledModel(ln_graph,
                              weights={'ln_w': ln_w.astype(np.float16),
                                       'ln_b': ln_b.astype(np.float16)},
                              device=device)
    npu_ln = _r(ln_model(x=x_test)["out"], ENCODER_SEQ, D)
    cpu_ln = cpu_layernorm(x_test, ln_w.astype(np.float16), ln_b.astype(np.float16))
    compare("LN output", npu_ln, cpu_ln)
    ln_model.close()

    # Now matmul on the LN output
    model3 = CompiledModel(
        build_matmul_bias_graph(ENCODER_SEQ, D, D),
        weights={'B': W_q.astype(np.float16), 'bias': b_q.astype(np.float16)},
        device=device)
    npu_q_sep = _r(model3(A=npu_ln)["C"], ENCODER_SEQ, D)
    cpu_q_sep = cpu_matmul(cpu_ln, W_q.astype(np.float16), b_q.astype(np.float16))
    compare("Q (separate LN→matmul, NPU LN input)", npu_q_sep, cpu_q_sep)

    # Also test: CPU LN output → NPU matmul
    npu_q_cpu_ln = _r(model3(A=cpu_ln)["C"], ENCODER_SEQ, D)
    compare("Q (CPU LN → NPU matmul)", npu_q_cpu_ln, cpu_q_sep)
    model3.close()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 4: Combined LN+matmul (SINGLE graph)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 4: Combined LN+matmul (SINGLE graph)")
    print("=" * 60)

    model4 = CompiledModel(
        build_ln_plus_matmul_graph(ENCODER_SEQ, D, D, has_bias=True),
        weights={'ln_w': ln_w.astype(np.float16),
                 'ln_b': ln_b.astype(np.float16),
                 'B': W_q.astype(np.float16),
                 'bias': b_q.astype(np.float16)},
        device=device)
    npu_q_comb = _r(model4(x=x_test)["C"], ENCODER_SEQ, D)
    cpu_q_comb = cpu_matmul(cpu_ln, W_q.astype(np.float16), b_q.astype(np.float16))
    compare("Q (combined LN+matmul)", npu_q_comb, cpu_q_comb)
    model4.close()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 5: Full LN+QKV graph (as used in whisper)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 5: Full LN+QKV graph (as used in encoder)")
    print("=" * 60)

    # Import the actual graph builder from whisper runner
    sys.path.insert(0, os.path.dirname(__file__))
    from run_whisper_npu import build_enc_ln_qkv_graph

    model5 = CompiledModel(
        build_enc_ln_qkv_graph(ENCODER_SEQ),
        weights={
            'ln_w': ln_w.astype(np.float16),
            'ln_b': ln_b.astype(np.float16),
            'W_q': W_q.astype(np.float16),
            'W_k': W_k.astype(np.float16),
            'W_v': W_v.astype(np.float16),
            'b_q': b_q.astype(np.float16),
            'b_v': b_v.astype(np.float16),
        },
        device=device)

    qkv = model5(x=x_test)
    npu_q_full = _r(qkv["q"], ENCODER_SEQ, D)
    npu_k_full = _r(qkv["k"], ENCODER_SEQ, D)
    npu_v_full = _r(qkv["v"], ENCODER_SEQ, D)

    cpu_q_full = cpu_matmul(cpu_ln, W_q.astype(np.float16), b_q.astype(np.float16))
    cpu_k_full = cpu_matmul(cpu_ln, W_k.astype(np.float16))
    cpu_v_full = cpu_matmul(cpu_ln, W_v.astype(np.float16), b_v.astype(np.float16))

    compare("Q (full LN+QKV graph)", npu_q_full, cpu_q_full)
    compare("K (full LN+QKV graph)", npu_k_full, cpu_k_full)
    compare("V (full LN+QKV graph)", npu_v_full, cpu_v_full)
    model5.close()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 6: Same but with ACTUAL encoder data (after conv1+conv2+pos)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 6: With actual encoder data (conv output + pos)")
    print("=" * 60)

    # Run the actual encoder up to pos_add to get real x
    from run_whisper_npu import (
        MelSpectrogram, build_conv1_graph, build_conv2_graph,
        build_pos_add_graph, load_audio, MEL_FRAMES, _r as wr_r
    )
    import wave

    audio_path = os.path.join(REF_DIR, "assets", "asknot.wav")
    audio = load_audio(audio_path)
    mel_spec = MelSpectrogram()
    mel = mel_spec(audio)

    # Conv1
    conv1_w = params['encoder.conv1.weight']
    conv1_W = np.concatenate([conv1_w[:, :, i].T for i in range(3)], axis=0).copy()
    conv1_model = CompiledModel(
        build_conv1_graph(),
        weights={'W': conv1_W, 'bias': params['encoder.conv1.bias']},
        device=device)
    N_mel = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate([padded[0:N_mel], padded[1:N_mel+1], padded[2:N_mel+2]],
                               axis=1).astype(np.float16)
    conv1_out = _r(conv1_model(x=conv1_in)["y"], MEL_FRAMES, D)
    print(f"  conv1_out range: [{conv1_out.min():.3f}, {conv1_out.max():.3f}]")
    conv1_model.close()

    # Conv2
    conv2_w = params['encoder.conv2.weight']
    conv2_W = np.concatenate([conv2_w[:, :, i].T for i in range(3)], axis=0).copy()
    conv2_model = CompiledModel(
        build_conv2_graph(),
        weights={'W': conv2_W, 'bias': params['encoder.conv2.bias']},
        device=device)
    padded2 = np.pad(conv1_out, ((1, 1), (0, 0)), mode='constant')
    N2 = conv1_out.shape[0]
    conv2_in = np.concatenate([padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]],
                               axis=1).astype(np.float16)
    conv2_out = _r(conv2_model(x=conv2_in)["y"], ENCODER_SEQ, D)
    print(f"  conv2_out range: [{conv2_out.min():.3f}, {conv2_out.max():.3f}]")
    conv2_model.close()

    # Pos add
    pos = params['encoder.positional_embedding'][:ENCODER_SEQ].astype(np.float16)
    pos_model = CompiledModel(build_pos_add_graph(ENCODER_SEQ),
                               weights={}, device=device)
    real_x = _r(pos_model(x=conv2_out, pos=pos)["out"], ENCODER_SEQ, D)
    print(f"  real_x (after pos) range: [{real_x.min():.3f}, {real_x.max():.3f}]")
    pos_model.close()

    # Now test LN+QKV with the real encoder data
    model6 = CompiledModel(
        build_enc_ln_qkv_graph(ENCODER_SEQ),
        weights={
            'ln_w': ln_w.astype(np.float16),
            'ln_b': ln_b.astype(np.float16),
            'W_q': W_q.astype(np.float16),
            'W_k': W_k.astype(np.float16),
            'W_v': W_v.astype(np.float16),
            'b_q': b_q.astype(np.float16),
            'b_v': b_v.astype(np.float16),
        },
        device=device)
    qkv6 = model6(x=real_x)
    npu_q6 = _r(qkv6["q"], ENCODER_SEQ, D)
    npu_k6 = _r(qkv6["k"], ENCODER_SEQ, D)

    cpu_ln6 = cpu_layernorm(real_x, ln_w.astype(np.float16), ln_b.astype(np.float16))
    cpu_q6 = cpu_matmul(cpu_ln6, W_q.astype(np.float16), b_q.astype(np.float16))
    cpu_k6 = cpu_matmul(cpu_ln6, W_k.astype(np.float16))

    compare("Q (real data, LN+QKV)", npu_q6, cpu_q6)
    compare("K (real data, LN+QKV)", npu_k6, cpu_k6)

    # Check if the Q values that would go into SDPA are too large
    # With scale=0.125, Q*K^T scores:
    q_scaled = npu_q6.reshape(ENCODER_SEQ, N_HEADS, HEAD_DIM).astype(np.float32) * 0.125
    k_reshaped = npu_k6.reshape(ENCODER_SEQ, N_HEADS, HEAD_DIM).astype(np.float32)
    # For head 0, compute attention scores
    attn_scores_h0 = q_scaled[:, 0, :] @ k_reshaped[:, 0, :].T  # [1500, 1500]
    print(f"\n  Attention scores (head 0, NPU Q/K):")
    print(f"    range: [{attn_scores_h0.min():.2f}, {attn_scores_h0.max():.2f}]")
    print(f"    max absolute: {np.abs(attn_scores_h0).max():.2f}")
    # exp LUT can handle x <= 2.08 (scale=4096, max entry 0x7FFF)
    # After subtracting row max, all entries should be <= 0
    row_max = attn_scores_h0.max(axis=-1, keepdims=True)
    shifted = attn_scores_h0 - row_max
    print(f"    After row-max shift: [{shifted.min():.2f}, {shifted.max():.2f}]")
    # exp(shifted) where shifted is always <= 0, so exp ∈ (0, 1]
    # The issue is if shifted.min() is very negative, exp() → 0 which is fine
    # The real concern is if row_max is too large for the NPU exp LUT

    model6.close()

    # ═══════════════════════════════════════════════════════════════════════
    # Test 7: Smaller M to see if error scales with sequence length
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Test 7: Error vs sequence length")
    print("=" * 60)

    for M in [64, 256, 512, 1024, 1500]:
        model_m = CompiledModel(
            build_matmul_bias_graph(M, D, D),
            weights={'B': W_q.astype(np.float16),
                     'bias': b_q.astype(np.float16)},
            device=device)
        x_m = x_test[:M]
        npu_m = _r(model_m(A=x_m)["C"], M, D)
        cpu_m = cpu_matmul(x_m, W_q.astype(np.float16), b_q.astype(np.float16))
        d = np.abs(npu_m.astype(np.float32) - cpu_m.astype(np.float32))
        print(f"  M={M:5d}: max_diff={d.max():.4f}, mean_diff={d.mean():.4f}, "
              f"NPU range=[{npu_m.min():.2f},{npu_m.max():.2f}]")
        model_m.close()

    device.close()
    print("\nDone!")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
