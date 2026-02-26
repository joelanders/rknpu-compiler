#!/usr/bin/env python3
"""CPU reference encoder vs NPU — find where accuracy diverges."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")

D = 384
N_HEADS = 6
HEAD_DIM = 64
MLP_DIM = 1536
N_MELS = 80
MEL_FRAMES = 3000
ENCODER_SEQ = 1500
N_AUDIO_LAYER = 4
SCALE = 1.0 / np.sqrt(64.0)


def cpu_ln(x, w, b):
    x32 = x.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = x32.var(axis=-1, keepdims=True)
    out = (x32 - mean) / np.sqrt(var + 1e-5) * w.astype(np.float32) + b.astype(np.float32)
    return out.astype(np.float16)


def cpu_matmul(A, B, bias=None):
    C = A.astype(np.float32) @ B.astype(np.float32)
    if bias is not None:
        C = C + bias.astype(np.float32)
    return C.astype(np.float16)


def cpu_gelu(x):
    x32 = x.astype(np.float32)
    return (x32 * (1.0 / (1.0 + np.exp(-1.702 * x32)))).astype(np.float16)


def cpu_softmax(x, axis=-1):
    x32 = x.astype(np.float32)
    m = x32.max(axis=axis, keepdims=True)
    e = np.exp(x32 - m)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float16)


def cpu_sdpa(q, k, v):
    """q: [1500, 384], k: [1500, 384], v: [1500, 384]"""
    B = 1
    S = q.shape[0]
    q3 = q.reshape(B, S, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.float32)
    k3 = k.reshape(B, S, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.float32)
    v3 = v.reshape(B, S, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.float32)
    scores = q3 @ k3.transpose(0, 1, 3, 2) * SCALE
    attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = attn / attn.sum(axis=-1, keepdims=True)
    out = attn @ v3
    return out.transpose(0, 2, 1, 3).reshape(S, D).astype(np.float16)


def compare(name, a, b, detail=False):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    print(f"  {name}:")
    print(f"    max_diff={diff.max():.4f}, mean_diff={diff.mean():.4f}")
    print(f"    NPU: [{a.min():.4f}, {a.max():.4f}], CPU: [{b.min():.4f}, {b.max():.4f}]")
    if detail:
        # Find worst row
        row_diffs = diff.max(axis=-1)
        worst_row = row_diffs.argmax()
        print(f"    Worst row: {worst_row}, row_max_diff={row_diffs[worst_row]:.4f}")


def main():
    print("Loading weights...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}

    # ── Run NPU encoder ──
    from run_whisper_npu import (
        WhisperNPU, MelSpectrogram, load_audio, _r,
    )

    audio = load_audio(AUDIO_PATH)
    mel_spec = MelSpectrogram()
    mel = mel_spec(audio)

    print("Building NPU model...")
    model = WhisperNPU()

    # ── Run CPU encoder step by step and compare ──
    print("\n" + "=" * 60)
    print("Conv1: CPU vs NPU")
    print("=" * 60)

    # Conv1 CPU
    conv1_w = params['encoder.conv1.weight']  # [384, 80, 3]
    conv1_W = np.concatenate([conv1_w[:, :, i].T for i in range(3)], axis=0).copy()
    conv1_bias = params['encoder.conv1.bias']

    N_mel = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate([padded[0:N_mel], padded[1:N_mel+1], padded[2:N_mel+2]],
                               axis=1).astype(np.float16)

    cpu_conv1 = cpu_gelu(cpu_matmul(conv1_in, conv1_W.astype(np.float16),
                                     conv1_bias.astype(np.float16)))

    npu_conv1 = _r(model.conv1_model(x=conv1_in)["y"], MEL_FRAMES, D)
    compare("conv1_out", npu_conv1, cpu_conv1)

    # Conv2 CPU
    print("\n" + "=" * 60)
    print("Conv2: CPU vs NPU")
    print("=" * 60)

    conv2_w = params['encoder.conv2.weight']
    conv2_W = np.concatenate([conv2_w[:, :, i].T for i in range(3)], axis=0).copy()
    conv2_bias = params['encoder.conv2.bias']

    # Use NPU conv1 output for conv2 input (to track error propagation)
    padded2 = np.pad(npu_conv1, ((1, 1), (0, 0)), mode='constant')
    N2 = npu_conv1.shape[0]
    conv2_in = np.concatenate([padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]],
                               axis=1).astype(np.float16)

    cpu_conv2 = cpu_gelu(cpu_matmul(conv2_in, conv2_W.astype(np.float16),
                                     conv2_bias.astype(np.float16)))
    npu_conv2 = _r(model.conv2_model(x=conv2_in)["y"], ENCODER_SEQ, D)
    compare("conv2_out", npu_conv2, cpu_conv2)

    # Pos add
    print("\n" + "=" * 60)
    print("Pos add: CPU vs NPU")
    print("=" * 60)
    pos = params['encoder.positional_embedding'][:ENCODER_SEQ].astype(np.float16)
    cpu_x = (npu_conv2.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
    npu_x = _r(model.pos_add_model(x=npu_conv2, pos=pos)["out"], ENCODER_SEQ, D)
    compare("pos_add", npu_x, cpu_x)

    # Encoder layers
    cpu_enc_x = cpu_x.copy()
    npu_enc_x = npu_x.copy()

    for layer_i in range(N_AUDIO_LAYER):
        prefix = f'encoder.blocks.{layer_i}'
        print(f"\n{'=' * 60}")
        print(f"Encoder Layer {layer_i}")
        print(f"{'=' * 60}")

        ln_w = params[f'{prefix}.attn_ln.weight'].astype(np.float16)
        ln_b = params[f'{prefix}.attn_ln.bias'].astype(np.float16)
        W_q = params[f'{prefix}.attn.query.weight'].T.copy().astype(np.float16)
        W_k = params[f'{prefix}.attn.key.weight'].T.copy().astype(np.float16)
        W_v = params[f'{prefix}.attn.value.weight'].T.copy().astype(np.float16)
        b_q = params[f'{prefix}.attn.query.bias'].astype(np.float16)
        b_v = params[f'{prefix}.attn.value.bias'].astype(np.float16)
        W_o = params[f'{prefix}.attn.out.weight'].T.copy().astype(np.float16)
        b_o = params[f'{prefix}.attn.out.bias'].astype(np.float16)

        # CPU LN + QKV
        cpu_ln_out = cpu_ln(cpu_enc_x, ln_w, ln_b)
        cpu_q = cpu_matmul(cpu_ln_out, W_q, b_q)
        cpu_k = cpu_matmul(cpu_ln_out, W_k)
        cpu_v = cpu_matmul(cpu_ln_out, W_v, b_v)

        # NPU LN + QKV
        model.enc_ln_qkv_model.restore_weight_region(
            model._enc_ln_qkv_snaps[layer_i])
        npu_qkv = model.enc_ln_qkv_model(x=npu_enc_x)
        npu_q = _r(npu_qkv["q"], ENCODER_SEQ, D)
        npu_k = _r(npu_qkv["k"], ENCODER_SEQ, D)
        npu_v = _r(npu_qkv["v"], ENCODER_SEQ, D)

        compare(f"L{layer_i} LN out", cpu_ln(npu_enc_x, ln_w, ln_b), cpu_ln_out)
        compare(f"L{layer_i} Q", npu_q, cpu_q, detail=True)
        compare(f"L{layer_i} K", npu_k, cpu_k, detail=True)
        compare(f"L{layer_i} V", npu_v, cpu_v, detail=True)

        # SDPA
        cpu_attn = cpu_sdpa(cpu_q, cpu_k, cpu_v)

        model.enc_sdpa_model.write_input("q", npu_q.reshape(1, ENCODER_SEQ, D))
        model.enc_sdpa_model.write_input("k", npu_k.reshape(1, ENCODER_SEQ, D))
        model.enc_sdpa_model.write_input("v", npu_v.reshape(1, ENCODER_SEQ, D))
        model.enc_sdpa_model.execute()
        npu_attn = _r(model.enc_sdpa_model.read_output("out"), ENCODER_SEQ, D)

        compare(f"L{layer_i} SDPA out", npu_attn, cpu_attn, detail=True)

        # O proj + residual
        cpu_o = cpu_matmul(cpu_attn, W_o, b_o)
        cpu_enc_x_new = (cpu_enc_x.astype(np.float32) + cpu_o.astype(np.float32)).astype(np.float16)

        model.enc_o_res_model.restore_weight_region(
            model._enc_o_res_snaps[layer_i])
        npu_enc_x_new = _r(model.enc_o_res_model(
            attn_out=npu_attn, x_res=npu_enc_x)["out"], ENCODER_SEQ, D)

        compare(f"L{layer_i} O+res", npu_enc_x_new, cpu_enc_x_new, detail=True)

        # MLP
        mlp_ln_w = params[f'{prefix}.mlp_ln.weight'].astype(np.float16)
        mlp_ln_b = params[f'{prefix}.mlp_ln.bias'].astype(np.float16)
        W_fc1 = params[f'{prefix}.mlp.0.weight'].T.copy().astype(np.float16)
        b_fc1 = params[f'{prefix}.mlp.0.bias'].astype(np.float16)
        W_fc2 = params[f'{prefix}.mlp.2.weight'].T.copy().astype(np.float16)
        b_fc2 = params[f'{prefix}.mlp.2.bias'].astype(np.float16)

        cpu_mlp_ln = cpu_ln(cpu_enc_x_new, mlp_ln_w, mlp_ln_b)
        cpu_fc1 = cpu_matmul(cpu_mlp_ln, W_fc1, b_fc1)
        cpu_gelu_out = cpu_gelu(cpu_fc1)
        cpu_fc2 = cpu_matmul(cpu_gelu_out, W_fc2, b_fc2)
        cpu_enc_x = (cpu_enc_x_new.astype(np.float32) + cpu_fc2.astype(np.float32)).astype(np.float16)

        model.enc_mlp_model.restore_weight_region(model._enc_mlp_snaps[layer_i])
        npu_enc_x = _r(model.enc_mlp_model(
            x=npu_enc_x_new, x_res=npu_enc_x_new)["out"], ENCODER_SEQ, D)

        compare(f"L{layer_i} MLP out", npu_enc_x, cpu_enc_x, detail=True)

    # Final LN
    print(f"\n{'=' * 60}")
    print(f"Final LN")
    print(f"{'=' * 60}")
    final_ln_w = params['encoder.ln_post.weight'].astype(np.float16)
    final_ln_b = params['encoder.ln_post.bias'].astype(np.float16)
    cpu_final = cpu_ln(cpu_enc_x, final_ln_w, final_ln_b)
    npu_final = _r(model.enc_final_ln_model(x=npu_enc_x)["out"], ENCODER_SEQ, D)
    compare("Final LN", npu_final, cpu_final, detail=True)

    # Now test: use CPU encoder output for decoder
    print(f"\n{'=' * 60}")
    print("Test: CPU encoder output through NPU decoder")
    print(f"{'=' * 60}")

    # Use CPU encoder output for cross K/V
    print("\nCross K/V with CPU encoder output:")
    for i in range(4):
        prefix = f'decoder.blocks.{i}'
        W_ck = params[f'{prefix}.cross_attn.key.weight'].T.copy().astype(np.float16)
        cpu_ck = cpu_matmul(cpu_final, W_ck)
        W_cv = params[f'{prefix}.cross_attn.value.weight'].T.copy().astype(np.float16)
        b_cv = params[f'{prefix}.cross_attn.value.bias'].astype(np.float16)
        cpu_cv = cpu_matmul(cpu_final, W_cv, b_cv)
        print(f"  CPU layer {i} cross_k: [{cpu_ck.min():.3f}, {cpu_ck.max():.3f}]")
        print(f"  CPU layer {i} cross_v: [{cpu_cv.min():.3f}, {cpu_cv.max():.3f}]")

    model.close()
    print("\nDone!")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
