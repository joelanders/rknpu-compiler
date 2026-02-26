#!/usr/bin/env python3
"""Debug Whisper encoder: compare NPU vs CPU layer by layer."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, DEFAULT_AUDIO,
    _cpu_ln, _cpu_mm, _cpu_gelu, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, MLP_DIM, N_AUDIO_LAYER, N_MELS,
    MEL_FRAMES, ENCODER_SEQ, SCALE,
)


def main():
    print("=== Whisper Encoder Debug ===\n")

    # Load audio and mel
    audio = load_audio(DEFAULT_AUDIO)
    mel_spec = MelSpectrogram()
    mel = mel_spec(audio)
    print(f"Mel: {mel.shape}, range=[{mel.min():.2f}, {mel.max():.2f}]")

    # Build model
    model = WhisperNPU()
    p = model.params

    # ── Conv1 ──
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)

    # NPU conv1
    out = model._conv1.run(A=conv1_in)
    npu_conv1 = _r(out['out'], MEL_FRAMES, D)
    # CPU conv1
    cpu_conv1 = _cpu_gelu(_cpu_mm(conv1_in, model.conv1_W, model.conv1_bias))
    diff = np.abs(npu_conv1.astype(np.float32) - cpu_conv1.astype(np.float32))
    print(f"\nConv1: max_diff={diff.max():.4f} mean={diff.mean():.6f}")
    print(f"  npu range: [{npu_conv1.min():.3f}, {npu_conv1.max():.3f}]")

    # ── Conv2 ──
    padded2 = np.pad(npu_conv1, ((1, 1), (0, 0)), mode='constant')
    N2 = npu_conv1.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)

    out = model._conv2.run(A=conv2_in)
    npu_conv2 = _r(out['out'], ENCODER_SEQ, D)
    cpu_conv2 = _cpu_gelu(_cpu_mm(conv2_in, model.conv2_W, model.conv2_bias))
    diff = np.abs(npu_conv2.astype(np.float32) - cpu_conv2.astype(np.float32))
    print(f"\nConv2: max_diff={diff.max():.4f} mean={diff.mean():.6f}")
    print(f"  npu range: [{npu_conv2.min():.3f}, {npu_conv2.max():.3f}]")

    # ── Pos embed add ──
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x_npu = model._npu_add(model._enc_add, npu_conv2, pos, ENCODER_SEQ, D)
    x_cpu = (npu_conv2.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
    diff = np.abs(x_npu.astype(np.float32) - x_cpu.astype(np.float32))
    print(f"\nPos add: max_diff={diff.max():.4f}")

    # ── Encoder layers ──
    x_npu_cur = x_npu.copy()
    x_cpu_cur = x_npu.copy()  # Start CPU from same point for fair comparison

    for i in range(N_AUDIO_LAYER):
        w = model._enc_weights[i]

        # --- Attention sub-block ---
        # NPU path
        ln_npu = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x_npu_cur, ENCODER_SEQ, D)
        q_npu = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln_npu, ENCODER_SEQ, D)
        k_npu = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln_npu, ENCODER_SEQ, D)
        v_npu = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln_npu, ENCODER_SEQ, D)

        # CPU reference Q/K/V from same LN output
        q_cpu = _cpu_mm(ln_npu, w['W_q'], w['b_q'])
        k_cpu = _cpu_mm(ln_npu, w['W_k'])
        v_cpu = _cpu_mm(ln_npu, w['W_v'], w['b_v'])

        qdiff = np.abs(q_npu.astype(np.float32) - q_cpu.astype(np.float32)).max()
        kdiff = np.abs(k_npu.astype(np.float32) - k_cpu.astype(np.float32)).max()
        vdiff = np.abs(v_npu.astype(np.float32) - v_cpu.astype(np.float32)).max()
        print(f"\nLayer {i} QKV: q_diff={qdiff:.4f} k_diff={kdiff:.4f} v_diff={vdiff:.4f}")
        print(f"  q range: [{q_npu.min():.2f}, {q_npu.max():.2f}]")
        print(f"  k range: [{k_npu.min():.2f}, {k_npu.max():.2f}]")

        # SDPA comparison: NPU vs CPU
        attn_npu = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q_npu, k_npu, v_npu)
        attn_cpu = _cpu_sdpa(q_npu, k_npu, v_npu)  # CPU using same inputs
        sdpa_diff = np.abs(attn_npu.astype(np.float32) - attn_cpu.astype(np.float32))
        print(f"  SDPA: max_diff={sdpa_diff.max():.4f} mean={sdpa_diff.mean():.6f}")

        # O proj + residual
        o_npu = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_npu, ENCODER_SEQ, D)
        x_npu_cur = model._npu_add(model._enc_add, o_npu, x_npu_cur, ENCODER_SEQ, D)

        # CPU version using NPU SDPA output (to track just SDPA error)
        o_cpu = _cpu_mm(attn_cpu, w['W_o'], w['b_o'])
        x_cpu_cur = (o_cpu.astype(np.float32) + x_cpu_cur.astype(np.float32)).astype(np.float16)

        attn_err = np.abs(x_npu_cur.astype(np.float32) - x_cpu_cur.astype(np.float32))
        print(f"  After attn+res: max_diff={attn_err.max():.4f}")

        # --- MLP sub-block (with per-op comparison) ---
        mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x_npu_cur, ENCODER_SEQ, D)
        fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
        gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
        fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)
        x_npu_cur = model._npu_add(model._enc_add, fc2, x_npu_cur, ENCODER_SEQ, D)

        # CPU MLP using same LN input (per-op comparison)
        fc1_cpu = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
        fc1_diff = np.abs(fc1.astype(np.float32) - fc1_cpu.astype(np.float32))
        print(f"  FC1: max_diff={fc1_diff.max():.4f} range=[{fc1.min():.2f}, {fc1.max():.2f}]")

        gelu_cpu = _cpu_gelu(fc1_cpu)
        # Compare NPU GELU vs CPU GELU on same NPU FC1 input
        gelu_cpu_from_npu = _cpu_gelu(fc1)
        gelu_diff = np.abs(gelu_out.astype(np.float32) - gelu_cpu_from_npu.astype(np.float32))
        print(f"  GELU: max_diff={gelu_diff.max():.4f} range=[{gelu_out.min():.2f}, {gelu_out.max():.2f}]")

        fc2_cpu = _cpu_mm(gelu_cpu, w['W_fc2'], w['b_fc2'])
        # Compare NPU FC2 vs CPU FC2 on same NPU GELU input
        fc2_cpu_from_npu = _cpu_mm(gelu_out, w['W_fc2'], w['b_fc2'])
        fc2_diff = np.abs(fc2.astype(np.float32) - fc2_cpu_from_npu.astype(np.float32))
        print(f"  FC2: max_diff={fc2_diff.max():.4f} range=[{fc2.min():.2f}, {fc2.max():.2f}]")

        x_cpu_cur = (fc2_cpu.astype(np.float32) + x_cpu_cur.astype(np.float32)).astype(np.float16)

        mlp_err = np.abs(x_npu_cur.astype(np.float32) - x_cpu_cur.astype(np.float32))
        print(f"  After MLP+res: max_diff={mlp_err.max():.4f}")
        print(f"  x range: [{x_npu_cur.min():.2f}, {x_npu_cur.max():.2f}]")

    # Final LN
    enc_out_npu = model._npu_ln(model._enc_ln, 'enc_final_ln', x_npu_cur, ENCODER_SEQ, D)
    enc_out_cpu = _cpu_ln(x_cpu_cur, model.enc_final_ln_w, model.enc_final_ln_b)
    final_diff = np.abs(enc_out_npu.astype(np.float32) - enc_out_cpu.astype(np.float32))
    print(f"\nFinal encoder output: max_diff={final_diff.max():.4f} mean={final_diff.mean():.6f}")
    print(f"  npu range: [{enc_out_npu.min():.3f}, {enc_out_npu.max():.3f}]")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
