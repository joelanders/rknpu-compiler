#!/usr/bin/env python3
"""Trace SDPA pipeline step by step: identify which step introduces most error.

Uses Layer 0 Q/K/V from encoder and compares NPU vs CPU at each SDPA step.
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    SCALE, DEFAULT_AUDIO, N_MELS, MEL_FRAMES, N_AUDIO_LAYER
)


def maxdiff(a, b):
    return np.max(np.abs(a.astype(np.float32) - b.astype(np.float32)))


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    # Get Layer 0 Q, K, V from NPU
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)
    out = model._conv1.run(A=conv1_in)
    x = _r(out['out'], MEL_FRAMES, D)
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    x = _r(out['out'], ENCODER_SEQ, D)
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x = model._npu_add(model._enc_add, x, pos, ENCODER_SEQ, D)

    w = model._enc_weights[0]
    ln = model._npu_ln(model._enc_ln, ('enc_attn_ln', 0), x, ENCODER_SEQ, D)
    q = model._npu_mm(model._enc_mm_bias, ('enc_q', 0), ln, ENCODER_SEQ, D)
    k = model._npu_mm(model._enc_mm_nobias, ('enc_k', 0), ln, ENCODER_SEQ, D)
    v = model._npu_mm(model._enc_mm_bias, ('enc_v', 0), ln, ENCODER_SEQ, D)

    S = ENCODER_SEQ
    S_k = ENCODER_SEQ
    print(f"Q shape: {q.shape}, K shape: {k.shape}, V shape: {v.shape}")
    print(f"Q range: [{q.min():.3f}, {q.max():.3f}]")

    # CPU SDPA decomposition (reference)
    q3 = q.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    k3 = k.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    v3 = v.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    # [N_HEADS, S, S_k]
    scores_cpu = q3 @ k3.transpose(0, 2, 1) * SCALE

    # Per-head analysis
    for h in range(N_HEADS):
        sc = scores_cpu[h]  # [S, S_k]
        max_per_row = sc.max(axis=-1, keepdims=True)
        shifted = sc - max_per_row
        exp_scores = np.exp(shifted)
        row_sums = exp_scores.sum(axis=-1)

        # Softmax
        probs = exp_scores / row_sums[:, None]

        # AV
        attn_out = probs @ v3[h]  # [S, HEAD_DIM]

        # Check various statistics
        print(f"\n=== Head {h} ===")
        print(f"  Scores range: [{sc.min():.3f}, {sc.max():.3f}]")
        print(f"  Shifted range: [{shifted.min():.3f}, {shifted.max():.3f}]")
        print(f"  Row sums: min={row_sums.min():.3f} max={row_sums.max():.3f} "
              f"mean={row_sums.mean():.3f}")
        print(f"  Attn out range: [{attn_out.min():.3f}, {attn_out.max():.3f}]")

        # Compute how much error the exp LUT would introduce
        # LUT: exp output = round(exp(x) * 4096) / 4096  (int16 quantized)
        exp_lut = np.round(np.clip(np.exp(shifted) * 4096, 0, 32767)) / 4096
        exp_diff = np.abs(exp_lut - np.exp(shifted))
        print(f"  Exp LUT max error (per element): {exp_diff.max():.6f}")
        print(f"  Exp LUT mean error: {exp_diff.mean():.6f}")

        # Row sums from LUT exp
        row_sums_lut = exp_lut.sum(axis=-1)
        rowsum_diff = np.abs(row_sums_lut - row_sums)
        print(f"  Row sum diff (LUT vs exact): max={rowsum_diff.max():.4f} "
              f"mean={rowsum_diff.mean():.4f}")

        # Reciprocal error (domain=512, 513 entries, scale=4096)
        domain = 512.0
        scale = 4096.0
        for rs_val in [1.0, 1.5, 2.0, 5.0, 10.0, 50.0, 100.0, 200.0]:
            if rs_val > row_sums.max():
                break
            # LUT index (approximate)
            idx_float = rs_val / domain * 256  # LE table: 257 entries for [0, domain/2]
            idx_lo = int(idx_float)
            frac = idx_float - idx_lo
            # LUT values
            x_lo = idx_lo * domain / 256
            x_hi = (idx_lo + 1) * domain / 256
            f_lo = min(scale / max(x_lo, 1e-10), 32767)
            f_hi = min(scale / max(x_hi, 1e-10), 32767)
            # Round to int16
            f_lo = round(f_lo)
            f_hi = round(f_hi)
            # Interpolate
            interp = f_lo + frac * (f_hi - f_lo)
            actual = scale / rs_val
            err = abs(interp - actual) / actual * 100
            if rs_val == 1.0 or rs_val == 50.0:
                print(f"  Recip({rs_val:.1f}): LUT={interp:.1f}, actual={actual:.1f}, err={err:.1f}%")

    # Now run NPU SDPA and compare final output
    print("\n\n=== NPU SDPA vs CPU SDPA ===")
    sdpa_npu = model._npu_sdpa(S, S_k, q, k, v)
    sdpa_cpu = _cpu_sdpa(q, k, v)
    print(f"  Max diff: {maxdiff(sdpa_npu, sdpa_cpu):.4f}")
    print(f"  Mean diff: {np.abs(sdpa_npu.astype(np.float32) - sdpa_cpu.astype(np.float32)).mean():.4f}")
    print(f"  NPU range: [{sdpa_npu.min():.3f}, {sdpa_npu.max():.3f}]")
    print(f"  CPU range: [{sdpa_cpu.min():.3f}, {sdpa_cpu.max():.3f}]")

    # Per-head error
    sdpa_npu_heads = sdpa_npu.reshape(S, N_HEADS, HEAD_DIM)
    sdpa_cpu_heads = sdpa_cpu.reshape(S, N_HEADS, HEAD_DIM)
    for h in range(N_HEADS):
        diff = np.abs(sdpa_npu_heads[:, h].astype(np.float32) -
                      sdpa_cpu_heads[:, h].astype(np.float32))
        print(f"  Head {h}: max_diff={diff.max():.4f} mean_diff={diff.mean():.4f}")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
