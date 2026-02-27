#!/usr/bin/env python3
"""Check actual softmax row sum distributions for encoder SDPA."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_sdpa,
    D, N_HEADS, HEAD_DIM, ENCODER_SEQ, SCALE, DEFAULT_AUDIO, N_AUDIO_LAYER
)


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()
    enc = model.encode(mel)

    # Re-run encoder on CPU to get per-layer Q, K for row sum analysis
    # Use NPU for projections (since that's what we care about)
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    from tests.hardware.run_whisper_npu import _r, MEL_FRAMES, _cpu_gelu
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)
    out = model._conv1.run(A=conv1_in)
    x = _r(out['out'], MEL_FRAMES, D)

    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    x = _r(out['out'], ENCODER_SEQ, D)

    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x = model._npu_add(model._enc_add, x, pos, ENCODER_SEQ, D)

    for i in range(N_AUDIO_LAYER):
        w = model._enc_weights[i]
        ln = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x, ENCODER_SEQ, D)
        q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln, ENCODER_SEQ, D)
        k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln, ENCODER_SEQ, D)
        v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln, ENCODER_SEQ, D)

        # Compute attention scores and row sums
        S = ENCODER_SEQ
        S_k = ENCODER_SEQ
        q3 = q.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
        k3 = k.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
        scores = q3 @ k3.transpose(0, 2, 1) * SCALE  # [6, 1500, 1500]
        scores_max = scores.max(axis=-1, keepdims=True)  # [6, 1500, 1]
        scores -= scores_max
        exp_scores = np.exp(scores)
        row_sums = exp_scores.sum(axis=-1)  # [6, 1500]

        print(f"\n=== Layer {i} Row Sum Statistics ===")
        print(f"  Min:    {row_sums.min():.3f}")
        print(f"  Max:    {row_sums.max():.3f}")
        print(f"  Mean:   {row_sums.mean():.3f}")
        print(f"  Median: {np.median(row_sums):.3f}")
        print(f"  P90:    {np.percentile(row_sums, 90):.3f}")
        print(f"  P95:    {np.percentile(row_sums, 95):.3f}")
        print(f"  P99:    {np.percentile(row_sums, 99):.3f}")
        print(f"  P99.9:  {np.percentile(row_sums, 99.9):.3f}")
        print(f"  > 64:   {(row_sums > 64).sum()} / {row_sums.size} ({100*(row_sums>64).sum()/row_sums.size:.1f}%)")
        print(f"  > 128:  {(row_sums > 128).sum()} / {row_sums.size} ({100*(row_sums>128).sum()/row_sums.size:.1f}%)")
        print(f"  > 256:  {(row_sums > 256).sum()} / {row_sums.size} ({100*(row_sums>256).sum()/row_sums.size:.1f}%)")

        # Per-head breakdown
        for h in range(N_HEADS):
            rs = row_sums[h]
            print(f"  Head {h}: min={rs.min():.2f} max={rs.max():.2f} "
                  f"mean={rs.mean():.2f} >64:{(rs>64).sum()}")

        # Run SDPA on NPU
        attn_out = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q, k, v)
        o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, o, x, ENCODER_SEQ, D)

        # MLP
        mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x, ENCODER_SEQ, D)
        fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, 1536)
        gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, 1536)
        fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, fc2, x, ENCODER_SEQ, D)

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
