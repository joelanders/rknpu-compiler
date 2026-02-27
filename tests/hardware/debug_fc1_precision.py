#!/usr/bin/env python3
"""Test FC1 matmul precision: same input to NPU vs CPU for each layer.

This isolates NPU matmul precision from accumulated input error.
"""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ,
    N_AUDIO_LAYER, SCALE, DEFAULT_AUDIO
)


def maxdiff(a, b):
    return float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))

def meandiff(a, b):
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    # Run CPU encoder to get layer inputs
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)
    x = _cpu_mm(conv1_in, model.conv1_W, model.conv1_bias)
    x = _cpu_gelu(x)
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    x = _cpu_mm(conv2_in, model.conv2_W, model.conv2_bias)
    x = _cpu_gelu(x)
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x = (x.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)

    for layer in range(N_AUDIO_LAYER):
        w = model._enc_weights[layer]
        ln = _cpu_ln(x, w['ln_w'], w['ln_b'])
        q = _cpu_mm(ln, w['W_q'], w['b_q'])
        k = _cpu_mm(ln, w['W_k'])
        v = _cpu_mm(ln, w['W_v'], w['b_v'])
        attn = _cpu_sdpa(q, k, v)
        o = _cpu_mm(attn, w['W_o'], w['b_o'])
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

        mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])

        # === KEY TEST: Same input (mlp_ln) to both NPU and CPU FC1 ===
        fc1_cpu = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
        fc1_npu = model._npu_mm(model._enc_fc1, ('enc_fc1', layer), mlp_ln, ENCODER_SEQ, MLP_DIM)

        print(f"L{layer} FC1 (same input):")
        print(f"  NPU vs CPU: max_diff={maxdiff(fc1_npu, fc1_cpu):.4f} "
              f"mean={meandiff(fc1_npu, fc1_cpu):.4f}")
        print(f"  CPU range: [{fc1_cpu.min():.3f}, {fc1_cpu.max():.3f}]")
        print(f"  NPU range: [{fc1_npu.min():.3f}, {fc1_npu.max():.3f}]")

        # Check weight magnitudes
        w_max = np.abs(w['W_fc1'].astype(np.float32)).max()
        b_max = np.abs(w['b_fc1'].astype(np.float32)).max()
        print(f"  W_fc1 max: {w_max:.4f}, b_fc1 max: {b_max:.4f}")

        # Also test GELU on same input
        gelu_cpu = _cpu_gelu(fc1_cpu)
        gelu_npu = model._npu_gelu(model._enc_gelu, fc1_cpu, ENCODER_SEQ, MLP_DIM)  # Note: using CPU fc1 output
        print(f"  GELU (same input): max_diff={maxdiff(gelu_npu, gelu_cpu):.4f} "
              f"mean={meandiff(gelu_npu, gelu_cpu):.4f}")
        print(f"  GELU CPU range: [{gelu_cpu.min():.3f}, {gelu_cpu.max():.3f}]")

        gelu = _cpu_gelu(fc1_cpu)
        fc2 = _cpu_mm(gelu, w['W_fc2'], w['b_fc2'])
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
