#!/usr/bin/env python3
"""Compare NPU encoder output vs CPU reference to find where divergence occurs."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio,
    _cpu_ln, _cpu_mm, _cpu_gelu, _cpu_sdpa, _r,
    D, ENCODER_SEQ, N_AUDIO_LAYER
)

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")


def compare(name, a, b):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    print(f"  {name}: max={diff.max():.4f} mean={diff.mean():.6f} "
          f"a_range=[{a.min():.4f},{a.max():.4f}]")


def main():
    audio = load_audio(AUDIO_PATH)
    mel = MelSpectrogram()(audio)

    print("Building NPU model...")
    npu = WhisperNPU()

    # Run encoder step by step, comparing with CPU at each stage
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)

    # Conv1: NPU vs CPU
    npu_out = npu._conv1.run(A=conv1_in)
    npu_conv1 = _r(npu_out['out'], 3000, D)
    cpu_conv1 = _cpu_gelu(_cpu_mm(conv1_in, npu.conv1_W, npu.conv1_bias))
    compare("Conv1", npu_conv1, cpu_conv1)

    # Conv2
    x = npu_conv1  # Use NPU output for chain
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    npu_out = npu._conv2.run(A=conv2_in)
    npu_conv2 = _r(npu_out['out'], ENCODER_SEQ, D)

    cpu_x = cpu_conv1
    padded2_cpu = np.pad(cpu_x, ((1, 1), (0, 0)), mode='constant')
    conv2_in_cpu = np.concatenate(
        [padded2_cpu[0:N2:2], padded2_cpu[1:N2+1:2], padded2_cpu[2:N2+2:2]], axis=1
    ).astype(np.float16)
    cpu_conv2 = _cpu_gelu(_cpu_mm(conv2_in_cpu, npu.conv2_W, npu.conv2_bias))
    compare("Conv2", npu_conv2, cpu_conv2)

    # Pos add
    pos = npu.enc_pos_embed[:ENCODER_SEQ]
    npu_x = npu._npu_add(npu._enc_add, npu_conv2, pos, ENCODER_SEQ, D)
    cpu_x = (cpu_conv2.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
    compare("After pos add", npu_x, cpu_x)

    # Encoder layers
    for i in range(N_AUDIO_LAYER):
        w = npu._enc_weights[i]
        print(f"\nEncoder layer {i}:")

        # LN
        npu_ln = npu._npu_ln(npu._enc_ln, ('enc_attn_ln', i), npu_x, ENCODER_SEQ, D)
        cpu_ln = _cpu_ln(cpu_x, w['ln_w'], w['ln_b'])
        compare("  LN", npu_ln, cpu_ln)

        # Q, K, V
        npu_q = npu._npu_mm(npu._enc_mm_bias, ('enc_q', i), npu_ln, ENCODER_SEQ, D)
        cpu_q = _cpu_mm(cpu_ln, w['W_q'], w['b_q'])
        compare("  Q", npu_q, cpu_q)

        npu_k = npu._npu_mm(npu._enc_mm_nobias, ('enc_k', i), npu_ln, ENCODER_SEQ, D)
        cpu_k = _cpu_mm(cpu_ln, w['W_k'])
        compare("  K", npu_k, cpu_k)

        npu_v = npu._npu_mm(npu._enc_mm_bias, ('enc_v', i), npu_ln, ENCODER_SEQ, D)
        cpu_v = _cpu_mm(cpu_ln, w['W_v'], w['b_v'])
        compare("  V", npu_v, cpu_v)

        # SDPA
        npu_attn = npu._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, npu_q, npu_k, npu_v)
        cpu_attn = _cpu_sdpa(cpu_q, cpu_k, cpu_v)
        compare("  SDPA", npu_attn, cpu_attn)

        # O proj + residual
        npu_o = npu._npu_mm(npu._enc_mm_bias, ('enc_o', i), npu_attn, ENCODER_SEQ, D)
        cpu_o = _cpu_mm(cpu_attn, w['W_o'], w['b_o'])
        npu_x = npu._npu_add(npu._enc_add, npu_o, npu_x, ENCODER_SEQ, D)
        cpu_x = (cpu_x.astype(np.float32) + cpu_o.astype(np.float32)).astype(np.float16)
        compare("  After attn+res", npu_x, cpu_x)

        # MLP
        npu_mlp_ln = npu._npu_ln(npu._enc_ln, ('enc_mlp_ln', i), npu_x, ENCODER_SEQ, D)
        cpu_mlp_ln = _cpu_ln(cpu_x, w['mlp_ln_w'], w['mlp_ln_b'])

        npu_fc1 = npu._npu_mm(npu._enc_fc1, ('enc_fc1', i), npu_mlp_ln, ENCODER_SEQ, 1536)
        cpu_fc1 = _cpu_mm(cpu_mlp_ln, w['W_fc1'], w['b_fc1'])
        compare("  FC1", npu_fc1, cpu_fc1)

        npu_gelu = npu._npu_gelu(npu._enc_gelu, npu_fc1, ENCODER_SEQ, 1536)
        cpu_gelu = _cpu_gelu(cpu_fc1)
        compare("  GELU", npu_gelu, cpu_gelu)

        npu_fc2 = npu._npu_mm(npu._enc_fc2, ('enc_fc2', i), npu_gelu, ENCODER_SEQ, D)
        cpu_fc2 = _cpu_mm(cpu_gelu, w['W_fc2'], w['b_fc2'])
        compare("  FC2", npu_fc2, cpu_fc2)

        npu_x = npu._npu_add(npu._enc_add, npu_fc2, npu_x, ENCODER_SEQ, D)
        cpu_x = (cpu_x.astype(np.float32) + cpu_fc2.astype(np.float32)).astype(np.float16)
        compare("  After MLP+res", npu_x, cpu_x)

    # Final LN
    npu_final = npu._npu_ln(npu._enc_ln, 'enc_final_ln', npu_x, ENCODER_SEQ, D)
    cpu_final = _cpu_ln(cpu_x, npu.enc_final_ln_w, npu.enc_final_ln_b)
    compare("\nFinal encoder output", npu_final, cpu_final)

    npu.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
