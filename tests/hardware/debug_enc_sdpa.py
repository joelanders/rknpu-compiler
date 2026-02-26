#!/usr/bin/env python3
"""Compare encoder output: NPU SDPA vs CPU SDPA (all matmuls CPU)."""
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
    print(f"  {name}: max_diff={diff.max():.4f}, mean_diff={diff.mean():.6f}")


def main():
    audio = load_audio(AUDIO_PATH)
    mel = MelSpectrogram()(audio)

    print("Building models...")
    npu = WhisperNPU(use_cpu_sdpa=False)
    cpu = WhisperNPU(use_cpu_sdpa=True)

    # Run encoder step by step, comparing after each SDPA
    # We'll share everything except the SDPA call

    # Conv1
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)
    x = _cpu_gelu(_cpu_mm(conv1_in, npu.conv1_W, npu.conv1_bias))

    # Conv2
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    x = _cpu_gelu(_cpu_mm(conv2_in, npu.conv2_W, npu.conv2_bias))

    # Pos
    pos = npu.enc_pos_embed[:ENCODER_SEQ]
    x = (x.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)

    npu_x = x.copy()
    cpu_x = x.copy()

    for i in range(N_AUDIO_LAYER):
        w = npu._enc_weights[i]
        print(f"\nEncoder layer {i}:")

        # LN + QKV (CPU, shared)
        npu_ln = _cpu_ln(npu_x, w['ln_w'], w['ln_b'])
        cpu_ln = _cpu_ln(cpu_x, w['ln_w'], w['ln_b'])
        npu_q = _cpu_mm(npu_ln, w['W_q'], w['b_q'])
        cpu_q = _cpu_mm(cpu_ln, w['W_q'], w['b_q'])
        npu_k = _cpu_mm(npu_ln, w['W_k'])
        cpu_k = _cpu_mm(cpu_ln, w['W_k'])
        npu_v = _cpu_mm(npu_ln, w['W_v'], w['b_v'])
        cpu_v = _cpu_mm(cpu_ln, w['W_v'], w['b_v'])

        compare("Q", npu_q, cpu_q)

        # SDPA: NPU vs CPU
        npu_attn = npu.sdpa_cache.run(ENCODER_SEQ, ENCODER_SEQ, npu_q, npu_k, npu_v)
        cpu_attn = _cpu_sdpa(cpu_q, cpu_k, cpu_v)

        # Also test: NPU SDPA with CPU's inputs
        npu_attn_same = npu.sdpa_cache.run(ENCODER_SEQ, ENCODER_SEQ, cpu_q, cpu_k, cpu_v)

        compare("SDPA (matched inputs)", npu_attn, cpu_attn)
        compare("SDPA (same inputs to NPU)", npu_attn_same, cpu_attn)

        # O proj + residual
        npu_o = _cpu_mm(npu_attn, w['W_o'], w['b_o'])
        cpu_o = _cpu_mm(cpu_attn, w['W_o'], w['b_o'])
        npu_x = (npu_x.astype(np.float32) + npu_o.astype(np.float32)).astype(np.float16)
        cpu_x = (cpu_x.astype(np.float32) + cpu_o.astype(np.float32)).astype(np.float16)
        compare("x after attn+res", npu_x, cpu_x)

        # MLP (CPU, shared)
        npu_mlp_ln = _cpu_ln(npu_x, w['mlp_ln_w'], w['mlp_ln_b'])
        cpu_mlp_ln = _cpu_ln(cpu_x, w['mlp_ln_w'], w['mlp_ln_b'])
        npu_fc1 = _cpu_mm(npu_mlp_ln, w['W_fc1'], w['b_fc1'])
        cpu_fc1 = _cpu_mm(cpu_mlp_ln, w['W_fc1'], w['b_fc1'])
        npu_fc2 = _cpu_mm(_cpu_gelu(npu_fc1), w['W_fc2'], w['b_fc2'])
        cpu_fc2 = _cpu_mm(_cpu_gelu(cpu_fc1), w['W_fc2'], w['b_fc2'])
        npu_x = (npu_x.astype(np.float32) + npu_fc2.astype(np.float32)).astype(np.float16)
        cpu_x = (cpu_x.astype(np.float32) + cpu_fc2.astype(np.float32)).astype(np.float16)
        compare("x after MLP+res", npu_x, cpu_x)

    # Final LN
    npu_out = _cpu_ln(npu_x, npu.enc_final_ln_w, npu.enc_final_ln_b)
    cpu_out = _cpu_ln(cpu_x, cpu.enc_final_ln_w, cpu.enc_final_ln_b)
    print(f"\nFinal encoder output:")
    compare("enc_out", npu_out, cpu_out)

    npu.close()
    cpu.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
