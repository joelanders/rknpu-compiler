#!/usr/bin/env python3
"""Trace encoder layer-by-layer: compare NPU vs CPU at each intermediate."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_VOCAB, SCALE, DEFAULT_AUDIO, N_MELS, MEL_FRAMES, N_AUDIO_LAYER
)


def maxdiff(a, b):
    return np.max(np.abs(a.astype(np.float32) - b.astype(np.float32)))


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    # Conv1 — NPU vs CPU
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)

    out_npu = _r(model._conv1.run(A=conv1_in)['out'], MEL_FRAMES, D)
    out_cpu = _cpu_gelu(_cpu_mm(conv1_in, model.conv1_W, model.conv1_bias))
    print(f"Conv1:     maxdiff={maxdiff(out_npu, out_cpu):.4f}")

    # Use NPU output going forward (track NPU path, compare to CPU path at each step)
    x_npu = out_npu
    x_cpu = out_cpu

    # Conv2
    padded2_npu = np.pad(x_npu, ((1, 1), (0, 0)), mode='constant')
    padded2_cpu = np.pad(x_cpu, ((1, 1), (0, 0)), mode='constant')
    N2 = x_npu.shape[0]
    conv2_in_npu = np.concatenate(
        [padded2_npu[0:N2:2], padded2_npu[1:N2+1:2], padded2_npu[2:N2+2:2]], axis=1
    ).astype(np.float16)
    conv2_in_cpu = np.concatenate(
        [padded2_cpu[0:N2:2], padded2_cpu[1:N2+1:2], padded2_cpu[2:N2+2:2]], axis=1
    ).astype(np.float16)

    x_npu = _r(model._conv2.run(A=conv2_in_npu)['out'], ENCODER_SEQ, D)
    x_cpu = _cpu_gelu(_cpu_mm(conv2_in_cpu, model.conv2_W, model.conv2_bias))
    print(f"Conv2:     maxdiff={maxdiff(x_npu, x_cpu):.4f}  "
          f"npu=[{x_npu.min():.2f},{x_npu.max():.2f}] cpu=[{x_cpu.min():.2f},{x_cpu.max():.2f}]")

    # Pos embed
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x_npu = model._npu_add(model._enc_add, x_npu, pos, ENCODER_SEQ, D)
    x_cpu = (x_cpu.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
    print(f"Pos add:   maxdiff={maxdiff(x_npu, x_cpu):.4f}")

    for i in range(N_AUDIO_LAYER):
        w = model._enc_weights[i]
        print(f"\n--- Encoder Layer {i} ---")
        print(f"  x input: maxdiff={maxdiff(x_npu, x_cpu):.4f}  "
              f"npu=[{x_npu.min():.2f},{x_npu.max():.2f}] cpu=[{x_cpu.min():.2f},{x_cpu.max():.2f}]")

        # LN
        ln_npu = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x_npu, ENCODER_SEQ, D)
        ln_cpu = _cpu_ln(x_cpu, w['ln_w'], w['ln_b'])
        print(f"  LN:      maxdiff={maxdiff(ln_npu, ln_cpu):.4f}")

        # Q, K, V
        q_npu = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln_npu, ENCODER_SEQ, D)
        q_cpu = _cpu_mm(ln_cpu, w['W_q'], w['b_q'])
        print(f"  Q:       maxdiff={maxdiff(q_npu, q_cpu):.4f}")

        k_npu = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln_npu, ENCODER_SEQ, D)
        k_cpu = _cpu_mm(ln_cpu, w['W_k'])
        print(f"  K:       maxdiff={maxdiff(k_npu, k_cpu):.4f}")

        v_npu = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln_npu, ENCODER_SEQ, D)
        v_cpu = _cpu_mm(ln_cpu, w['W_v'], w['b_v'])
        print(f"  V:       maxdiff={maxdiff(v_npu, v_cpu):.4f}")

        # SDPA — NPU path and CPU path independently
        sdpa_npu = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q_npu, k_npu, v_npu)
        sdpa_cpu = _cpu_sdpa(q_cpu, k_cpu, v_cpu)
        # Also: CPU SDPA with NPU inputs to isolate SDPA error from input error
        sdpa_cpu_from_npu = _cpu_sdpa(q_npu, k_npu, v_npu)
        print(f"  SDPA:    e2e_maxdiff={maxdiff(sdpa_npu, sdpa_cpu):.4f}  "
              f"sdpa_only={maxdiff(sdpa_npu, sdpa_cpu_from_npu):.4f}  "
              f"input_effect={maxdiff(sdpa_cpu_from_npu, sdpa_cpu):.4f}")

        # O proj
        o_npu = model._npu_mm(model._enc_mm_bias, ('enc_o', i), sdpa_npu, ENCODER_SEQ, D)
        o_cpu = _cpu_mm(sdpa_cpu, w['W_o'], w['b_o'])
        print(f"  O proj:  maxdiff={maxdiff(o_npu, o_cpu):.4f}")

        # Residual add
        x_npu = model._npu_add(model._enc_add, o_npu, x_npu, ENCODER_SEQ, D)
        x_cpu = (x_cpu.astype(np.float32) + o_cpu.astype(np.float32)).astype(np.float16)
        print(f"  Attn res: maxdiff={maxdiff(x_npu, x_cpu):.4f}")

        # MLP
        mlp_ln_npu = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x_npu, ENCODER_SEQ, D)
        mlp_ln_cpu = _cpu_ln(x_cpu, w['mlp_ln_w'], w['mlp_ln_b'])
        print(f"  MLP LN:  maxdiff={maxdiff(mlp_ln_npu, mlp_ln_cpu):.4f}")

        fc1_npu = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln_npu, ENCODER_SEQ, MLP_DIM)
        fc1_cpu = _cpu_mm(mlp_ln_cpu, w['W_fc1'], w['b_fc1'])
        print(f"  FC1:     maxdiff={maxdiff(fc1_npu, fc1_cpu):.4f}  "
              f"npu=[{fc1_npu.min():.1f},{fc1_npu.max():.1f}] cpu=[{fc1_cpu.min():.1f},{fc1_cpu.max():.1f}]")

        gelu_npu = model._npu_gelu(model._enc_gelu, fc1_npu, ENCODER_SEQ, MLP_DIM)
        gelu_cpu = _cpu_gelu(fc1_cpu)
        print(f"  GELU:    maxdiff={maxdiff(gelu_npu, gelu_cpu):.4f}")

        fc2_npu = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_npu, ENCODER_SEQ, D)
        fc2_cpu = _cpu_mm(gelu_cpu, w['W_fc2'], w['b_fc2'])
        print(f"  FC2:     maxdiff={maxdiff(fc2_npu, fc2_cpu):.4f}  "
              f"npu=[{fc2_npu.min():.1f},{fc2_npu.max():.1f}] cpu=[{fc2_cpu.min():.1f},{fc2_cpu.max():.1f}]")

        x_npu = model._npu_add(model._enc_add, fc2_npu, x_npu, ENCODER_SEQ, D)
        x_cpu = (x_cpu.astype(np.float32) + fc2_cpu.astype(np.float32)).astype(np.float16)
        print(f"  MLP res: maxdiff={maxdiff(x_npu, x_cpu):.4f}")

    # Final LN
    x_npu = model._npu_ln(model._enc_ln, 'enc_final_ln', x_npu, ENCODER_SEQ, D)
    x_cpu = _cpu_ln(x_cpu, model.enc_final_ln_w, model.enc_final_ln_b)
    print(f"\nFinal LN:  maxdiff={maxdiff(x_npu, x_cpu):.4f}  "
          f"npu=[{x_npu.min():.2f},{x_npu.max():.2f}] cpu=[{x_cpu.min():.2f},{x_cpu.max():.2f}]")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
