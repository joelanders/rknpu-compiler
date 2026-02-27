#!/usr/bin/env python3
"""Compare NPU vs CPU encoder layer by layer to find dominant error source."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_AUDIO_LAYER, SCALE, DEFAULT_AUDIO, N_MELS, MEL_FRAMES
)


def maxdiff(a, b):
    return float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))

def meandiff(a, b):
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))

def cosine(a, b):
    af = a.flatten().astype(np.float32)
    bf = b.flatten().astype(np.float32)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-10))


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    # ═══ Conv1 ═══
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)

    # CPU
    conv1_cpu = _cpu_mm(conv1_in, model.conv1_W, model.conv1_bias)
    gelu1_cpu = _cpu_gelu(conv1_cpu)

    # NPU
    out = model._conv1.run(A=conv1_in)
    gelu1_npu = _r(out['out'], MEL_FRAMES, D)

    print(f"Conv1+GELU: max_diff={maxdiff(gelu1_npu, gelu1_cpu):.4f} "
          f"mean={meandiff(gelu1_npu, gelu1_cpu):.4f} cos={cosine(gelu1_npu, gelu1_cpu):.6f}")

    # ═══ Conv2 ═══
    # CPU path
    padded2_cpu = np.pad(gelu1_cpu, ((1, 1), (0, 0)), mode='constant')
    N2 = gelu1_cpu.shape[0]
    conv2_in_cpu = np.concatenate(
        [padded2_cpu[0:N2:2], padded2_cpu[1:N2+1:2], padded2_cpu[2:N2+2:2]], axis=1
    ).astype(np.float16)
    conv2_cpu = _cpu_mm(conv2_in_cpu, model.conv2_W, model.conv2_bias)
    gelu2_cpu = _cpu_gelu(conv2_cpu)

    # NPU path (using NPU conv1 output)
    padded2 = np.pad(gelu1_npu, ((1, 1), (0, 0)), mode='constant')
    N2 = gelu1_npu.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    gelu2_npu = _r(out['out'], ENCODER_SEQ, D)

    print(f"Conv2+GELU: max_diff={maxdiff(gelu2_npu, gelu2_cpu):.4f} "
          f"mean={meandiff(gelu2_npu, gelu2_cpu):.4f} cos={cosine(gelu2_npu, gelu2_cpu):.6f}")

    # ═══ Pos embed ═══
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x_cpu = (gelu2_cpu.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
    x_npu = model._npu_add(model._enc_add, gelu2_npu, pos, ENCODER_SEQ, D)

    print(f"Pos add:    max_diff={maxdiff(x_npu, x_cpu):.4f} "
          f"mean={meandiff(x_npu, x_cpu):.4f} cos={cosine(x_npu, x_cpu):.6f}")

    # ═══ Encoder layers (each running on its own input stream) ═══
    for layer in range(N_AUDIO_LAYER):
        w = model._enc_weights[layer]

        # --- Attention sublayer ---
        # LN
        ln_cpu = _cpu_ln(x_cpu, w['ln_w'], w['ln_b'])
        ln_npu = model._npu_ln(model._enc_ln, ('enc_attn_ln', layer), x_npu, ENCODER_SEQ, D)
        print(f"\nL{layer} attn_LN: max_diff={maxdiff(ln_npu, ln_cpu):.4f} "
              f"mean={meandiff(ln_npu, ln_cpu):.4f}")

        # QKV
        q_cpu = _cpu_mm(ln_cpu, w['W_q'], w['b_q'])
        q_npu = model._npu_mm(model._enc_mm_bias, ('enc_q', layer), ln_npu, ENCODER_SEQ, D)
        print(f"L{layer} Q:       max_diff={maxdiff(q_npu, q_cpu):.4f} "
              f"mean={meandiff(q_npu, q_cpu):.4f}")

        k_cpu = _cpu_mm(ln_cpu, w['W_k'])
        k_npu = model._npu_mm(model._enc_mm_nobias, ('enc_k', layer), ln_npu, ENCODER_SEQ, D)

        v_cpu = _cpu_mm(ln_cpu, w['W_v'], w['b_v'])
        v_npu = model._npu_mm(model._enc_mm_bias, ('enc_v', layer), ln_npu, ENCODER_SEQ, D)

        # SDPA (both on CPU for fair comparison, but with their respective Q/K/V)
        sdpa_cpu = _cpu_sdpa(q_cpu, k_cpu, v_cpu)
        sdpa_npu_qkv = _cpu_sdpa(q_npu, k_npu, v_npu)  # CPU SDPA with NPU Q/K/V
        print(f"L{layer} SDPA(CPU_softmax,NPU_QKV) vs SDPA(CPU): "
              f"max_diff={maxdiff(sdpa_npu_qkv, sdpa_cpu):.4f} "
              f"mean={meandiff(sdpa_npu_qkv, sdpa_cpu):.4f}")

        # O proj + residual
        o_cpu = _cpu_mm(sdpa_cpu, w['W_o'], w['b_o'])
        o_npu = model._npu_mm(model._enc_mm_bias, ('enc_o', layer), sdpa_npu_qkv, ENCODER_SEQ, D)
        attn_res_cpu = (x_cpu.astype(np.float32) + o_cpu.astype(np.float32)).astype(np.float16)
        attn_res_npu = model._npu_add(model._enc_add, o_npu, x_npu, ENCODER_SEQ, D)
        print(f"L{layer} attn_res: max_diff={maxdiff(attn_res_npu, attn_res_cpu):.4f} "
              f"mean={meandiff(attn_res_npu, attn_res_cpu):.4f} "
              f"cos={cosine(attn_res_npu, attn_res_cpu):.6f}")

        # --- MLP sublayer ---
        mlp_ln_cpu = _cpu_ln(attn_res_cpu, w['mlp_ln_w'], w['mlp_ln_b'])
        mlp_ln_npu = model._npu_ln(model._enc_ln, ('enc_mlp_ln', layer), attn_res_npu, ENCODER_SEQ, D)

        fc1_cpu = _cpu_mm(mlp_ln_cpu, w['W_fc1'], w['b_fc1'])
        fc1_npu = model._npu_mm(model._enc_fc1, ('enc_fc1', layer), mlp_ln_npu, ENCODER_SEQ, MLP_DIM)
        print(f"L{layer} FC1:     max_diff={maxdiff(fc1_npu, fc1_cpu):.4f} "
              f"mean={meandiff(fc1_npu, fc1_cpu):.4f}")

        gelu_cpu = _cpu_gelu(fc1_cpu)
        gelu_npu = model._npu_gelu(model._enc_gelu, fc1_npu, ENCODER_SEQ, MLP_DIM)
        print(f"L{layer} GELU:    max_diff={maxdiff(gelu_npu, gelu_cpu):.4f} "
              f"mean={meandiff(gelu_npu, gelu_cpu):.4f}")

        fc2_cpu = _cpu_mm(gelu_cpu, w['W_fc2'], w['b_fc2'])
        fc2_npu = model._npu_mm(model._enc_fc2, ('enc_fc2', layer), gelu_npu, ENCODER_SEQ, D)

        x_cpu = (attn_res_cpu.astype(np.float32) + fc2_cpu.astype(np.float32)).astype(np.float16)
        x_npu = model._npu_add(model._enc_add, fc2_npu, attn_res_npu, ENCODER_SEQ, D)
        print(f"L{layer} MLP_res: max_diff={maxdiff(x_npu, x_cpu):.4f} "
              f"mean={meandiff(x_npu, x_cpu):.4f} "
              f"cos={cosine(x_npu, x_cpu):.6f}")

    # Final LN
    final_cpu = _cpu_ln(x_cpu, model.enc_final_ln_w, model.enc_final_ln_b)
    final_npu = model._npu_ln(model._enc_ln, 'enc_final_ln', x_npu, ENCODER_SEQ, D)
    print(f"\nFinal LN:   max_diff={maxdiff(final_npu, final_cpu):.4f} "
          f"mean={meandiff(final_npu, final_cpu):.4f} "
          f"cos={cosine(final_npu, final_cpu):.6f}")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
