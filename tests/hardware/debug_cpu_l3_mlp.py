#!/usr/bin/env python3
"""Test encoder with CPU for L3 MLP + CPU SDPA, NPU for everything else.

L3 MLP has FC1 output range [-202, 573] causing FP16 precision loss.
Running L3 MLP on CPU might improve encoder quality enough.
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_sdpa, _cpu_ln, _cpu_mm,
    _cpu_gelu, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_AUDIO_LAYER, SCALE, DEFAULT_AUDIO, MEL_FRAMES
)
from tests.hardware.debug_decoder_tokens import cpu_encoder


def encode_best_effort(model, mel, cpu_sdpa=True, cpu_mlp_layers=None):
    """Encoder with configurable CPU fallback per layer."""
    if cpu_mlp_layers is None:
        cpu_mlp_layers = set()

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

    for i in range(N_AUDIO_LAYER):
        w = model._enc_weights[i]

        # Attention (NPU LN/QKV, configurable SDPA)
        ln_out = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x, ENCODER_SEQ, D)
        q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln_out, ENCODER_SEQ, D)
        k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln_out, ENCODER_SEQ, D)
        v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln_out, ENCODER_SEQ, D)

        if cpu_sdpa:
            attn_out = _cpu_sdpa(q, k, v)
        else:
            attn_out = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q, k, v)

        o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, o, x, ENCODER_SEQ, D)

        # MLP
        if i in cpu_mlp_layers:
            # CPU MLP
            mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])
            fc1 = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
            gelu = _cpu_gelu(fc1)
            fc2 = _cpu_mm(gelu, w['W_fc2'], w['b_fc2'])
            x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)
        else:
            # NPU MLP
            mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x, ENCODER_SEQ, D)
            fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
            gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
            fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)
            x = model._npu_add(model._enc_add, fc2, x, ENCODER_SEQ, D)

    x = model._npu_ln(model._enc_ln, 'enc_final_ln', x, ENCODER_SEQ, D)
    return x


def decode_first_20(model, enc_out, label):
    tokenizer = model.tokenizer
    model.precompute_cross_kv(enc_out)

    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    suppress_tokens = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens) + [tokenizer.no_speech]

    kv = [(None, None)] * N_TEXT_LAYER
    for pos, tid in enumerate(initial_prompt):
        x = model.token_embed[tid:tid+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = model._decoder_step(x, kv)

    h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
    logits = model._npu_logits(h)
    logits[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf
    tokens = [int(np.argmax(logits))]

    for step in range(19):
        pos = len(initial_prompt) + len(tokens) - 1
        x = model.token_embed[tokens[-1]:tokens[-1]+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = model._decoder_step(x, kv)
        h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
        logits = model._npu_logits(h)
        logits[suppress_tokens] = -np.inf
        tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[tok]:
            break
        tokens.append(tok)

    text = tokenizer.decode(tokens)
    print(f"\n{label}:\n  '{text}'")


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    enc_cpu = cpu_encoder(model, mel)

    configs = [
        ("CPU SDPA + CPU L3 MLP", True, {3}),
        ("CPU SDPA + CPU L2+L3 MLP", True, {2, 3}),
        ("CPU SDPA + CPU all MLP", True, {0, 1, 2, 3}),
        ("CPU SDPA only", True, set()),
    ]

    for label, use_cpu_sdpa, cpu_mlp in configs:
        enc = encode_best_effort(model, mel, cpu_sdpa=use_cpu_sdpa, cpu_mlp_layers=cpu_mlp)
        diff = np.abs(enc.astype(np.float32) - enc_cpu.astype(np.float32))
        cos = np.dot(enc.flatten().astype(np.float32), enc_cpu.flatten().astype(np.float32))
        cos /= np.linalg.norm(enc.flatten().astype(np.float32)) * np.linalg.norm(enc_cpu.flatten().astype(np.float32))
        print(f"\n{label}:")
        print(f"  max_diff={diff.max():.4f} mean={diff.mean():.4f} cos={cos:.6f}")
        decode_first_20(model, enc, f"{label} + NPU decoder")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
