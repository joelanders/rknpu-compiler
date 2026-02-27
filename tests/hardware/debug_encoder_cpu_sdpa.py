#!/usr/bin/env python3
"""Test encoder with CPU SDPA but NPU everything else.

This isolates whether the SDPA reciprocal LUT error is the encoder bottleneck.
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_AUDIO_LAYER, SCALE, DEFAULT_AUDIO, N_MELS, MEL_FRAMES
)


def encode_with_cpu_sdpa(model, mel):
    """Run encoder with NPU matmuls/LN/GELU but CPU SDPA."""
    # Conv1
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)
    out = model._conv1.run(A=conv1_in)
    x = _r(out['out'], MEL_FRAMES, D)

    # Conv2
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    x = _r(out['out'], ENCODER_SEQ, D)

    # Pos add (NPU)
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x = model._npu_add(model._enc_add, x, pos, ENCODER_SEQ, D)

    for i in range(N_AUDIO_LAYER):
        # LN + QKV (NPU)
        ln_out = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x, ENCODER_SEQ, D)
        q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln_out, ENCODER_SEQ, D)
        k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln_out, ENCODER_SEQ, D)
        v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln_out, ENCODER_SEQ, D)

        # SDPA (CPU — to isolate reciprocal LUT error)
        attn_out = _cpu_sdpa(q, k, v)

        # O proj + residual (NPU)
        o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, o, x, ENCODER_SEQ, D)

        # MLP (NPU)
        mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x, ENCODER_SEQ, D)
        fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
        gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
        fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, fc2, x, ENCODER_SEQ, D)

    # Final LN (NPU)
    x = model._npu_ln(model._enc_ln, 'enc_final_ln', x, ENCODER_SEQ, D)
    return x


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()
    tokenizer = model.tokenizer

    # Run hybrid encoder (NPU everything + CPU SDPA)
    enc_hybrid = encode_with_cpu_sdpa(model, mel)
    print(f"Hybrid encoder output: range=[{enc_hybrid.min():.3f}, {enc_hybrid.max():.3f}]")

    # Now decode with hybrid encoder output using NPU decoder
    print("\n=== Hybrid encoder (NPU+CPU_SDPA) + NPU decoder ===")
    model.precompute_cross_kv(enc_hybrid)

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
    print(f"  Token 1: {tokens[0]} = '{tokenizer.decode(tokens[:1])}'")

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
            print(f"  Token {step+2}: <eot>")
            break
        tokens.append(tok)
        print(f"  Token {step+2}: {tok} = '{tokenizer.decode([tok])}'")

    print(f"\n  Text: '{tokenizer.decode(tokens)}'")
    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
