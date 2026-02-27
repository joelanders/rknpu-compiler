#!/usr/bin/env python3
"""Isolate: run encoder with CPU SDPA but NPU for everything else.
This is a DIAGNOSTIC only — to confirm SDPA is the bottleneck."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_VOCAB, MAX_DECODE_TOKENS, SCALE, NPU_MAX_N, DEFAULT_AUDIO,
    N_MELS, MEL_FRAMES, N_AUDIO_LAYER
)


def encode_hybrid(model, mel, use_cpu_sdpa=True):
    """Run encoder with optional CPU SDPA (NPU for all other ops)."""
    # Conv1
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)
    out = model._conv1.run(A=conv1_in)
    x = _r(out['out'], MEL_FRAMES, D)

    # Conv2
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    x = _r(out['out'], ENCODER_SEQ, D)

    # Pos embed
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x = model._npu_add(model._enc_add, x, pos, ENCODER_SEQ, D)

    for i in range(N_AUDIO_LAYER):
        # Attention: NPU for projections, CPU/NPU for SDPA
        ln = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x, ENCODER_SEQ, D)
        q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln, ENCODER_SEQ, D)
        k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln, ENCODER_SEQ, D)
        v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln, ENCODER_SEQ, D)

        if use_cpu_sdpa:
            attn_out = _cpu_sdpa(q, k, v)
        else:
            attn_out = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q, k, v)

        o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, o, x, ENCODER_SEQ, D)

        # MLP: all NPU
        mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x, ENCODER_SEQ, D)
        fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
        gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
        fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)
        x = model._npu_add(model._enc_add, fc2, x, ENCODER_SEQ, D)

    x = model._npu_ln(model._enc_ln, 'enc_final_ln', x, ENCODER_SEQ, D)
    return x


def decode_npu(model, encoder_output, max_tokens=30):
    """Run full NPU decoder."""
    tokenizer = model.tokenizer
    suppress_tokens_sans_no_speech = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_tokens = suppress_tokens_sans_no_speech + [tokenizer.no_speech]
    initial_suppress_tokens = (
        suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot])

    model.precompute_cross_kv(encoder_output)
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    kv_cache = [(None, None)] * N_TEXT_LAYER

    for pos, token_id in enumerate(initial_prompt):
        x = model.token_embed[token_id:token_id + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x = model._decoder_step(x, kv_cache)

    h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
    logits = model._npu_logits(h)
    logits[initial_suppress_tokens] = -np.inf
    tokens = [int(np.argmax(logits))]

    for step in range(max_tokens):
        pos = len(initial_prompt) + step
        x = model.token_embed[tokens[-1]:tokens[-1] + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x = model._decoder_step(x, kv_cache)
        h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
        logits = model._npu_logits(h)
        logits[suppress_tokens] = -np.inf
        speech_tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[speech_tok]:
            break
        tokens.append(speech_tok)

    return tokens


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    # Test 1: NPU encoder with CPU SDPA + NPU decoder
    print("=== Test 1: CPU SDPA in encoder, everything else NPU ===")
    enc_hybrid = encode_hybrid(model, mel, use_cpu_sdpa=True)
    tokens1 = decode_npu(model, enc_hybrid, max_tokens=30)
    print(f"  {model.tokenizer.decode(tokens1)!r}")

    # Test 2: Full NPU encoder + NPU decoder
    print("\n=== Test 2: Full NPU encoder + NPU decoder ===")
    enc_npu = encode_hybrid(model, mel, use_cpu_sdpa=False)
    tokens2 = decode_npu(model, enc_npu, max_tokens=30)
    print(f"  {model.tokenizer.decode(tokens2)!r}")

    # Compare encoder outputs
    diff = np.abs(enc_hybrid.astype(np.float32) - enc_npu.astype(np.float32))
    print(f"\n=== Encoder comparison (hybrid vs full NPU) ===")
    print(f"  Max diff:  {diff.max():.4f}")
    print(f"  Mean diff: {diff.mean():.4f}")
    print(f"  P95 diff:  {np.percentile(diff, 95):.4f}")
    cos = np.sum(enc_hybrid.astype(np.float32) * enc_npu.astype(np.float32)) / (
        np.linalg.norm(enc_hybrid.astype(np.float32)) *
        np.linalg.norm(enc_npu.astype(np.float32)))
    print(f"  Cosine sim: {cos:.6f}")
    row_cos = []
    for r in range(enc_hybrid.shape[0]):
        n = enc_hybrid[r].astype(np.float32)
        c = enc_npu[r].astype(np.float32)
        s = np.dot(n, c) / (np.linalg.norm(n) * np.linalg.norm(c) + 1e-12)
        row_cos.append(s)
    row_cos = np.array(row_cos)
    print(f"  Row cosine min: {row_cos.min():.6f}")
    print(f"  Row cosine mean: {row_cos.mean():.6f}")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
