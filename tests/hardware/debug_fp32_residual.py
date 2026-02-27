#!/usr/bin/env python3
"""Test encoder with FP32 residual stream: NPU ops + CPU FP32 accumulation.

Hypothesis: FP16 rounding in residual adds accumulates over 4 layers.
Keeping the residual stream in FP32 on CPU should reduce encoder error.
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_AUDIO_LAYER, SCALE, DEFAULT_AUDIO, MEL_FRAMES
)
from tests.hardware.debug_decoder_tokens import cpu_encoder, cpu_decoder_step
from tests.hardware.run_whisper_npu import _cpu_ln, _cpu_mm


def encode_fp32_residual(model, mel):
    """Encoder with NPU ops but FP32 residual accumulation on CPU."""
    # Conv1+GELU (NPU)
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)
    out = model._conv1.run(A=conv1_in)
    x = _r(out['out'], MEL_FRAMES, D)

    # Conv2+GELU (NPU)
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    x = _r(out['out'], ENCODER_SEQ, D)

    # Pos add (FP32 on CPU)
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x_fp32 = x.astype(np.float32) + pos.astype(np.float32)

    for i in range(N_AUDIO_LAYER):
        x_fp16 = x_fp32.astype(np.float16)

        # LN + QKV (NPU)
        ln_out = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x_fp16, ENCODER_SEQ, D)
        q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln_out, ENCODER_SEQ, D)
        k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln_out, ENCODER_SEQ, D)
        v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln_out, ENCODER_SEQ, D)

        # SDPA (NPU)
        attn_out = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q, k, v)

        # O proj (NPU)
        o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)

        # Residual add (FP32 CPU)
        x_fp32 = x_fp32 + o.astype(np.float32)
        x_fp16 = x_fp32.astype(np.float16)

        # MLP: LN + FC1 + GELU + FC2 (NPU)
        mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x_fp16, ENCODER_SEQ, D)
        fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
        gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
        fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)

        # Residual add (FP32 CPU)
        x_fp32 = x_fp32 + fc2.astype(np.float32)

    # Final LN (NPU)
    x_fp16 = x_fp32.astype(np.float16)
    x = model._npu_ln(model._enc_ln, 'enc_final_ln', x_fp16, ENCODER_SEQ, D)
    return x


def encode_fp32_residual_cpu_sdpa(model, mel):
    """Encoder with NPU ops, CPU SDPA, and FP32 residual accumulation."""
    # Conv1+GELU (NPU)
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)
    out = model._conv1.run(A=conv1_in)
    x = _r(out['out'], MEL_FRAMES, D)

    # Conv2+GELU (NPU)
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1).astype(np.float16)
    out = model._conv2.run(A=conv2_in)
    x = _r(out['out'], ENCODER_SEQ, D)

    # Pos add (FP32 on CPU)
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    x_fp32 = x.astype(np.float32) + pos.astype(np.float32)

    for i in range(N_AUDIO_LAYER):
        x_fp16 = x_fp32.astype(np.float16)

        # LN + QKV (NPU)
        ln_out = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x_fp16, ENCODER_SEQ, D)
        q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), ln_out, ENCODER_SEQ, D)
        k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), ln_out, ENCODER_SEQ, D)
        v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), ln_out, ENCODER_SEQ, D)

        # SDPA (CPU for better precision)
        attn_out = _cpu_sdpa(q, k, v)

        # O proj (NPU)
        o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)

        # Residual add (FP32 CPU)
        x_fp32 = x_fp32 + o.astype(np.float32)
        x_fp16 = x_fp32.astype(np.float16)

        # MLP: LN + FC1 + GELU + FC2 (NPU)
        mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x_fp16, ENCODER_SEQ, D)
        fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
        gelu_out = model._npu_gelu(model._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
        fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)

        # Residual add (FP32 CPU)
        x_fp32 = x_fp32 + fc2.astype(np.float32)

    # Final LN (NPU)
    x_fp16 = x_fp32.astype(np.float16)
    x = model._npu_ln(model._enc_ln, 'enc_final_ln', x_fp16, ENCODER_SEQ, D)
    return x


def decode_first_20(model, enc_out, label):
    """Decode first 20 tokens with NPU decoder."""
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
    print(f"\n{label}:")
    print(f"  '{text}'")
    return tokens


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()

    # Ground truth
    enc_cpu = cpu_encoder(model, mel)

    # Test 1: FP32 residual + NPU SDPA
    print("Computing FP32 residual + NPU SDPA encoder...")
    enc1 = encode_fp32_residual(model, mel)
    diff1 = np.abs(enc1.astype(np.float32) - enc_cpu.astype(np.float32))
    cos1 = np.dot(enc1.flatten().astype(np.float32), enc_cpu.flatten().astype(np.float32))
    cos1 /= np.linalg.norm(enc1.flatten().astype(np.float32)) * np.linalg.norm(enc_cpu.flatten().astype(np.float32))
    print(f"  max_diff={diff1.max():.4f} mean={diff1.mean():.4f} cos={cos1:.6f}")

    # Test 2: FP32 residual + CPU SDPA
    print("Computing FP32 residual + CPU SDPA encoder...")
    enc2 = encode_fp32_residual_cpu_sdpa(model, mel)
    diff2 = np.abs(enc2.astype(np.float32) - enc_cpu.astype(np.float32))
    cos2 = np.dot(enc2.flatten().astype(np.float32), enc_cpu.flatten().astype(np.float32))
    cos2 /= np.linalg.norm(enc2.flatten().astype(np.float32)) * np.linalg.norm(enc_cpu.flatten().astype(np.float32))
    print(f"  max_diff={diff2.max():.4f} mean={diff2.mean():.4f} cos={cos2:.6f}")

    # Decode with each
    decode_first_20(model, enc_cpu, "CPU encoder + NPU decoder")
    decode_first_20(model, enc1, "FP32 residual + NPU SDPA + NPU decoder")
    decode_first_20(model, enc2, "FP32 residual + CPU SDPA + NPU decoder")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
