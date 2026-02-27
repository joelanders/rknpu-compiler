#!/usr/bin/env python3
"""Compare NPU decoder tokens vs CPU decoder tokens step by step.

Isolates whether the problem is encoder output or decoder computation.
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    SCALE, DEFAULT_AUDIO, N_MELS, MEL_FRAMES, N_VOCAB, MAX_DECODE_TOKENS
)


def cpu_encoder(model, mel):
    """Run encoder entirely on CPU for reference."""
    p = model.params

    # Conv1
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1).astype(np.float16)
    x = _cpu_mm(conv1_in, model.conv1_W, model.conv1_bias)
    x = _cpu_gelu(x)

    # Conv2
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    x = _cpu_mm(conv2_in, model.conv2_W, model.conv2_bias)
    x = _cpu_gelu(x)

    # Pos embed
    x = (x.astype(np.float32) + model.enc_pos_embed[:ENCODER_SEQ].astype(np.float32)).astype(np.float16)

    # Encoder layers
    for i in range(4):
        w = model._enc_weights[i]
        ln = _cpu_ln(x, w['ln_w'], w['ln_b'])
        q = _cpu_mm(ln, w['W_q'], w['b_q'])
        k = _cpu_mm(ln, w['W_k'])
        v = _cpu_mm(ln, w['W_v'], w['b_v'])
        attn = _cpu_sdpa(q, k, v)
        o = _cpu_mm(attn, w['W_o'], w['b_o'])
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

        mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])
        fc1 = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
        gelu = _cpu_gelu(fc1)
        fc2 = _cpu_mm(gelu, w['W_fc2'], w['b_fc2'])
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    x = _cpu_ln(x, model.enc_final_ln_w, model.enc_final_ln_b)
    return x


def cpu_decoder_step(model, x, kv_cache, cross_k, cross_v):
    """Run one full decoder pass (all layers) on CPU. x: [1, D]."""
    for li in range(N_TEXT_LAYER):
        dw = model._dec_weights[li]

        # Self-attention
        ln = _cpu_ln(x, dw['sa_ln_w'], dw['sa_ln_b'])
        q_new = _cpu_mm(ln, dw['sa_W_q'], dw['sa_b_q'])
        k_new = _cpu_mm(ln, dw['sa_W_k'])
        v_new = _cpu_mm(ln, dw['sa_W_v'], dw['sa_b_v'])

        k_c, v_c = kv_cache[li]
        if k_c is None:
            k_c, v_c = k_new, v_new
        else:
            k_c = np.concatenate([k_c, k_new], axis=0)
            v_c = np.concatenate([v_c, v_new], axis=0)
        kv_cache[li] = (k_c, v_c)

        attn = _cpu_sdpa(q_new, k_c, v_c)
        o = _cpu_mm(attn, dw['sa_W_o'], dw['sa_b_o'])
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

        # Cross-attention
        cross_ln = _cpu_ln(x, dw['ca_ln_w'], dw['ca_ln_b'])
        cross_q = _cpu_mm(cross_ln, dw['ca_W_q'], dw['ca_b_q'])
        cross_attn = _cpu_sdpa(cross_q, cross_k[li], cross_v[li])
        cross_o = _cpu_mm(cross_attn, dw['ca_W_o'], dw['ca_b_o'])
        x = (x.astype(np.float32) + cross_o.astype(np.float32)).astype(np.float16)

        # MLP
        mlp_ln = _cpu_ln(x, dw['mlp_ln_w'], dw['mlp_ln_b'])
        fc1 = _cpu_mm(mlp_ln, dw['W_fc1'], dw['b_fc1'])
        gelu = _cpu_gelu(fc1)
        fc2 = _cpu_mm(gelu, dw['W_fc2'], dw['b_fc2'])
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    return x


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()
    tokenizer = model.tokenizer

    # ── Test 1: CPU encoder + CPU decoder (ground truth) ──
    print("=== CPU encoder + CPU decoder (ground truth) ===")
    enc_cpu = cpu_encoder(model, mel)
    print(f"  CPU encoder: range=[{enc_cpu.min():.3f}, {enc_cpu.max():.3f}]")

    # Cross-attn K/V for CPU
    cross_k_cpu = []
    cross_v_cpu = []
    for i in range(N_TEXT_LAYER):
        dw = model._dec_weights[i]
        cross_k_cpu.append(_cpu_mm(enc_cpu, dw['ca_W_k']))
        cross_v_cpu.append(_cpu_mm(enc_cpu, dw['ca_W_v'], dw['ca_b_v']))

    # Decode first 10 tokens
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    suppress_tokens = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens) + [tokenizer.no_speech]

    kv_cpu = [(None, None)] * N_TEXT_LAYER
    for pos, tid in enumerate(initial_prompt):
        x = model.token_embed[tid:tid+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = cpu_decoder_step(model, x, kv_cpu, cross_k_cpu, cross_v_cpu)

    h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
    logits_cpu = (h.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
    logits_cpu[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf

    cpu_tokens = [int(np.argmax(logits_cpu))]
    print(f"  First token: {cpu_tokens[0]} = '{tokenizer.decode(cpu_tokens[:1])}'")

    for step in range(9):
        pos = len(initial_prompt) + len(cpu_tokens) - 1
        x = model.token_embed[cpu_tokens[-1]:cpu_tokens[-1]+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = cpu_decoder_step(model, x, kv_cpu, cross_k_cpu, cross_v_cpu)
        h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
        logits_cpu = (h.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
        logits_cpu[suppress_tokens] = -np.inf
        tok = int(np.argmax(logits_cpu[:tokenizer.eot]))
        if logits_cpu[tokenizer.eot] > logits_cpu[tok]:
            print(f"  Step {step+2}: <eot>")
            break
        cpu_tokens.append(tok)
        print(f"  Step {step+2}: {tok} = '{tokenizer.decode([tok])}'")

    print(f"  CPU text: '{tokenizer.decode(cpu_tokens)}'")

    # ── Test 2: NPU encoder + CPU decoder ──
    print("\n=== NPU encoder + CPU decoder ===")
    enc_npu = model.encode(mel)
    print(f"  NPU encoder: range=[{enc_npu.min():.3f}, {enc_npu.max():.3f}]")
    diff = np.abs(enc_npu.astype(np.float32) - enc_cpu.astype(np.float32))
    print(f"  NPU vs CPU encoder: max_diff={diff.max():.4f} mean={diff.mean():.4f}")
    cos = np.dot(enc_npu.flatten().astype(np.float32),
                 enc_cpu.flatten().astype(np.float32))
    cos /= (np.linalg.norm(enc_npu.flatten().astype(np.float32)) *
            np.linalg.norm(enc_cpu.flatten().astype(np.float32)))
    print(f"  Cosine similarity: {cos:.6f}")

    # Cross-attn K/V (CPU, from NPU encoder)
    cross_k_npu = []
    cross_v_npu = []
    for i in range(N_TEXT_LAYER):
        dw = model._dec_weights[i]
        cross_k_npu.append(_cpu_mm(enc_npu, dw['ca_W_k']))
        cross_v_npu.append(_cpu_mm(enc_npu, dw['ca_W_v'], dw['ca_b_v']))

    kv_npu = [(None, None)] * N_TEXT_LAYER
    for pos, tid in enumerate(initial_prompt):
        x = model.token_embed[tid:tid+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = cpu_decoder_step(model, x, kv_npu, cross_k_npu, cross_v_npu)

    h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
    logits_npu_enc = (h.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
    logits_npu_enc[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf

    npu_enc_tokens = [int(np.argmax(logits_npu_enc))]
    print(f"  First token: {npu_enc_tokens[0]} = '{tokenizer.decode(npu_enc_tokens[:1])}'")

    for step in range(9):
        pos = len(initial_prompt) + len(npu_enc_tokens) - 1
        x = model.token_embed[npu_enc_tokens[-1]:npu_enc_tokens[-1]+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = cpu_decoder_step(model, x, kv_npu, cross_k_npu, cross_v_npu)
        h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
        logits_npu_enc = (h.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
        logits_npu_enc[suppress_tokens] = -np.inf
        tok = int(np.argmax(logits_npu_enc[:tokenizer.eot]))
        if logits_npu_enc[tokenizer.eot] > logits_npu_enc[tok]:
            print(f"  Step {step+2}: <eot>")
            break
        npu_enc_tokens.append(tok)
        print(f"  Step {step+2}: {tok} = '{tokenizer.decode([tok])}'")

    print(f"  Text: '{tokenizer.decode(npu_enc_tokens)}'")

    # ── Test 3: CPU encoder + NPU decoder ──
    print("\n=== CPU encoder + NPU decoder ===")
    # Use CPU encoder output for cross-attn K/V
    model.precompute_cross_kv(enc_cpu)  # NPU computes K/V from CPU encoder

    kv_npu2 = [(None, None)] * N_TEXT_LAYER
    for pos, tid in enumerate(initial_prompt):
        x = model.token_embed[tid:tid+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = model._decoder_step(x, kv_npu2)

    h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
    logits = model._npu_logits(h)
    logits[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf

    npu_dec_tokens = [int(np.argmax(logits))]
    print(f"  First token: {npu_dec_tokens[0]} = '{tokenizer.decode(npu_dec_tokens[:1])}'")

    for step in range(9):
        pos = len(initial_prompt) + len(npu_dec_tokens) - 1
        x = model.token_embed[npu_dec_tokens[-1]:npu_dec_tokens[-1]+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = model._decoder_step(x, kv_npu2)
        h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
        logits = model._npu_logits(h)
        logits[suppress_tokens] = -np.inf
        tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[tok]:
            print(f"  Step {step+2}: <eot>")
            break
        npu_dec_tokens.append(tok)
        print(f"  Step {step+2}: {tok} = '{tokenizer.decode([tok])}'")

    print(f"  Text: '{tokenizer.decode(npu_dec_tokens)}'")

    # ── Test 4: NPU encoder + NPU decoder (full NPU) ──
    print("\n=== NPU encoder + NPU decoder (full NPU) ===")
    model.precompute_cross_kv(enc_npu)

    kv_npu3 = [(None, None)] * N_TEXT_LAYER
    for pos, tid in enumerate(initial_prompt):
        x = model.token_embed[tid:tid+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = model._decoder_step(x, kv_npu3)

    h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
    logits = model._npu_logits(h)
    logits[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf

    full_npu_tokens = [int(np.argmax(logits))]
    print(f"  First token: {full_npu_tokens[0]} = '{tokenizer.decode(full_npu_tokens[:1])}'")

    for step in range(9):
        pos = len(initial_prompt) + len(full_npu_tokens) - 1
        x = model.token_embed[full_npu_tokens[-1]:full_npu_tokens[-1]+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x = model._decoder_step(x, kv_npu3)
        h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
        logits = model._npu_logits(h)
        logits[suppress_tokens] = -np.inf
        tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[tok]:
            print(f"  Step {step+2}: <eot>")
            break
        full_npu_tokens.append(tok)
        print(f"  Step {step+2}: {tok} = '{tokenizer.decode([tok])}'")

    print(f"  Text: '{tokenizer.decode(full_npu_tokens)}'")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
