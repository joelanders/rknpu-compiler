#!/usr/bin/env python3
"""Compare NPU encoder output vs CPU encoder output."""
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


def cpu_encode(model, mel):
    """CPU reference encoder. Returns [1500, 384] fp16."""
    # Conv1
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)
    x = _cpu_gelu(_cpu_mm(conv1_in, model.conv1_W, model.conv1_bias))

    # Conv2
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)
    x = _cpu_gelu(_cpu_mm(conv2_in, model.conv2_W, model.conv2_bias))

    # Pos embed
    x = (x.astype(np.float32) + model.enc_pos_embed[:ENCODER_SEQ].astype(np.float32)).astype(np.float16)

    # Encoder layers
    for i in range(N_AUDIO_LAYER):
        w = model._enc_weights[i]
        # Attention
        ln = _cpu_ln(x, w['ln_w'], w['ln_b'])
        q = _cpu_mm(ln, w['W_q'], w['b_q'])
        k = _cpu_mm(ln, w['W_k'])
        v = _cpu_mm(ln, w['W_v'], w['b_v'])
        attn_out = _cpu_sdpa(q, k, v)
        o = _cpu_mm(attn_out, w['W_o'], w['b_o'])
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)
        # MLP
        mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])
        fc1 = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
        gelu_out = _cpu_gelu(fc1)
        fc2 = _cpu_mm(gelu_out, w['W_fc2'], w['b_fc2'])
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    # Final LN
    x = _cpu_ln(x, model.enc_final_ln_w, model.enc_final_ln_b)
    return x


def cpu_decoder_step(x, kv_cache, cross_k, cross_v, model):
    """CPU decoder step."""
    for li in range(N_TEXT_LAYER):
        dw = model._dec_weights[li]
        # Self-attention
        ln = _cpu_ln(x, dw['sa_ln_w'], dw['sa_ln_b'])
        q = _cpu_mm(ln, dw['sa_W_q'], dw['sa_b_q'])
        k_new = _cpu_mm(ln, dw['sa_W_k'])
        v_new = _cpu_mm(ln, dw['sa_W_v'], dw['sa_b_v'])
        k_cache, v_cache = kv_cache[li]
        if k_cache is None:
            k_cache, v_cache = k_new, v_new
        else:
            k_cache = np.concatenate([k_cache, k_new], axis=0)
            v_cache = np.concatenate([v_cache, v_new], axis=0)
        kv_cache[li] = (k_cache, v_cache)
        attn_out = _cpu_sdpa(q, k_cache, v_cache)
        o = _cpu_mm(attn_out, dw['sa_W_o'], dw['sa_b_o'])
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)
        # Cross-attention
        cross_ln = _cpu_ln(x, dw['ca_ln_w'], dw['ca_ln_b'])
        cross_q = _cpu_mm(cross_ln, dw['ca_W_q'], dw['ca_b_q'])
        cross_out = _cpu_sdpa(cross_q, cross_k[li], cross_v[li])
        cross_o = _cpu_mm(cross_out, dw['ca_W_o'], dw['ca_b_o'])
        x = (x.astype(np.float32) + cross_o.astype(np.float32)).astype(np.float16)
        # MLP
        mlp_ln = _cpu_ln(x, dw['mlp_ln_w'], dw['mlp_ln_b'])
        fc1 = _cpu_mm(mlp_ln, dw['W_fc1'], dw['b_fc1'])
        gelu_out = _cpu_gelu(fc1)
        fc2 = _cpu_mm(gelu_out, dw['W_fc2'], dw['b_fc2'])
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)
    return x


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    print(f"Mel: {mel.shape}")

    model = WhisperNPU()

    # NPU encode
    print("\n--- NPU Encoder ---")
    npu_out = model.encode(mel)
    print(f"  Shape: {npu_out.shape}")
    print(f"  Range: [{npu_out.min():.3f}, {npu_out.max():.3f}]")
    print(f"  Mean:  {npu_out.astype(np.float32).mean():.4f}")
    print(f"  Std:   {npu_out.astype(np.float32).std():.4f}")

    # CPU encode
    print("\n--- CPU Encoder ---")
    t0 = time.perf_counter()
    cpu_out = cpu_encode(model, mel)
    cpu_ms = (time.perf_counter() - t0) * 1000
    print(f"  Shape: {cpu_out.shape}")
    print(f"  Range: [{cpu_out.min():.3f}, {cpu_out.max():.3f}]")
    print(f"  Mean:  {cpu_out.astype(np.float32).mean():.4f}")
    print(f"  Std:   {cpu_out.astype(np.float32).std():.4f}")
    print(f"  Time:  {cpu_ms:.0f}ms")

    # Compare
    diff = np.abs(npu_out.astype(np.float32) - cpu_out.astype(np.float32))
    print(f"\n--- Encoder Output Comparison ---")
    print(f"  Max diff:  {diff.max():.4f}")
    print(f"  Mean diff: {diff.mean():.4f}")
    print(f"  P95 diff:  {np.percentile(diff, 95):.4f}")
    print(f"  P99 diff:  {np.percentile(diff, 99):.4f}")
    cos = np.sum(npu_out.astype(np.float32) * cpu_out.astype(np.float32)) / (
        np.linalg.norm(npu_out.astype(np.float32)) *
        np.linalg.norm(cpu_out.astype(np.float32)))
    print(f"  Cosine sim: {cos:.6f}")

    # Per-row cosine similarity
    row_cos = []
    for r in range(npu_out.shape[0]):
        n = npu_out[r].astype(np.float32)
        c = cpu_out[r].astype(np.float32)
        s = np.dot(n, c) / (np.linalg.norm(n) * np.linalg.norm(c) + 1e-12)
        row_cos.append(s)
    row_cos = np.array(row_cos)
    print(f"  Row cosine min: {row_cos.min():.6f}")
    print(f"  Row cosine mean: {row_cos.mean():.6f}")
    print(f"  Row cosine P5:   {np.percentile(row_cos, 5):.6f}")

    # Decode using CPU encoder output (full CPU path)
    print("\n--- Full CPU decode (CPU encoder + CPU decoder) ---")
    tokenizer = model.tokenizer
    suppress_tokens_sans_no_speech = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_tokens = suppress_tokens_sans_no_speech + [tokenizer.no_speech]
    initial_suppress_tokens = (
        suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot])

    # CPU cross K/V from CPU encoder output
    cross_k_cpu = [None] * N_TEXT_LAYER
    cross_v_cpu = [None] * N_TEXT_LAYER
    for i in range(N_TEXT_LAYER):
        dw = model._dec_weights[i]
        cross_k_cpu[i] = _cpu_mm(cpu_out, dw['ca_W_k'])
        cross_v_cpu[i] = _cpu_mm(cpu_out, dw['ca_W_v'], dw['ca_b_v'])

    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    kv_cache = [(None, None)] * N_TEXT_LAYER

    for pos, token_id in enumerate(initial_prompt):
        x = model.token_embed[token_id:token_id + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x = cpu_decoder_step(x, kv_cache, cross_k_cpu, cross_v_cpu, model)

    h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
    logits = (h.astype(np.float32) @ model.logits_W.astype(np.float32).T).flatten()
    logits[initial_suppress_tokens] = -np.inf
    tokens = [int(np.argmax(logits))]
    print(f"  First token: {tokens[0]} ({tokenizer.decode(tokens)!r})")

    for step in range(30):
        pos = len(initial_prompt) + step
        x = model.token_embed[tokens[-1]:tokens[-1] + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x = cpu_decoder_step(x, kv_cache, cross_k_cpu, cross_v_cpu, model)
        h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
        logits = (h.astype(np.float32) @ model.logits_W.astype(np.float32).T).flatten()
        logits[suppress_tokens] = -np.inf
        speech_tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[speech_tok]:
            break
        tokens.append(speech_tok)

    print(f"  Decoded ({len(tokens)} tokens): {tokenizer.decode(tokens)!r}")

    # Decode using CPU encoder output but NPU decoder
    print("\n--- CPU encoder + NPU decoder ---")
    model.precompute_cross_kv(cpu_out)  # Re-compute cross K/V from CPU encoder output
    npu_kv = [(None, None)] * N_TEXT_LAYER

    for pos, token_id in enumerate(initial_prompt):
        x = model.token_embed[token_id:token_id + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x = model._decoder_step(x, npu_kv)

    h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
    logits = model._npu_logits(h)
    logits[initial_suppress_tokens] = -np.inf
    tokens2 = [int(np.argmax(logits))]
    print(f"  First token: {tokens2[0]} ({tokenizer.decode(tokens2)!r})")

    for step in range(30):
        pos = len(initial_prompt) + step
        x = model.token_embed[tokens2[-1]:tokens2[-1] + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x = model._decoder_step(x, npu_kv)
        h = model._npu_ln(model._dec_ln, 'dec_final_ln', x, 1, D)
        logits = model._npu_logits(h)
        logits[suppress_tokens] = -np.inf
        speech_tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[speech_tok]:
            break
        tokens2.append(speech_tok)

    print(f"  Decoded ({len(tokens2)} tokens): {tokenizer.decode(tokens2)!r}")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
