#!/usr/bin/env python3
"""Bisect Whisper: find where NPU diverges from CPU.

Strategy: at each stage, feed the SAME input to both NPU and CPU.
Report max_diff. This isolates which operation introduces error.
"""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, DEFAULT_AUDIO,
    _cpu_ln, _cpu_mm, _cpu_gelu, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, MLP_DIM, N_AUDIO_LAYER, N_TEXT_LAYER,
    N_MELS, MEL_FRAMES, ENCODER_SEQ, SCALE, N_VOCAB, MAX_DECODE_TOKENS,
)


def diff(a, b, label):
    """Compare two arrays, print stats, return max_diff."""
    ad = np.abs(a.astype(np.float32) - b.astype(np.float32))
    mx = ad.max()
    mn = ad.mean()
    flag = " <<<< PROBLEM" if mx > 5.0 else (" << warn" if mx > 1.0 else "")
    print(f"  {label}: max_diff={mx:.4f} mean={mn:.6f} "
          f"range=[{a.min():.2f},{a.max():.2f}]{flag}")
    return mx


def bisect_encoder(model):
    """Run encoder step by step, comparing NPU vs CPU at each stage."""
    print("\n" + "="*70)
    print("ENCODER BISECTION")
    print("="*70)

    audio = load_audio(DEFAULT_AUDIO)
    mel = model.mel_spec(audio)
    print(f"Mel: {mel.shape}")
    p = model.params

    # ── Conv1 ──
    N = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate(
        [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
    ).astype(np.float16)

    # NPU conv1 (matmul+gelu fused)
    out = model._conv1.run(A=conv1_in)
    npu_conv1 = _r(out['out'], MEL_FRAMES, D)
    # CPU conv1
    cpu_conv1 = _cpu_gelu(_cpu_mm(conv1_in, model.conv1_W, model.conv1_bias))
    diff(npu_conv1, cpu_conv1, "Conv1 (matmul+GELU)")

    # ── Conv2 (use CPU conv1 output as input to isolate conv2 error) ──
    x_ref = cpu_conv1  # CPU reference going forward
    padded2 = np.pad(x_ref, ((1, 1), (0, 0)), mode='constant')
    N2 = x_ref.shape[0]
    conv2_in = np.concatenate(
        [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
    ).astype(np.float16)

    out = model._conv2.run(A=conv2_in)
    npu_conv2 = _r(out['out'], ENCODER_SEQ, D)
    cpu_conv2 = _cpu_gelu(_cpu_mm(conv2_in, model.conv2_W, model.conv2_bias))
    diff(npu_conv2, cpu_conv2, "Conv2 (matmul+GELU)")

    # ── Pos embed add ──
    x_ref = cpu_conv2
    pos = model.enc_pos_embed[:ENCODER_SEQ]
    npu_pos = model._npu_add(model._enc_add, x_ref, pos, ENCODER_SEQ, D)
    cpu_pos = (x_ref.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
    diff(npu_pos, cpu_pos, "Pos embed add")

    # ── Encoder layers ──
    x_ref = cpu_pos  # Start from CPU reference
    for i in range(N_AUDIO_LAYER):
        print(f"\n--- Encoder Layer {i} ---")
        w = model._enc_weights[i]

        # --- Attention sub-block ---
        # LN (same input)
        npu_ln = model._npu_ln(model._enc_ln, ('enc_attn_ln', i), x_ref, ENCODER_SEQ, D)
        cpu_ln = _cpu_ln(x_ref, w['ln_w'], w['ln_b'])
        diff(npu_ln, cpu_ln, "Attn LN")

        # Q, K, V (from CPU LN to isolate matmul error)
        npu_q = model._npu_mm(model._enc_mm_bias, ('enc_q', i), cpu_ln, ENCODER_SEQ, D)
        cpu_q = _cpu_mm(cpu_ln, w['W_q'], w['b_q'])
        diff(npu_q, cpu_q, "Q matmul")

        npu_k = model._npu_mm(model._enc_mm_nobias, ('enc_k', i), cpu_ln, ENCODER_SEQ, D)
        cpu_k = _cpu_mm(cpu_ln, w['W_k'])
        diff(npu_k, cpu_k, "K matmul")

        npu_v = model._npu_mm(model._enc_mm_bias, ('enc_v', i), cpu_ln, ENCODER_SEQ, D)
        cpu_v = _cpu_mm(cpu_ln, w['W_v'], w['b_v'])
        diff(npu_v, cpu_v, "V matmul")

        # SDPA (from CPU Q/K/V to isolate SDPA error)
        npu_attn = model._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, cpu_q, cpu_k, cpu_v)
        cpu_attn = _cpu_sdpa(cpu_q, cpu_k, cpu_v)
        diff(npu_attn, cpu_attn, "SDPA")

        # O proj (from CPU SDPA output)
        npu_o = model._npu_mm(model._enc_mm_bias, ('enc_o', i), cpu_attn, ENCODER_SEQ, D)
        cpu_o = _cpu_mm(cpu_attn, w['W_o'], w['b_o'])
        diff(npu_o, cpu_o, "O proj")

        # Residual add
        npu_res = model._npu_add(model._enc_add, cpu_o, x_ref, ENCODER_SEQ, D)
        cpu_res = (cpu_o.astype(np.float32) + x_ref.astype(np.float32)).astype(np.float16)
        diff(npu_res, cpu_res, "Attn residual add")

        # --- MLP sub-block ---
        x_ref = cpu_res  # Use CPU reference for MLP input

        npu_mlp_ln = model._npu_ln(model._enc_ln, ('enc_mlp_ln', i), x_ref, ENCODER_SEQ, D)
        cpu_mlp_ln = _cpu_ln(x_ref, w['mlp_ln_w'], w['mlp_ln_b'])
        diff(npu_mlp_ln, cpu_mlp_ln, "MLP LN")

        # FC1 (from CPU LN)
        npu_fc1 = model._npu_mm(model._enc_fc1, ('enc_fc1', i), cpu_mlp_ln, ENCODER_SEQ, MLP_DIM)
        cpu_fc1 = _cpu_mm(cpu_mlp_ln, w['W_fc1'], w['b_fc1'])
        diff(npu_fc1, cpu_fc1, "FC1 matmul")

        # GELU (from CPU FC1)
        npu_gelu = model._npu_gelu(model._enc_gelu, cpu_fc1, ENCODER_SEQ, MLP_DIM)
        cpu_gelu = _cpu_gelu(cpu_fc1)
        d = diff(npu_gelu, cpu_gelu, "GELU")
        # Show FC1 range to understand GELU input domain
        print(f"    FC1 range: [{cpu_fc1.min():.1f}, {cpu_fc1.max():.1f}]")

        # FC2 (from CPU GELU)
        npu_fc2 = model._npu_mm(model._enc_fc2, ('enc_fc2', i), cpu_gelu, ENCODER_SEQ, D)
        cpu_fc2 = _cpu_mm(cpu_gelu, w['W_fc2'], w['b_fc2'])
        diff(npu_fc2, cpu_fc2, "FC2 matmul")

        # MLP residual add
        npu_res2 = model._npu_add(model._enc_add, cpu_fc2, x_ref, ENCODER_SEQ, D)
        cpu_res2 = (cpu_fc2.astype(np.float32) + x_ref.astype(np.float32)).astype(np.float16)
        diff(npu_res2, cpu_res2, "MLP residual add")

        x_ref = cpu_res2  # CPU reference for next layer

    # Final LN
    print(f"\n--- Final Encoder LN ---")
    npu_final = model._npu_ln(model._enc_ln, 'enc_final_ln', x_ref, ENCODER_SEQ, D)
    cpu_final = _cpu_ln(x_ref, model.enc_final_ln_w, model.enc_final_ln_b)
    diff(npu_final, cpu_final, "Final LN")

    return cpu_final  # Return CPU encoder output for decoder bisection


def bisect_decoder(model, encoder_output):
    """Run decoder step by step, comparing NPU vs CPU at each stage."""
    print("\n" + "="*70)
    print("DECODER BISECTION (first few tokens)")
    print("="*70)

    # First: precompute cross K/V on both NPU and CPU
    print("\n--- Cross-attention K/V precompute ---")
    cpu_cross_k = [None] * N_TEXT_LAYER
    cpu_cross_v = [None] * N_TEXT_LAYER
    for i in range(N_TEXT_LAYER):
        dw = model._dec_weights[i]
        npu_ck = model._npu_mm(model._enc_mm_nobias, ('cross_k', i),
                                encoder_output, ENCODER_SEQ, D)
        cpu_ck = _cpu_mm(encoder_output, dw['ca_W_k'])
        diff(npu_ck, cpu_ck, f"Cross K layer {i}")
        cpu_cross_k[i] = cpu_ck

        npu_cv = model._npu_mm(model._enc_mm_bias, ('cross_v', i),
                                encoder_output, ENCODER_SEQ, D)
        cpu_cv = _cpu_mm(encoder_output, dw['ca_W_v'], dw['ca_b_v'])
        diff(npu_cv, cpu_cv, f"Cross V layer {i}")
        cpu_cross_v[i] = cpu_cv

    # Store CPU cross K/V for decoder use
    model._cross_k = cpu_cross_k  # Use CPU versions for fair comparison
    model._cross_v = cpu_cross_v

    tokenizer = model.tokenizer
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    kv_cache_cpu = [(None, None)] * N_TEXT_LAYER

    # Run through initial prompt + first few decode tokens
    print(f"\n--- Prefill ({len(initial_prompt)} tokens) + first decode tokens ---")

    all_tokens = list(initial_prompt)
    x_ref = None

    for step, token_id in enumerate(all_tokens):
        x = model.token_embed[token_id:token_id + 1].copy()
        x = (x + model.dec_pos_embed[step:step + 1]).astype(np.float16)

        for li in range(N_TEXT_LAYER):
            x = _bisect_decoder_layer(model, li, x, kv_cache_cpu,
                                       cpu_cross_k, cpu_cross_v,
                                       step, verbose=(step == len(all_tokens)-1))
        x_ref = x

    # Final LN + logits on last prefill token
    print(f"\n--- Final LN + Logits (after prefill) ---")
    npu_h = model._npu_ln(model._dec_ln, 'dec_final_ln', x_ref, 1, D)
    cpu_h = _cpu_ln(x_ref, model.dec_final_ln_w, model.dec_final_ln_b)
    diff(npu_h, cpu_h, "Decoder final LN")

    # Logits
    npu_logits = model._npu_logits(cpu_h)
    cpu_logits = _cpu_mm(cpu_h, model.logits_W.T)
    diff(npu_logits.reshape(1, -1), cpu_logits.reshape(1, -1)[:, :len(npu_logits)],
         "Logits matmul")

    # Show what tokens come out
    suppress_tokens = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_all = suppress_tokens + [tokenizer.no_speech]
    initial_suppress = suppress_all + tokenizer.encode(' ') + [tokenizer.eot]

    cpu_logits_flat = cpu_logits.flatten()
    cpu_logits_flat[initial_suppress] = -np.inf
    cpu_token = int(np.argmax(cpu_logits_flat))

    npu_logits_flat = npu_logits.flatten()
    npu_logits_flat[initial_suppress] = -np.inf
    npu_token = int(np.argmax(npu_logits_flat))

    print(f"\n  CPU first token: {cpu_token} = '{tokenizer.decode([cpu_token])}'")
    print(f"  NPU first token: {npu_token} = '{tokenizer.decode([npu_token])}'")

    # Continue decoding a few more tokens with CPU
    print("\n--- CPU decode (first 10 tokens) ---")
    decoded = [cpu_token]
    for tok_step in range(9):
        pos = len(initial_prompt) + len(decoded) - 1
        x = model.token_embed[decoded[-1]:decoded[-1] + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)

        for li in range(N_TEXT_LAYER):
            x = _bisect_decoder_layer(model, li, x, kv_cache_cpu,
                                       cpu_cross_k, cpu_cross_v,
                                       pos, verbose=False)

        h = _cpu_ln(x, model.dec_final_ln_w, model.dec_final_ln_b)
        logits = _cpu_mm(h, model.logits_W.T).flatten()
        logits[suppress_all] = -np.inf

        speech_token = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[speech_token]:
            print("  [EOT]")
            break
        decoded.append(speech_token)

    print(f"  CPU decoded: '{tokenizer.decode(decoded)}'")


def _bisect_decoder_layer(model, li, x, kv_cache, cross_k, cross_v,
                           step, verbose=False):
    """Run one decoder layer on CPU, with NPU comparison if verbose."""
    dw = model._dec_weights[li]
    prefix = f"  Dec L{li}" if verbose else None

    # Self-attention
    ln = _cpu_ln(x, dw['sa_ln_w'], dw['sa_ln_b'])
    if verbose:
        npu_ln = model._npu_ln(model._dec_ln, ('dec_sa_ln', li), x, 1, D)
        diff(npu_ln, ln, f"{prefix} SA LN")

    q = _cpu_mm(ln, dw['sa_W_q'], dw['sa_b_q'])
    k_new = _cpu_mm(ln, dw['sa_W_k'])
    v_new = _cpu_mm(ln, dw['sa_W_v'], dw['sa_b_v'])

    if verbose:
        npu_q = model._npu_mm(model._dec_mm_bias, ('dec_sa_q', li), ln, 1, D)
        diff(npu_q, q, f"{prefix} SA Q")
        npu_k = model._npu_mm(model._dec_mm_nobias, ('dec_sa_k', li), ln, 1, D)
        diff(npu_k, k_new, f"{prefix} SA K")

    # KV cache
    k_cache, v_cache = kv_cache[li]
    if k_cache is None:
        k_cache, v_cache = k_new, v_new
    else:
        k_cache = np.concatenate([k_cache, k_new], axis=0)
        v_cache = np.concatenate([v_cache, v_new], axis=0)
    kv_cache[li] = (k_cache, v_cache)

    # Self-SDPA
    S_k = k_cache.shape[0]
    attn = _cpu_sdpa(q, k_cache, v_cache)
    if verbose:
        npu_attn = model._npu_sdpa(1, S_k, q, k_cache, v_cache)
        diff(npu_attn, attn, f"{prefix} Self-SDPA (S_k={S_k})")

    o = _cpu_mm(attn, dw['sa_W_o'], dw['sa_b_o'])
    x = (o.astype(np.float32) + x.astype(np.float32)).astype(np.float16)

    # Cross-attention
    cross_ln = _cpu_ln(x, dw['ca_ln_w'], dw['ca_ln_b'])
    cross_q = _cpu_mm(cross_ln, dw['ca_W_q'], dw['ca_b_q'])

    if verbose:
        npu_cq = model._npu_mm(model._dec_mm_bias, ('dec_ca_q', li), cross_ln, 1, D)
        diff(npu_cq, cross_q, f"{prefix} CA Q")

    cross_attn = _cpu_sdpa(cross_q, cross_k[li], cross_v[li])
    if verbose:
        npu_ca = model._npu_sdpa(1, ENCODER_SEQ, cross_q, cross_k[li], cross_v[li])
        diff(npu_ca, cross_attn, f"{prefix} Cross-SDPA (S_k={ENCODER_SEQ})")

    cross_o = _cpu_mm(cross_attn, dw['ca_W_o'], dw['ca_b_o'])
    x = (cross_o.astype(np.float32) + x.astype(np.float32)).astype(np.float16)

    # MLP
    mlp_ln = _cpu_ln(x, dw['mlp_ln_w'], dw['mlp_ln_b'])
    fc1 = _cpu_mm(mlp_ln, dw['W_fc1'], dw['b_fc1'])
    gelu = _cpu_gelu(fc1)
    fc2 = _cpu_mm(gelu, dw['W_fc2'], dw['b_fc2'])
    x = (fc2.astype(np.float32) + x.astype(np.float32)).astype(np.float16)

    if verbose:
        npu_fc1 = model._npu_mm(model._dec_fc1, ('dec_fc1', li), mlp_ln, 1, MLP_DIM)
        diff(npu_fc1, fc1, f"{prefix} MLP FC1")
        npu_gelu = model._npu_gelu(model._dec_gelu, fc1, 1, MLP_DIM)
        diff(npu_gelu, gelu, f"{prefix} MLP GELU")

    return x


def main():
    print("=== Whisper NPU Bisection Debug ===\n")
    model = WhisperNPU()

    # Phase 1: Encoder bisection
    cpu_encoder_output = bisect_encoder(model)

    # Phase 2: Decoder bisection (using CPU encoder output)
    bisect_decoder(model, cpu_encoder_output)

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
