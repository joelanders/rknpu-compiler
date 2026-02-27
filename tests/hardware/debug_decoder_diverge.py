#!/usr/bin/env python3
"""Debug decoder divergence: compare NPU vs CPU at each decoder step."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    N_VOCAB, MAX_DECODE_TOKENS, SCALE, NPU_MAX_N, DEFAULT_AUDIO
)


def cpu_decoder_layer(li, x, kv_cache, cross_k, cross_v, dec_weights):
    """CPU reference for one decoder layer."""
    dw = dec_weights[li]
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


def cpu_decoder_step(x, kv_cache, cross_k, cross_v, dec_weights):
    """CPU reference for full decoder step."""
    for li in range(N_TEXT_LAYER):
        x = cpu_decoder_layer(li, x, kv_cache, cross_k, cross_v, dec_weights)
    return x


def cpu_logits(h, logits_W):
    """CPU logits: h [1, D] @ W [N_VOCAB, D].T → [N_VOCAB]."""
    return (h.astype(np.float32) @ logits_W.astype(np.float32).T).flatten()


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    print(f"Mel: {mel.shape}")

    model = WhisperNPU()
    encoder_output = model.encode(mel)
    model.precompute_cross_kv(encoder_output)

    # CPU cross K/V using NPU encoder output
    cpu_cross_k = [None] * N_TEXT_LAYER
    cpu_cross_v = [None] * N_TEXT_LAYER
    for i in range(N_TEXT_LAYER):
        dw = model._dec_weights[i]
        cpu_cross_k[i] = _cpu_mm(encoder_output, dw['ca_W_k'])
        cpu_cross_v[i] = _cpu_mm(encoder_output, dw['ca_W_v'], dw['ca_b_v'])

    # Compare cross K/V
    for i in range(N_TEXT_LAYER):
        npu_k = model._cross_k[i]
        npu_v = model._cross_v[i]
        cpu_k = cpu_cross_k[i]
        cpu_v = cpu_cross_v[i]
        print(f"  Cross K[{i}] max_diff: {np.max(np.abs(npu_k.astype(np.float32) - cpu_k.astype(np.float32))):.4f}")
        print(f"  Cross V[{i}] max_diff: {np.max(np.abs(npu_v.astype(np.float32) - cpu_v.astype(np.float32))):.4f}")

    tokenizer = model.tokenizer
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    print(f"\nInitial prompt ({len(initial_prompt)} tokens): {initial_prompt}")

    suppress_tokens_sans_no_speech = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_tokens = suppress_tokens_sans_no_speech + [tokenizer.no_speech]
    initial_suppress_tokens = (
        suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot])

    npu_kv = [(None, None)] * N_TEXT_LAYER
    cpu_kv = [(None, None)] * N_TEXT_LAYER

    # Prefill
    for pos, token_id in enumerate(initial_prompt):
        x_npu = model.token_embed[token_id:token_id + 1].copy()
        x_npu = (x_npu + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x_cpu = x_npu.copy()

        # NPU step
        x_npu = model._decoder_step(x_npu, npu_kv)
        # CPU step
        x_cpu = cpu_decoder_step(x_cpu, cpu_kv, cpu_cross_k, cpu_cross_v, model._dec_weights)

        diff = np.max(np.abs(x_npu.astype(np.float32) - x_cpu.astype(np.float32)))
        print(f"  Prefill pos={pos} tok={token_id}: NPU-CPU max_diff={diff:.4f}  "
              f"NPU range=[{x_npu.min():.3f},{x_npu.max():.3f}]  "
              f"CPU range=[{x_cpu.min():.3f},{x_cpu.max():.3f}]")

    # First token logits
    h_npu = model._npu_ln(model._dec_ln, 'dec_final_ln', x_npu, 1, D)
    logits_npu = model._npu_logits(h_npu)
    logits_npu[initial_suppress_tokens] = -np.inf

    h_cpu = _cpu_ln(x_cpu, model.dec_final_ln_w, model.dec_final_ln_b)
    logits_cpu = cpu_logits(h_cpu, model.logits_W)
    logits_cpu[initial_suppress_tokens] = -np.inf

    tok_npu = int(np.argmax(logits_npu))
    tok_cpu = int(np.argmax(logits_cpu))
    print(f"\n  First token: NPU={tok_npu} ({tokenizer.decode([tok_npu])!r}), "
          f"CPU={tok_cpu} ({tokenizer.decode([tok_cpu])!r})")

    # Autoregressive decode — track BOTH paths independently
    npu_tokens = [tok_npu]
    cpu_tokens = [tok_cpu]

    for step in range(20):  # First 20 tokens
        pos = len(initial_prompt) + step

        # NPU path
        x_npu = model.token_embed[npu_tokens[-1]:npu_tokens[-1] + 1].copy()
        x_npu = (x_npu + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x_npu = model._decoder_step(x_npu, npu_kv)
        h_npu = model._npu_ln(model._dec_ln, 'dec_final_ln', x_npu, 1, D)
        logits_npu = model._npu_logits(h_npu)
        logits_npu[suppress_tokens] = -np.inf
        speech_npu = int(np.argmax(logits_npu[:tokenizer.eot]))
        if logits_npu[tokenizer.eot] > logits_npu[speech_npu]:
            print(f"  Step {step+1}: NPU=EOT")
            break
        npu_tokens.append(speech_npu)

        # CPU path
        x_cpu = model.token_embed[cpu_tokens[-1]:cpu_tokens[-1] + 1].copy()
        x_cpu = (x_cpu + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        x_cpu = cpu_decoder_step(x_cpu, cpu_kv, cpu_cross_k, cpu_cross_v, model._dec_weights)
        h_cpu = _cpu_ln(x_cpu, model.dec_final_ln_w, model.dec_final_ln_b)
        logits_cpu = cpu_logits(h_cpu, model.logits_W)
        logits_cpu[suppress_tokens] = -np.inf
        speech_cpu = int(np.argmax(logits_cpu[:tokenizer.eot]))
        if logits_cpu[tokenizer.eot] > logits_cpu[speech_cpu]:
            cpu_tokens.append(-1)  # mark EOT
        else:
            cpu_tokens.append(speech_cpu)

        # Compare hidden states
        diff = np.max(np.abs(x_npu.astype(np.float32) - x_cpu.astype(np.float32)))
        print(f"  Step {step+1} pos={pos}: "
              f"NPU={speech_npu}({tokenizer.decode([speech_npu])!r}) "
              f"CPU={speech_cpu}({tokenizer.decode([speech_cpu])!r}) "
              f"hidden_diff={diff:.4f} "
              f"NPU_range=[{x_npu.min():.2f},{x_npu.max():.2f}] "
              f"CPU_range=[{x_cpu.min():.2f},{x_cpu.max():.2f}]")

    print(f"\n  NPU decoded: {tokenizer.decode(npu_tokens)!r}")
    print(f"  CPU decoded: {tokenizer.decode(cpu_tokens)!r}")

    model.close()

if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
