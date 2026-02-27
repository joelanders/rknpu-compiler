#!/usr/bin/env python3
"""Check logit margins at the divergence point (step 3).

Compares token logits from CPU vs NPU encoder to see how close the decision is.
"""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu,
    _cpu_sdpa, _r, D, N_HEADS, HEAD_DIM, MLP_DIM, ENCODER_SEQ, N_TEXT_LAYER,
    SCALE, DEFAULT_AUDIO
)
from tests.hardware.debug_decoder_tokens import cpu_encoder, cpu_decoder_step


def main():
    audio = load_audio(DEFAULT_AUDIO)
    mel = MelSpectrogram()(audio)
    model = WhisperNPU()
    tokenizer = model.tokenizer

    enc_cpu = cpu_encoder(model, mel)
    enc_npu = model.encode(mel)

    # Prepare cross K/V for CPU decoder with both encoders
    cross_k_cpu, cross_v_cpu = [], []
    cross_k_npu, cross_v_npu = [], []
    for i in range(N_TEXT_LAYER):
        dw = model._dec_weights[i]
        cross_k_cpu.append(_cpu_mm(enc_cpu, dw['ca_W_k']))
        cross_v_cpu.append(_cpu_mm(enc_cpu, dw['ca_W_v'], dw['ca_b_v']))
        cross_k_npu.append(_cpu_mm(enc_npu, dw['ca_W_k']))
        cross_v_npu.append(_cpu_mm(enc_npu, dw['ca_W_v'], dw['ca_b_v']))

    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    suppress_tokens = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens) + [tokenizer.no_speech]

    # Run both decoders through prefill + 3 tokens
    kv_cpu = [(None, None)] * N_TEXT_LAYER
    kv_npu = [(None, None)] * N_TEXT_LAYER

    for pos, tid in enumerate(initial_prompt):
        x = model.token_embed[tid:tid+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x_cpu = cpu_decoder_step(model, x.copy(), kv_cpu, cross_k_cpu, cross_v_cpu)
        x_npu = cpu_decoder_step(model, x.copy(), kv_npu, cross_k_npu, cross_v_npu)

    # Step 1 logits
    h_cpu = _cpu_ln(x_cpu, model.dec_final_ln_w, model.dec_final_ln_b)
    h_npu = _cpu_ln(x_npu, model.dec_final_ln_w, model.dec_final_ln_b)
    logits_cpu = (h_cpu.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
    logits_npu = (h_npu.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()

    logits_cpu[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf
    logits_npu[suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]] = -np.inf

    tok1_cpu = int(np.argmax(logits_cpu))
    tok1_npu = int(np.argmax(logits_npu))
    print(f"Step 1: CPU={tok1_cpu} '{tokenizer.decode([tok1_cpu])}' "
          f"NPU={tok1_npu} '{tokenizer.decode([tok1_npu])}'")

    # Continue with the token each picked
    for step in range(2, 6):
        # CPU path
        pos = len(initial_prompt) + step - 2
        x = model.token_embed[tok1_cpu:tok1_cpu+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x_cpu = cpu_decoder_step(model, x, kv_cpu, cross_k_cpu, cross_v_cpu)
        h_cpu = _cpu_ln(x_cpu, model.dec_final_ln_w, model.dec_final_ln_b)
        logits_cpu = (h_cpu.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
        logits_cpu[suppress_tokens] = -np.inf

        # NPU path
        x = model.token_embed[tok1_npu:tok1_npu+1].copy()
        x = (x + model.dec_pos_embed[pos:pos+1]).astype(np.float16)
        x_npu = cpu_decoder_step(model, x, kv_npu, cross_k_npu, cross_v_npu)
        h_npu = _cpu_ln(x_npu, model.dec_final_ln_w, model.dec_final_ln_b)
        logits_npu = (h_npu.astype(np.float32) @ model.logits_W.T.astype(np.float32)).flatten()
        logits_npu[suppress_tokens] = -np.inf

        tok1_cpu = int(np.argmax(logits_cpu[:tokenizer.eot]))
        tok1_npu = int(np.argmax(logits_npu[:tokenizer.eot]))

        # Show top-5 for both
        top5_cpu = np.argsort(logits_cpu)[::-1][:5]
        top5_npu = np.argsort(logits_npu)[::-1][:5]

        print(f"\nStep {step}: CPU='{tokenizer.decode([tok1_cpu])}' NPU='{tokenizer.decode([tok1_npu])}'")
        print(f"  CPU top-5:")
        for t in top5_cpu:
            print(f"    {t:6d} '{tokenizer.decode([t]):12s}' logit={logits_cpu[t]:8.3f}")
        print(f"  NPU top-5:")
        for t in top5_npu:
            print(f"    {t:6d} '{tokenizer.decode([t]):12s}' logit={logits_npu[t]:8.3f}")

        # Check: what's the margin between top-1 and top-2?
        sorted_cpu = np.sort(logits_cpu[logits_cpu > -np.inf])[::-1]
        sorted_npu = np.sort(logits_npu[logits_npu > -np.inf])[::-1]
        print(f"  CPU margin (1st-2nd): {sorted_cpu[0] - sorted_cpu[1]:.3f}")
        print(f"  NPU margin (1st-2nd): {sorted_npu[0] - sorted_npu[1]:.3f}")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
