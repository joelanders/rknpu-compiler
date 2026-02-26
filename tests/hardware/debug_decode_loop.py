#!/usr/bin/env python3
"""Trace decoder loop: NPU SDPA vs CPU SDPA, showing divergence token by token."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio,
    _cpu_ln, _cpu_mm, _cpu_gelu, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, SCALE, ENCODER_SEQ, N_TEXT_LAYER
)
from debug_full_cpu import cpu_encode

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")


def main():
    print("Loading...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}
    audio = load_audio(AUDIO_PATH)
    mel = MelSpectrogram()(audio)
    enc = cpu_encode(mel, params)

    # Build two models: one with NPU SDPA, one with CPU SDPA
    print("\nBuilding NPU model...")
    npu_model = WhisperNPU(use_cpu_sdpa=False)
    npu_model.precompute_cross_kv(enc)

    cpu_model = WhisperNPU(use_cpu_sdpa=True)
    cpu_model.precompute_cross_kv(enc)

    tokenizer = npu_model.tokenizer

    # Token suppression (same as in decode())
    suppress_sans = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_tokens = suppress_sans + [tokenizer.no_speech]
    initial_suppress = suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]

    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)

    token_embed = params['decoder.token_embedding.weight']
    dec_pos = params['decoder.positional_embedding']

    npu_kv = [(None, None)] * N_TEXT_LAYER
    cpu_kv = [(None, None)] * N_TEXT_LAYER

    # Prefill
    print(f"\nPrefill: {initial_prompt}")
    for pos, tid in enumerate(initial_prompt):
        x = token_embed[tid:tid+1].copy()
        x = (x + dec_pos[pos:pos+1]).astype(np.float16)

        npu_x = x.copy()
        cpu_x = x.copy()
        for li in range(N_TEXT_LAYER):
            npu_x = npu_model._decoder_layer(li, npu_x, npu_kv)
            cpu_x = cpu_model._decoder_layer(li, cpu_x, cpu_kv)

        diff = np.abs(npu_x.astype(np.float32) - cpu_x.astype(np.float32))
        print(f"  pos={pos}: max_diff={diff.max():.4f}")

    # Compare KV caches after prefill
    print("\nKV cache comparison after prefill:")
    for li in range(N_TEXT_LAYER):
        nk, nv = npu_kv[li]
        ck, cv = cpu_kv[li]
        k_diff = np.abs(nk.astype(np.float32) - ck.astype(np.float32)).max()
        v_diff = np.abs(nv.astype(np.float32) - cv.astype(np.float32)).max()
        print(f"  L{li}: k_diff={k_diff:.4f}, v_diff={v_diff:.4f}")

    # First token
    npu_h = _cpu_ln(npu_x, npu_model.dec_final_ln_w, npu_model.dec_final_ln_b)
    cpu_h = _cpu_ln(cpu_x, cpu_model.dec_final_ln_w, cpu_model.dec_final_ln_b)

    npu_logits = _cpu_mm(npu_h, npu_model.logits_W.T)[0].copy()
    cpu_logits = _cpu_mm(cpu_h, cpu_model.logits_W.T)[0].copy()

    npu_logits[initial_suppress] = -np.inf
    cpu_logits[initial_suppress] = -np.inf

    npu_tok = int(np.argmax(npu_logits))
    cpu_tok = int(np.argmax(cpu_logits))

    print(f"\nFirst token: NPU={npu_tok} '{tokenizer.decode([npu_tok])}', "
          f"CPU={cpu_tok} '{tokenizer.decode([cpu_tok])}'")

    npu_tokens = [npu_tok]
    cpu_tokens = [cpu_tok]

    # Auto-regressive
    print("\nDecoding (10 steps max):")
    for step in range(10):
        pos = len(initial_prompt) + len(npu_tokens) - 1

        # NPU path
        nx = token_embed[npu_tokens[-1]:npu_tokens[-1]+1].copy()
        nx = (nx + dec_pos[pos:pos+1]).astype(np.float16)
        for li in range(N_TEXT_LAYER):
            nx = npu_model._decoder_layer(li, nx, npu_kv)
        npu_h = _cpu_ln(nx, npu_model.dec_final_ln_w, npu_model.dec_final_ln_b)
        npu_logits = _cpu_mm(npu_h, npu_model.logits_W.T)[0].copy()
        npu_logits[suppress_tokens] = -np.inf
        npu_speech = int(np.argmax(npu_logits[:tokenizer.eot]))
        npu_eot = npu_logits[tokenizer.eot] > npu_logits[npu_speech]

        # CPU path
        cx = token_embed[cpu_tokens[-1]:cpu_tokens[-1]+1].copy()
        cx = (cx + dec_pos[pos:pos+1]).astype(np.float16)
        for li in range(N_TEXT_LAYER):
            cx = cpu_model._decoder_layer(li, cx, cpu_kv)
        cpu_h = _cpu_ln(cx, cpu_model.dec_final_ln_w, cpu_model.dec_final_ln_b)
        cpu_logits = _cpu_mm(cpu_h, cpu_model.logits_W.T)[0].copy()
        cpu_logits[suppress_tokens] = -np.inf
        cpu_speech = int(np.argmax(cpu_logits[:tokenizer.eot]))
        cpu_eot = cpu_logits[tokenizer.eot] > cpu_logits[cpu_speech]

        # Compare hidden states
        h_diff = np.abs(nx.astype(np.float32) - cx.astype(np.float32)).max()

        print(f"  Step {step}: NPU={npu_speech} '{tokenizer.decode([npu_speech])}' "
              f"(logit={npu_logits[npu_speech]:.2f}), "
              f"CPU={cpu_speech} '{tokenizer.decode([cpu_speech])}' "
              f"(logit={cpu_logits[cpu_speech]:.2f}), "
              f"h_diff={h_diff:.4f}")

        # Show NPU top 3
        npu_top3 = np.argsort(npu_logits.astype(np.float32))[::-1][:3]
        for idx in npu_top3:
            print(f"    NPU: {idx} '{tokenizer.decode([idx])}' = {npu_logits[idx]:.3f}")

        if npu_eot:
            print("  NPU: EOT")
            break
        npu_tokens.append(npu_speech)

        if cpu_eot:
            print("  CPU: EOT")
            break
        cpu_tokens.append(cpu_speech)

    print(f"\nNPU: {tokenizer.decode(npu_tokens)}")
    print(f"CPU: {tokenizer.decode(cpu_tokens)}")

    npu_model.close()
    cpu_model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
