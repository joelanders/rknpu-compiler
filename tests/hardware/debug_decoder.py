#!/usr/bin/env python3
"""Debug decoder to find why it produces only dots."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _r,
    D, ENCODER_SEQ, N_HEADS, HEAD_DIM, N_TEXT_LAYER, MAX_DECODE_TOKENS
)

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")


def main():
    print("Loading audio...")
    audio = load_audio(AUDIO_PATH)
    mel_spec = MelSpectrogram()
    mel = mel_spec(audio)
    print(f"  Mel: {mel.shape}, range: [{mel.min():.3f}, {mel.max():.3f}]")

    print("\nBuilding model...")
    model = WhisperNPU()

    print("\nEncoding...")
    encoder_output = model.encode(mel)
    print(f"  Encoder output: {encoder_output.shape}")
    print(f"  Range: [{encoder_output.min():.4f}, {encoder_output.max():.4f}]")
    print(f"  Mean: {encoder_output.mean():.4f}, Std: {encoder_output.std():.4f}")
    print(f"  NaN: {np.isnan(encoder_output).any()}, Inf: {np.isinf(encoder_output).any()}")

    # Compare with CPU reference encode (just LN+QKV for layer 0)
    print("\nPre-computing cross K/V...")
    model.precompute_cross_kv(encoder_output)

    for i in range(N_TEXT_LAYER):
        k = model._cross_k[i]
        v = model._cross_v[i]
        print(f"  Layer {i} cross_k: range [{k.min():.3f}, {k.max():.3f}], "
              f"mean={k.mean():.4f}")
        print(f"  Layer {i} cross_v: range [{v.min():.3f}, {v.max():.3f}], "
              f"mean={v.mean():.4f}")

    tokenizer = model.tokenizer
    print(f"\nTokenizer info:")
    print(f"  sot={tokenizer.sot}, eot={tokenizer.eot}")
    print(f"  no_speech={tokenizer.no_speech}")
    print(f"  no_timestamps={tokenizer.no_timestamps}")

    sot_seq = list(tokenizer.sot_sequence_including_notimestamps)
    print(f"  Initial prompt tokens: {sot_seq}")
    for t in sot_seq:
        decoded = tokenizer.decode([t])
        print(f"    Token {t}: '{decoded}'")

    # Run decoder step by step with debug
    print("\n" + "=" * 60)
    print("Running decoder (first 10 tokens)...")
    print("=" * 60)

    suppress_tokens_sans_no_speech = [
        tokenizer.transcribe,
        tokenizer.translate,
        tokenizer.sot,
        tokenizer.sot_prev,
        tokenizer.sot_lm,
        tokenizer.no_speech,
        tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)

    suppress_tokens = suppress_tokens_sans_no_speech + [tokenizer.no_speech]
    initial_suppress_tokens = (
        suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot])

    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)

    kv_cache = [(None, None)] * N_TEXT_LAYER

    # Prefill
    for pos, token_id in enumerate(initial_prompt):
        x = model.token_embed[token_id:token_id + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)
        print(f"\nPrefill pos={pos}, token={token_id}: x range [{x.min():.3f}, {x.max():.3f}]")
        x = model._decoder_step(x, kv_cache, pos)
        print(f"  After decoder: x range [{x.min():.3f}, {x.max():.3f}]")

    # First token logits
    h = _r(model.dec_final_ln_model(x=x)["out"], 1, D)
    print(f"\nFinal LN output: range [{h.min():.4f}, {h.max():.4f}]")

    logits = model._run_logits(h)[0]
    print(f"Logits: range [{logits.min():.4f}, {logits.max():.4f}]")
    print(f"  NaN: {np.isnan(logits).any()}, Inf: {np.isinf(logits).any()}")

    # Show top-10 tokens before suppression
    top10_idx = np.argsort(logits)[::-1][:10]
    print(f"\nTop 10 tokens BEFORE suppression:")
    for idx in top10_idx:
        decoded = tokenizer.decode([idx])
        print(f"  Token {idx:6d}: logit={logits[idx]:.4f}, text='{decoded}'")

    logits[initial_suppress_tokens] = -np.inf
    top10_idx = np.argsort(logits)[::-1][:10]
    print(f"\nTop 10 tokens AFTER initial suppression:")
    for idx in top10_idx:
        decoded = tokenizer.decode([idx])
        print(f"  Token {idx:6d}: logit={logits[idx]:.4f}, text='{decoded}'")

    decoded_tokens = [int(np.argmax(logits))]
    print(f"\nFirst decoded token: {decoded_tokens[0]} = '{tokenizer.decode(decoded_tokens)}'")

    # Decode next 9 tokens
    for step in range(9):
        pos = len(initial_prompt) + len(decoded_tokens) - 1
        x = model.token_embed[decoded_tokens[-1]:decoded_tokens[-1] + 1].copy()
        x = (x + model.dec_pos_embed[pos:pos + 1]).astype(np.float16)

        x = model._decoder_step(x, kv_cache, pos)

        h = _r(model.dec_final_ln_model(x=x)["out"], 1, D)
        logits = model._run_logits(h)[0]

        logits[suppress_tokens] = -np.inf

        speech_token = int(np.argmax(logits[:tokenizer.eot]))
        eot_logprob = logits[tokenizer.eot]
        speech_logprob = logits[speech_token]

        if eot_logprob > speech_logprob:
            print(f"\n  Step {step}: EOT (eot_logprob={eot_logprob:.2f} > "
                  f"speech_logprob={speech_logprob:.2f})")
            break

        decoded_tokens.append(speech_token)
        text = tokenizer.decode([speech_token])
        print(f"  Step {step}: token={speech_token:6d}, "
              f"logit={speech_logprob:.2f}, text='{text}', "
              f"h_range=[{h.min():.3f},{h.max():.3f}]")

    print(f"\nDecoded so far: '{tokenizer.decode(decoded_tokens)}'")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
