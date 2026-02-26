#!/usr/bin/env python3
"""Compare hybrid (CPU matmul + NPU SDPA) vs fully CPU decoder."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _cpu_ln, _cpu_mm, _cpu_gelu, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, SCALE, ENCODER_SEQ, N_TEXT_LAYER
)
from debug_full_cpu import cpu_ln, cpu_mm, cpu_gelu, cpu_sdpa, cpu_encode, cpu_decoder_layer

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")


def compare(name, a, b):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    print(f"  {name}: max_diff={diff.max():.6f}, mean_diff={diff.mean():.6f}")
    print(f"    A: [{a.min():.4f}, {a.max():.4f}], B: [{b.min():.4f}, {b.max():.4f}]")


def main():
    print("Loading...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}

    audio = load_audio(AUDIO_PATH)
    mel = MelSpectrogram()(audio)

    # CPU encoder
    print("CPU Encode...")
    enc = cpu_encode(mel, params)
    print(f"  enc: {enc.shape}, [{enc.min():.4f}, {enc.max():.4f}]")

    # Build NPU model
    print("\nBuilding NPU model...")
    model = WhisperNPU()
    model.precompute_cross_kv(enc)

    # Also CPU cross K/V
    cpu_cross_k, cpu_cross_v = [], []
    for i in range(N_TEXT_LAYER):
        pf = f'decoder.blocks.{i}'
        ck = cpu_mm(enc, params[f'{pf}.cross_attn.key.weight'].T.copy().astype(np.float16))
        cv = cpu_mm(enc, params[f'{pf}.cross_attn.value.weight'].T.copy().astype(np.float16),
                    params[f'{pf}.cross_attn.value.bias'].astype(np.float16))
        cpu_cross_k.append(ck)
        cpu_cross_v.append(cv)

    # Compare cross K/V
    print("\nCross K/V comparison (hybrid vs CPU):")
    for i in range(N_TEXT_LAYER):
        compare(f"cross_k[{i}]", model._cross_k[i], cpu_cross_k[i])

    tokenizer = model.tokenizer
    token_embed = params['decoder.token_embedding.weight']
    dec_pos = params['decoder.positional_embedding']
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)

    # Run prefill — compare hybrid vs CPU step by step
    hybrid_kv = [(None, None)] * N_TEXT_LAYER
    cpu_kv = [(None, None)] * N_TEXT_LAYER

    print(f"\nPrefill tokens: {initial_prompt}")

    hybrid_x = None
    cpu_x = None

    for pos, tid in enumerate(initial_prompt):
        x_in = token_embed[tid:tid+1].copy()
        x_in = (x_in + dec_pos[pos:pos+1]).astype(np.float16)
        print(f"\n--- Prefill pos={pos}, token={tid} ---")

        # Hybrid: use model's _decoder_step
        hybrid_x = x_in.copy()
        for layer_idx in range(N_TEXT_LAYER):
            hybrid_x = model._decoder_layer(layer_idx, hybrid_x, hybrid_kv)

        # CPU: use debug_full_cpu's decoder layer
        cpu_x = x_in.copy()
        for layer_idx in range(N_TEXT_LAYER):
            cpu_x = cpu_decoder_layer(layer_idx, cpu_x, cpu_kv, cpu_cross_k, cpu_cross_v, params)

        compare("decoder_out", hybrid_x, cpu_x)

    # First token logits
    print("\n--- First token logits ---")
    hybrid_h = _cpu_ln(hybrid_x, model.dec_final_ln_w, model.dec_final_ln_b)
    cpu_h = cpu_ln(cpu_x, params['decoder.ln.weight'].astype(np.float16),
                    params['decoder.ln.bias'].astype(np.float16))
    compare("final_ln", hybrid_h, cpu_h)

    hybrid_logits = _cpu_mm(hybrid_h, model.logits_W.T)[0]
    cpu_logits = (cpu_h.astype(np.float32) @ token_embed.astype(np.float32).T).astype(np.float16)[0]
    compare("logits", hybrid_logits, cpu_logits)

    # Token suppression
    suppress_sans = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_tokens = suppress_sans + [tokenizer.no_speech]
    initial_suppress = suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]

    hybrid_logits_sup = hybrid_logits.copy()
    hybrid_logits_sup[initial_suppress] = -np.inf
    cpu_logits_sup = cpu_logits.copy()
    cpu_logits_sup[initial_suppress] = -np.inf

    print("\nHybrid top 5:")
    for idx in np.argsort(hybrid_logits_sup.astype(np.float32))[::-1][:5]:
        print(f"  {idx}: {hybrid_logits_sup[idx]:.3f} = '{tokenizer.decode([idx])}'")

    print("CPU top 5:")
    for idx in np.argsort(cpu_logits_sup.astype(np.float32))[::-1][:5]:
        print(f"  {idx}: {cpu_logits_sup[idx]:.3f} = '{tokenizer.decode([idx])}'")

    model.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
