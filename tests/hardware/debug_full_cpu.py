#!/usr/bin/env python3
"""Fully CPU Whisper to verify the algorithm is correct."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")

D = 384
N_HEADS = 6
HEAD_DIM = 64
MLP_DIM = 1536
N_MELS = 80
MEL_FRAMES = 3000
ENCODER_SEQ = 1500
N_AUDIO_LAYER = 4
N_TEXT_LAYER = 4
N_VOCAB = 51864
MAX_DECODE_TOKENS = 224
SCALE = 1.0 / np.sqrt(64.0)


def cpu_ln(x, w, b):
    x32 = x.astype(np.float32)
    m = x32.mean(axis=-1, keepdims=True)
    v = x32.var(axis=-1, keepdims=True)
    return ((x32 - m) / np.sqrt(v + 1e-5) * w.astype(np.float32) + b.astype(np.float32)).astype(np.float16)


def cpu_mm(A, B, bias=None):
    C = A.astype(np.float32) @ B.astype(np.float32)
    if bias is not None:
        C += bias.astype(np.float32)
    return C.astype(np.float16)


def cpu_gelu(x):
    x32 = x.astype(np.float32)
    return (x32 * (1.0 / (1.0 + np.exp(-1.702 * x32)))).astype(np.float16)


def cpu_sdpa(q, k, v, n_heads=N_HEADS):
    """q: [S, D], k: [S_k, D], v: [S_k, D] → out: [S, D]"""
    S = q.shape[0]
    S_k = k.shape[0]
    q3 = q.reshape(S, n_heads, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    k3 = k.reshape(S_k, n_heads, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    v3 = v.reshape(S_k, n_heads, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    scores = q3 @ k3.transpose(0, 2, 1) * SCALE  # [n_heads, S, S_k]
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    out = attn @ v3  # [n_heads, S, HEAD_DIM]
    return out.transpose(1, 0, 2).reshape(S, D).astype(np.float16)


def cpu_encode(mel, params):
    """Full CPU encoder."""
    # Conv1
    conv1_w = params['encoder.conv1.weight']
    conv1_W = np.concatenate([conv1_w[:, :, i].T for i in range(3)], axis=0).copy()
    N_mel = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate([padded[0:N_mel], padded[1:N_mel+1], padded[2:N_mel+2]],
                               axis=1).astype(np.float16)
    x = cpu_gelu(cpu_mm(conv1_in, conv1_W.astype(np.float16),
                         params['encoder.conv1.bias'].astype(np.float16)))

    # Conv2
    conv2_w = params['encoder.conv2.weight']
    conv2_W = np.concatenate([conv2_w[:, :, i].T for i in range(3)], axis=0).copy()
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate([padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]],
                               axis=1).astype(np.float16)
    x = cpu_gelu(cpu_mm(conv2_in, conv2_W.astype(np.float16),
                         params['encoder.conv2.bias'].astype(np.float16)))

    # Pos add
    pos = params['encoder.positional_embedding'][:ENCODER_SEQ].astype(np.float16)
    x = (x.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)

    for i in range(N_AUDIO_LAYER):
        pf = f'encoder.blocks.{i}'
        ln_out = cpu_ln(x, params[f'{pf}.attn_ln.weight'].astype(np.float16),
                         params[f'{pf}.attn_ln.bias'].astype(np.float16))
        q = cpu_mm(ln_out, params[f'{pf}.attn.query.weight'].T.copy().astype(np.float16),
                   params[f'{pf}.attn.query.bias'].astype(np.float16))
        k = cpu_mm(ln_out, params[f'{pf}.attn.key.weight'].T.copy().astype(np.float16))
        v = cpu_mm(ln_out, params[f'{pf}.attn.value.weight'].T.copy().astype(np.float16),
                   params[f'{pf}.attn.value.bias'].astype(np.float16))
        attn = cpu_sdpa(q, k, v)
        o = cpu_mm(attn, params[f'{pf}.attn.out.weight'].T.copy().astype(np.float16),
                   params[f'{pf}.attn.out.bias'].astype(np.float16))
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

        mlp_ln = cpu_ln(x, params[f'{pf}.mlp_ln.weight'].astype(np.float16),
                         params[f'{pf}.mlp_ln.bias'].astype(np.float16))
        fc1 = cpu_mm(mlp_ln, params[f'{pf}.mlp.0.weight'].T.copy().astype(np.float16),
                     params[f'{pf}.mlp.0.bias'].astype(np.float16))
        fc2 = cpu_mm(cpu_gelu(fc1), params[f'{pf}.mlp.2.weight'].T.copy().astype(np.float16),
                     params[f'{pf}.mlp.2.bias'].astype(np.float16))
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    x = cpu_ln(x, params['encoder.ln_post.weight'].astype(np.float16),
               params['encoder.ln_post.bias'].astype(np.float16))
    return x


def cpu_decoder_layer(layer_idx, x, kv_cache, cross_k, cross_v, params):
    pf = f'decoder.blocks.{layer_idx}'

    # Self-attention
    ln = cpu_ln(x, params[f'{pf}.attn_ln.weight'].astype(np.float16),
                params[f'{pf}.attn_ln.bias'].astype(np.float16))
    q_new = cpu_mm(ln, params[f'{pf}.attn.query.weight'].T.copy().astype(np.float16),
                   params[f'{pf}.attn.query.bias'].astype(np.float16))
    k_new = cpu_mm(ln, params[f'{pf}.attn.key.weight'].T.copy().astype(np.float16))
    v_new = cpu_mm(ln, params[f'{pf}.attn.value.weight'].T.copy().astype(np.float16),
                   params[f'{pf}.attn.value.bias'].astype(np.float16))

    # KV cache
    k_c, v_c = kv_cache[layer_idx]
    if k_c is None:
        k_c, v_c = k_new, v_new
    else:
        k_c = np.concatenate([k_c, k_new], axis=0)
        v_c = np.concatenate([v_c, v_new], axis=0)
    kv_cache[layer_idx] = (k_c, v_c)

    attn = cpu_sdpa(q_new, k_c, v_c)
    o = cpu_mm(attn, params[f'{pf}.attn.out.weight'].T.copy().astype(np.float16),
               params[f'{pf}.attn.out.bias'].astype(np.float16))
    x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

    # Cross-attention
    cross_ln = cpu_ln(x, params[f'{pf}.cross_attn_ln.weight'].astype(np.float16),
                       params[f'{pf}.cross_attn_ln.bias'].astype(np.float16))
    cross_q = cpu_mm(cross_ln, params[f'{pf}.cross_attn.query.weight'].T.copy().astype(np.float16),
                     params[f'{pf}.cross_attn.query.bias'].astype(np.float16))
    cross_attn = cpu_sdpa(cross_q, cross_k[layer_idx], cross_v[layer_idx])
    cross_o = cpu_mm(cross_attn, params[f'{pf}.cross_attn.out.weight'].T.copy().astype(np.float16),
                     params[f'{pf}.cross_attn.out.bias'].astype(np.float16))
    x = (x.astype(np.float32) + cross_o.astype(np.float32)).astype(np.float16)

    # MLP
    mlp_ln = cpu_ln(x, params[f'{pf}.mlp_ln.weight'].astype(np.float16),
                     params[f'{pf}.mlp_ln.bias'].astype(np.float16))
    fc1 = cpu_mm(mlp_ln, params[f'{pf}.mlp.0.weight'].T.copy().astype(np.float16),
                 params[f'{pf}.mlp.0.bias'].astype(np.float16))
    fc2 = cpu_mm(cpu_gelu(fc1), params[f'{pf}.mlp.2.weight'].T.copy().astype(np.float16),
                 params[f'{pf}.mlp.2.bias'].astype(np.float16))
    x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    return x


def main():
    from run_whisper_npu import MelSpectrogram, load_audio

    # Load tokenizer from reference
    sys.path.insert(0, REF_DIR)
    from tokenizer import get_tokenizer
    tokenizer = get_tokenizer(multilingual=False)

    print("Loading weights...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}

    audio = load_audio(AUDIO_PATH)
    mel = MelSpectrogram()(audio)
    print(f"Mel: {mel.shape}")

    print("\nCPU Encode...")
    t0 = time.perf_counter()
    enc = cpu_encode(mel, params)
    print(f"  {enc.shape} in {(time.perf_counter()-t0)*1000:.0f}ms")

    # Pre-compute cross K/V
    cross_k = []
    cross_v = []
    for i in range(N_TEXT_LAYER):
        pf = f'decoder.blocks.{i}'
        ck = cpu_mm(enc, params[f'{pf}.cross_attn.key.weight'].T.copy().astype(np.float16))
        cv = cpu_mm(enc, params[f'{pf}.cross_attn.value.weight'].T.copy().astype(np.float16),
                    params[f'{pf}.cross_attn.value.bias'].astype(np.float16))
        cross_k.append(ck)
        cross_v.append(cv)
        print(f"  cross_k[{i}]: [{ck.min():.3f}, {ck.max():.3f}]")

    # Token embedding
    token_embed = params['decoder.token_embedding.weight']
    dec_pos = params['decoder.positional_embedding']

    # Token suppression
    suppress_sans = [
        tokenizer.transcribe, tokenizer.translate,
        tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
        tokenizer.no_speech, tokenizer.no_timestamps,
    ] + list(tokenizer.non_speech_tokens)
    suppress_tokens = suppress_sans + [tokenizer.no_speech]
    initial_suppress = suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot]

    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
    print(f"\nInitial prompt: {initial_prompt}")

    kv_cache = [(None, None)] * N_TEXT_LAYER

    # Prefill
    print("\nPrefill...")
    for pos, tid in enumerate(initial_prompt):
        x = token_embed[tid:tid+1].copy()
        x = (x + dec_pos[pos:pos+1]).astype(np.float16)
        for li in range(N_TEXT_LAYER):
            x = cpu_decoder_layer(li, x, kv_cache, cross_k, cross_v, params)
        print(f"  pos={pos}, token={tid}: x=[{x.min():.3f}, {x.max():.3f}]")

    # First token
    h = cpu_ln(x, params['decoder.ln.weight'].astype(np.float16),
               params['decoder.ln.bias'].astype(np.float16))
    logits = (h.astype(np.float32) @ token_embed.astype(np.float32).T).astype(np.float16)[0]
    print(f"\nLogits range: [{logits.min():.2f}, {logits.max():.2f}]")

    top10 = np.argsort(logits.astype(np.float32))[::-1][:10]
    print("Top 10 before suppress:")
    for idx in top10:
        print(f"  {idx:6d}: {logits[idx]:.3f} = '{tokenizer.decode([idx])}'")

    logits[initial_suppress] = -np.inf
    decoded_tokens = [int(np.argmax(logits))]
    print(f"\nFirst token: {decoded_tokens[0]} = '{tokenizer.decode(decoded_tokens)}'")

    # Decode
    print("\nDecoding...")
    for step in range(50):
        pos = len(initial_prompt) + len(decoded_tokens) - 1
        x = token_embed[decoded_tokens[-1]:decoded_tokens[-1]+1].copy()
        x = (x + dec_pos[pos:pos+1]).astype(np.float16)
        for li in range(N_TEXT_LAYER):
            x = cpu_decoder_layer(li, x, kv_cache, cross_k, cross_v, params)

        h = cpu_ln(x, params['decoder.ln.weight'].astype(np.float16),
                   params['decoder.ln.bias'].astype(np.float16))
        logits = (h.astype(np.float32) @ token_embed.astype(np.float32).T).astype(np.float16)[0]
        logits[suppress_tokens] = -np.inf

        speech_tok = int(np.argmax(logits[:tokenizer.eot]))
        if logits[tokenizer.eot] > logits[speech_tok]:
            print(f"  Step {step}: EOT")
            break
        decoded_tokens.append(speech_tok)

        if step < 20:
            print(f"  Step {step}: {speech_tok} = '{tokenizer.decode([speech_tok])}'")

    text = tokenizer.decode(decoded_tokens)
    print(f"\nTranscription: {text}")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
