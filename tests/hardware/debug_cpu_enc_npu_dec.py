#!/usr/bin/env python3
"""Test: CPU encoder + NPU decoder to verify decoder works correctly."""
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
SCALE = 1.0 / np.sqrt(64.0)


def cpu_ln(x, w, b):
    x32 = x.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = x32.var(axis=-1, keepdims=True)
    return ((x32 - mean) / np.sqrt(var + 1e-5) * w.astype(np.float32)
            + b.astype(np.float32)).astype(np.float16)


def cpu_matmul(A, B, bias=None):
    C = A.astype(np.float32) @ B.astype(np.float32)
    if bias is not None:
        C = C + bias.astype(np.float32)
    return C.astype(np.float16)


def cpu_gelu(x):
    x32 = x.astype(np.float32)
    return (x32 * (1.0 / (1.0 + np.exp(-1.702 * x32)))).astype(np.float16)


def cpu_sdpa(q, k, v):
    S = q.shape[0]
    q3 = q.reshape(1, S, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.float32)
    k3 = k.reshape(1, S, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.float32)
    v3 = v.reshape(1, S, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3).astype(np.float32)
    scores = q3 @ k3.transpose(0, 1, 3, 2) * SCALE
    attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = attn / attn.sum(axis=-1, keepdims=True)
    out = attn @ v3
    return out.transpose(0, 2, 1, 3).reshape(S, D).astype(np.float16)


def cpu_encode(mel, params):
    """Full CPU encoder."""
    t0 = time.perf_counter()

    # Conv1
    conv1_w = params['encoder.conv1.weight']
    conv1_W = np.concatenate([conv1_w[:, :, i].T for i in range(3)], axis=0).copy()
    conv1_bias = params['encoder.conv1.bias']
    N_mel = mel.shape[0]
    padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
    conv1_in = np.concatenate([padded[0:N_mel], padded[1:N_mel+1], padded[2:N_mel+2]],
                               axis=1).astype(np.float16)
    x = cpu_gelu(cpu_matmul(conv1_in, conv1_W.astype(np.float16),
                             conv1_bias.astype(np.float16)))

    # Conv2
    conv2_w = params['encoder.conv2.weight']
    conv2_W = np.concatenate([conv2_w[:, :, i].T for i in range(3)], axis=0).copy()
    conv2_bias = params['encoder.conv2.bias']
    padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
    N2 = x.shape[0]
    conv2_in = np.concatenate([padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]],
                               axis=1).astype(np.float16)
    x = cpu_gelu(cpu_matmul(conv2_in, conv2_W.astype(np.float16),
                             conv2_bias.astype(np.float16)))

    # Pos add
    pos = params['encoder.positional_embedding'][:ENCODER_SEQ].astype(np.float16)
    x = (x.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)

    # 4 encoder layers
    for i in range(N_AUDIO_LAYER):
        prefix = f'encoder.blocks.{i}'
        ln_w = params[f'{prefix}.attn_ln.weight'].astype(np.float16)
        ln_b = params[f'{prefix}.attn_ln.bias'].astype(np.float16)
        W_q = params[f'{prefix}.attn.query.weight'].T.copy().astype(np.float16)
        W_k = params[f'{prefix}.attn.key.weight'].T.copy().astype(np.float16)
        W_v = params[f'{prefix}.attn.value.weight'].T.copy().astype(np.float16)
        b_q = params[f'{prefix}.attn.query.bias'].astype(np.float16)
        b_v = params[f'{prefix}.attn.value.bias'].astype(np.float16)
        W_o = params[f'{prefix}.attn.out.weight'].T.copy().astype(np.float16)
        b_o = params[f'{prefix}.attn.out.bias'].astype(np.float16)

        ln_out = cpu_ln(x, ln_w, ln_b)
        q = cpu_matmul(ln_out, W_q, b_q)
        k = cpu_matmul(ln_out, W_k)
        v = cpu_matmul(ln_out, W_v, b_v)

        attn_out = cpu_sdpa(q, k, v)

        o = cpu_matmul(attn_out, W_o, b_o)
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

        # MLP
        mlp_ln_w = params[f'{prefix}.mlp_ln.weight'].astype(np.float16)
        mlp_ln_b = params[f'{prefix}.mlp_ln.bias'].astype(np.float16)
        W_fc1 = params[f'{prefix}.mlp.0.weight'].T.copy().astype(np.float16)
        b_fc1 = params[f'{prefix}.mlp.0.bias'].astype(np.float16)
        W_fc2 = params[f'{prefix}.mlp.2.weight'].T.copy().astype(np.float16)
        b_fc2 = params[f'{prefix}.mlp.2.bias'].astype(np.float16)

        mlp_ln = cpu_ln(x, mlp_ln_w, mlp_ln_b)
        fc1 = cpu_matmul(mlp_ln, W_fc1, b_fc1)
        gelu_out = cpu_gelu(fc1)
        fc2 = cpu_matmul(gelu_out, W_fc2, b_fc2)
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

    # Final LN
    final_ln_w = params['encoder.ln_post.weight'].astype(np.float16)
    final_ln_b = params['encoder.ln_post.bias'].astype(np.float16)
    x = cpu_ln(x, final_ln_w, final_ln_b)

    enc_ms = (time.perf_counter() - t0) * 1000
    print(f"  CPU encoder: {x.shape} in {enc_ms:.0f}ms")
    print(f"  Range: [{x.min():.4f}, {x.max():.4f}]")
    return x


def main():
    from run_whisper_npu import (
        WhisperNPU, MelSpectrogram, load_audio, _r,
        N_TEXT_LAYER, MAX_DECODE_TOKENS,
    )

    print("Loading...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}

    audio = load_audio(AUDIO_PATH)
    mel_spec = MelSpectrogram()
    mel = mel_spec(audio)
    print(f"  Mel: {mel.shape}")

    # CPU encoder
    print("\nCPU Encode:")
    cpu_enc = cpu_encode(mel, params)

    # Build NPU model (for decoder)
    print("\nBuilding NPU model...")
    model = WhisperNPU()

    # Use CPU encoder output for cross K/V
    print("\nPre-computing cross K/V with CPU encoder output...")
    model.precompute_cross_kv(cpu_enc)

    for i in range(N_TEXT_LAYER):
        k = model._cross_k[i]
        v = model._cross_v[i]
        print(f"  L{i} cross_k: [{k.min():.3f}, {k.max():.3f}]")

    # Run decoder with CPU encoder output
    print("\nDecoding...")
    tokenizer = model.tokenizer
    tokens = model.decode(mel, cpu_enc)
    text = tokenizer.decode(tokens)

    print(f"\n{'=' * 60}")
    print(f"  Transcription: {text}")
    print(f"{'=' * 60}")
    print(f"  Tokens: {len(tokens)}")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
