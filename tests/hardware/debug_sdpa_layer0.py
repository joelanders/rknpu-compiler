#!/usr/bin/env python3
"""Debug NPU SDPA at decoder layer 0, pos=0 — compare inputs/outputs in detail."""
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
    enc = cpu_encode(mel, params)

    print("\nBuilding NPU model...")
    model = WhisperNPU()
    model.precompute_cross_kv(enc)

    tokenizer = model.tokenizer
    token_embed = params['decoder.token_embedding.weight']
    dec_pos = params['decoder.positional_embedding']
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)

    # First prefill token
    tid = initial_prompt[0]
    x = token_embed[tid:tid+1].copy()
    x = (x + dec_pos[0:1]).astype(np.float16)
    print(f"\nInput x for pos=0, token={tid}: shape={x.shape}")
    print(f"  range: [{x.min():.4f}, {x.max():.4f}]")

    # Run layer 0 step by step
    w = model._dec_weights[0]

    # LN + QKV (CPU — identical for both)
    ln = _cpu_ln(x, w['sa_ln_w'], w['sa_ln_b'])
    q = _cpu_mm(ln, w['sa_W_q'], w['sa_b_q'])
    k = _cpu_mm(ln, w['sa_W_k'])
    v = _cpu_mm(ln, w['sa_W_v'], w['sa_b_v'])

    print(f"\n  Self-attn Q: [{q.min():.4f}, {q.max():.4f}]")
    print(f"  Self-attn K: [{k.min():.4f}, {k.max():.4f}]")
    print(f"  Self-attn V: [{v.min():.4f}, {v.max():.4f}]")

    # Self-SDPA: S=1, S_k=1 — should be trivially v
    print(f"\n  Self-SDPA (S=1, S_k=1):")
    cpu_attn = _cpu_sdpa(q, k, v)
    npu_attn = model.sdpa_cache.run(1, 1, q, k, v)
    compare("self_sdpa", npu_attn, cpu_attn)
    compare("self_sdpa vs v", npu_attn, v)  # Should be identical to v

    # O proj + residual
    o_cpu = _cpu_mm(cpu_attn, w['sa_W_o'], w['sa_b_o'])
    o_npu = _cpu_mm(npu_attn, w['sa_W_o'], w['sa_b_o'])
    x_after_sa_cpu = (x.astype(np.float32) + o_cpu.astype(np.float32)).astype(np.float16)
    x_after_sa_npu = (x.astype(np.float32) + o_npu.astype(np.float32)).astype(np.float16)
    compare("x after self-attn", x_after_sa_npu, x_after_sa_cpu)

    # Cross-attention
    cross_ln_cpu = _cpu_ln(x_after_sa_cpu, w['ca_ln_w'], w['ca_ln_b'])
    cross_ln_npu = _cpu_ln(x_after_sa_npu, w['ca_ln_w'], w['ca_ln_b'])
    cross_q_cpu = _cpu_mm(cross_ln_cpu, w['ca_W_q'], w['ca_b_q'])
    cross_q_npu = _cpu_mm(cross_ln_npu, w['ca_W_q'], w['ca_b_q'])
    compare("cross Q", cross_q_npu, cross_q_cpu)

    print(f"\n  Cross-SDPA (S=1, S_k={ENCODER_SEQ}):")
    cross_k = model._cross_k[0]
    cross_v = model._cross_v[0]
    print(f"    cross_k: [{cross_k.min():.4f}, {cross_k.max():.4f}]")
    print(f"    cross_v: [{cross_v.min():.4f}, {cross_v.max():.4f}]")

    cpu_cross_attn = _cpu_sdpa(cross_q_cpu, cross_k, cross_v)
    npu_cross_attn = model.sdpa_cache.run(1, ENCODER_SEQ, cross_q_npu, cross_k, cross_v)

    # Also test: use SAME q for both
    npu_cross_attn_same_q = model.sdpa_cache.run(1, ENCODER_SEQ, cross_q_cpu, cross_k, cross_v)

    compare("cross_sdpa (diff q)", npu_cross_attn, cpu_cross_attn)
    compare("cross_sdpa (same q)", npu_cross_attn_same_q, cpu_cross_attn)

    # Continue through O+res, MLP
    cross_o_cpu = _cpu_mm(cpu_cross_attn, w['ca_W_o'], w['ca_b_o'])
    cross_o_npu = _cpu_mm(npu_cross_attn, w['ca_W_o'], w['ca_b_o'])
    x_after_cross_cpu = (x_after_sa_cpu.astype(np.float32) + cross_o_cpu.astype(np.float32)).astype(np.float16)
    x_after_cross_npu = (x_after_sa_npu.astype(np.float32) + cross_o_npu.astype(np.float32)).astype(np.float16)
    compare("x after cross-attn", x_after_cross_npu, x_after_cross_cpu)

    # MLP
    mlp_ln_cpu = _cpu_ln(x_after_cross_cpu, w['mlp_ln_w'], w['mlp_ln_b'])
    mlp_ln_npu = _cpu_ln(x_after_cross_npu, w['mlp_ln_w'], w['mlp_ln_b'])
    fc1_cpu = _cpu_mm(mlp_ln_cpu, w['W_fc1'], w['b_fc1'])
    fc1_npu = _cpu_mm(mlp_ln_npu, w['W_fc1'], w['b_fc1'])
    fc2_cpu = _cpu_mm(_cpu_gelu(fc1_cpu), w['W_fc2'], w['b_fc2'])
    fc2_npu = _cpu_mm(_cpu_gelu(fc1_npu), w['W_fc2'], w['b_fc2'])
    x_out_cpu = (x_after_cross_cpu.astype(np.float32) + fc2_cpu.astype(np.float32)).astype(np.float16)
    x_out_npu = (x_after_cross_npu.astype(np.float32) + fc2_npu.astype(np.float32)).astype(np.float16)
    compare("x after MLP L0", x_out_npu, x_out_cpu)

    model.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
