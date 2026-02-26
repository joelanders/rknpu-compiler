#!/usr/bin/env python3
"""Compare NPU vs CPU decoder step by step for the first decode step."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from run_whisper_npu import (
    WhisperNPU, MelSpectrogram, load_audio, _r,
    D, ENCODER_SEQ, N_HEADS, HEAD_DIM, N_TEXT_LAYER, MLP_DIM
)
from debug_full_cpu import cpu_ln, cpu_mm, cpu_gelu, cpu_sdpa, cpu_encode

REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")
AUDIO_PATH = os.path.join(REF_DIR, "assets", "asknot.wav")


def compare(name, npu, cpu):
    diff = np.abs(npu.astype(np.float32) - cpu.astype(np.float32))
    print(f"  {name}: max_diff={diff.max():.4f}, mean_diff={diff.mean():.4f}")
    print(f"    NPU: [{npu.min():.4f}, {npu.max():.4f}]")
    print(f"    CPU: [{cpu.min():.4f}, {cpu.max():.4f}]")


def main():
    print("Loading...")
    raw = np.load(WEIGHTS_FILE)
    params = {k.split('/')[-1]: v for k, v in raw.items()
              if k.startswith('params/')}

    audio = load_audio(AUDIO_PATH)
    mel = MelSpectrogram()(audio)

    # CPU encoder output
    print("CPU Encode...")
    cpu_enc = cpu_encode(mel, params)

    # Build NPU model
    print("Building NPU model...")
    model = WhisperNPU()

    # Pre-compute cross K/V using CPU encoder output
    model.precompute_cross_kv(cpu_enc)

    # Also compute CPU cross K/V for comparison
    cpu_cross_k = []
    cpu_cross_v = []
    for i in range(N_TEXT_LAYER):
        pf = f'decoder.blocks.{i}'
        ck = cpu_mm(cpu_enc, params[f'{pf}.cross_attn.key.weight'].T.copy().astype(np.float16))
        cv = cpu_mm(cpu_enc, params[f'{pf}.cross_attn.value.weight'].T.copy().astype(np.float16),
                    params[f'{pf}.cross_attn.value.bias'].astype(np.float16))
        cpu_cross_k.append(ck)
        cpu_cross_v.append(cv)

    # Compare cross K/V
    print("\nCross K/V comparison:")
    for i in range(N_TEXT_LAYER):
        compare(f"cross_k[{i}]", model._cross_k[i], cpu_cross_k[i])
        compare(f"cross_v[{i}]", model._cross_v[i], cpu_cross_v[i])

    tokenizer = model.tokenizer
    token_embed = params['decoder.token_embedding.weight']
    dec_pos = params['decoder.positional_embedding']
    initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)

    # Run prefill step by step, comparing NPU vs CPU
    npu_kv_cache = [(None, None)] * N_TEXT_LAYER
    cpu_kv_cache = [(None, None)] * N_TEXT_LAYER

    print(f"\nPrefill (initial prompt: {initial_prompt})...")

    npu_x = None
    cpu_x = None

    for pos, tid in enumerate(initial_prompt):
        x_in = token_embed[tid:tid+1].copy()
        x_in = (x_in + dec_pos[pos:pos+1]).astype(np.float16)

        print(f"\n--- Prefill pos={pos}, token={tid} ---")
        print(f"  Input x: [{x_in.min():.4f}, {x_in.max():.4f}]")

        # NPU decoder step
        npu_x = x_in.copy()
        cpu_x = x_in.copy()

        for layer_idx in range(N_TEXT_LAYER):
            pf = f'decoder.blocks.{layer_idx}'
            print(f"\n  Layer {layer_idx}:")

            # === Self-attention ===
            # CPU
            ln_w = params[f'{pf}.attn_ln.weight'].astype(np.float16)
            ln_b = params[f'{pf}.attn_ln.bias'].astype(np.float16)
            cpu_ln_out = cpu_ln(cpu_x, ln_w, ln_b)
            cpu_q = cpu_mm(cpu_ln_out, params[f'{pf}.attn.query.weight'].T.copy().astype(np.float16),
                           params[f'{pf}.attn.query.bias'].astype(np.float16))
            cpu_k = cpu_mm(cpu_ln_out, params[f'{pf}.attn.key.weight'].T.copy().astype(np.float16))
            cpu_v = cpu_mm(cpu_ln_out, params[f'{pf}.attn.value.weight'].T.copy().astype(np.float16),
                           params[f'{pf}.attn.value.bias'].astype(np.float16))

            # NPU
            model.dec_self_ln_qkv_model.restore_weight_region(
                model._dec_self_ln_qkv_snaps[layer_idx])
            npu_qkv = model.dec_self_ln_qkv_model(x=npu_x)
            npu_q = _r(npu_qkv["q"], 1, D)
            npu_k = _r(npu_qkv["k"], 1, D)
            npu_v = _r(npu_qkv["v"], 1, D)

            compare("  self Q", npu_q, cpu_q)
            compare("  self K", npu_k, cpu_k)

            # KV cache update (both)
            cpu_kc, cpu_vc = cpu_kv_cache[layer_idx]
            npu_kc, npu_vc = npu_kv_cache[layer_idx]
            if cpu_kc is None:
                cpu_kc, cpu_vc = cpu_k, cpu_v
                npu_kc, npu_vc = npu_k, npu_v
            else:
                cpu_kc = np.concatenate([cpu_kc, cpu_k], axis=0)
                cpu_vc = np.concatenate([cpu_vc, cpu_v], axis=0)
                npu_kc = np.concatenate([npu_kc, npu_k], axis=0)
                npu_vc = np.concatenate([npu_vc, npu_v], axis=0)
            cpu_kv_cache[layer_idx] = (cpu_kc, cpu_vc)
            npu_kv_cache[layer_idx] = (npu_kc, npu_vc)

            S_k = cpu_kc.shape[0]

            # Self-SDPA
            cpu_attn = cpu_sdpa(cpu_q, cpu_kc, cpu_vc)

            npu_sdpa = model.dec_self_sdpa_cache.get(1, S_k)
            npu_sdpa.write_input("q", npu_q.reshape(1, 1, D))
            npu_sdpa.write_input("k", npu_kc.reshape(1, S_k, D))
            npu_sdpa.write_input("v", npu_vc.reshape(1, S_k, D))
            npu_sdpa.execute()
            npu_attn = _r(npu_sdpa.read_output("out"), 1, D)

            compare("  self SDPA", npu_attn, cpu_attn)

            # O + residual
            W_o = params[f'{pf}.attn.out.weight'].T.copy().astype(np.float16)
            b_o = params[f'{pf}.attn.out.bias'].astype(np.float16)
            cpu_o = cpu_mm(cpu_attn, W_o, b_o)
            cpu_x = (cpu_x.astype(np.float32) + cpu_o.astype(np.float32)).astype(np.float16)

            model.dec_self_o_res_model.restore_weight_region(
                model._dec_self_o_res_snaps[layer_idx])
            npu_x = _r(model.dec_self_o_res_model(
                attn_out=npu_attn, x_res=npu_x)["out"], 1, D)

            compare("  self O+res", npu_x, cpu_x)

            # === Cross-attention ===
            cpu_cross_ln = cpu_ln(cpu_x, params[f'{pf}.cross_attn_ln.weight'].astype(np.float16),
                                   params[f'{pf}.cross_attn_ln.bias'].astype(np.float16))
            cpu_cross_q = cpu_mm(cpu_cross_ln,
                                  params[f'{pf}.cross_attn.query.weight'].T.copy().astype(np.float16),
                                  params[f'{pf}.cross_attn.query.bias'].astype(np.float16))

            model.dec_cross_ln_q_model.restore_weight_region(
                model._dec_cross_ln_q_snaps[layer_idx])
            npu_cross_q = _r(model.dec_cross_ln_q_model(x=npu_x)["q"], 1, D)

            compare("  cross Q", npu_cross_q, cpu_cross_q)

            # Cross-SDPA
            cpu_cross_attn = cpu_sdpa(cpu_cross_q, cpu_cross_k[layer_idx], cpu_cross_v[layer_idx])

            model.dec_cross_sdpa_model.write_input("q", npu_cross_q.reshape(1, 1, D))
            model.dec_cross_sdpa_model.write_input("k", model._cross_k[layer_idx].reshape(1, ENCODER_SEQ, D))
            model.dec_cross_sdpa_model.write_input("v", model._cross_v[layer_idx].reshape(1, ENCODER_SEQ, D))
            model.dec_cross_sdpa_model.execute()
            npu_cross_attn = _r(model.dec_cross_sdpa_model.read_output("out"), 1, D)

            compare("  cross SDPA", npu_cross_attn, cpu_cross_attn)

            # Cross O + residual
            cpu_cross_o = cpu_mm(cpu_cross_attn,
                                  params[f'{pf}.cross_attn.out.weight'].T.copy().astype(np.float16),
                                  params[f'{pf}.cross_attn.out.bias'].astype(np.float16))
            cpu_x = (cpu_x.astype(np.float32) + cpu_cross_o.astype(np.float32)).astype(np.float16)

            model.dec_cross_o_res_model.restore_weight_region(
                model._dec_cross_o_res_snaps[layer_idx])
            npu_x = _r(model.dec_cross_o_res_model(
                attn_out=npu_cross_attn, x_res=npu_x)["out"], 1, D)

            compare("  cross O+res", npu_x, cpu_x)

            # === MLP ===
            cpu_mlp_ln = cpu_ln(cpu_x, params[f'{pf}.mlp_ln.weight'].astype(np.float16),
                                 params[f'{pf}.mlp_ln.bias'].astype(np.float16))
            cpu_fc1 = cpu_mm(cpu_mlp_ln, params[f'{pf}.mlp.0.weight'].T.copy().astype(np.float16),
                             params[f'{pf}.mlp.0.bias'].astype(np.float16))
            cpu_fc2 = cpu_mm(cpu_gelu(cpu_fc1),
                             params[f'{pf}.mlp.2.weight'].T.copy().astype(np.float16),
                             params[f'{pf}.mlp.2.bias'].astype(np.float16))
            cpu_x = (cpu_x.astype(np.float32) + cpu_fc2.astype(np.float32)).astype(np.float16)

            model.dec_mlp_model.restore_weight_region(model._dec_mlp_snaps[layer_idx])
            npu_x = _r(model.dec_mlp_model(x=npu_x, x_res=npu_x)["out"], 1, D)

            compare("  MLP out", npu_x, cpu_x)

    # Final LN + logits
    print(f"\n{'='*60}")
    print("Final LN + logits")
    print(f"{'='*60}")

    cpu_h = cpu_ln(cpu_x, params['decoder.ln.weight'].astype(np.float16),
                    params['decoder.ln.bias'].astype(np.float16))
    npu_h = _r(model.dec_final_ln_model(x=npu_x)["out"], 1, D)
    compare("final LN", npu_h, cpu_h)

    cpu_logits = (cpu_h.astype(np.float32) @ token_embed.astype(np.float32).T).astype(np.float16)[0]
    npu_logits = model._run_logits(npu_h)[0]
    compare("logits", npu_logits, cpu_logits)

    # Show top tokens
    print("\nCPU top 5:")
    for idx in np.argsort(cpu_logits.astype(np.float32))[::-1][:5]:
        print(f"  {idx}: {cpu_logits[idx]:.3f} = '{tokenizer.decode([idx])}'")
    print("NPU top 5:")
    for idx in np.argsort(npu_logits.astype(np.float32))[::-1][:5]:
        print(f"  {idx}: {npu_logits[idx]:.3f} = '{tokenizer.decode([idx])}'")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
