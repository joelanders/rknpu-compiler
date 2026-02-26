#!/usr/bin/env python3
"""In-model SDPA benchmark: CPU vs NPU attention in real Qwen3-4B inference.

Loads the full Qwen3 model, runs a short prompt to build up the KV cache,
then at various S_k targets extracts layer-0 attention inputs (q, k_cache,
v_cache after RoPE) and times both CPU and NPU attention paths.

Reports a detailed timing breakdown table + accuracy comparison.

Usage:
    python3 tests/hardware/bench_sdpa_in_model.py
    python3 tests/hardware/bench_sdpa_in_model.py --sk 8,32,128,256
    python3 tests/hardware/bench_sdpa_in_model.py -n 20 --warmup 5
"""
import argparse
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from tests.hardware.run_qwen3_npu import (
    Qwen3NPU, SDPAModelCache, _cpu_gqa_attention, MODEL_DIR,
)


def collect_attention_inputs(model, prompt_text, max_sk):
    """Run model prefill + decode to build KV cache, capture layer-0 inputs.

    Returns dict: S_k -> (q, k_cache, v_cache) as FP32 numpy arrays
    in [n_heads, seq, D] layout (same as _run_layer internal format).
    """
    from pathlib import Path
    from npu.runtime.qwen3_cli import qwen_chat_prompt

    chat_prompt = qwen_chat_prompt(prompt_text)
    input_ids = model.tokenizer.encode(chat_prompt)
    print(f"  Prompt tokens: {len(input_ids)}")

    kv_cache = [(None, None)] * model.n_layers
    eps = model.rms_norm_eps

    # Captured snapshots: S_k -> (q, k_cache, v_cache)
    captured = {}
    target_sks = set()

    # We need to run enough tokens to reach max_sk
    total_tokens_needed = max_sk
    if total_tokens_needed > len(input_ids):
        # Need some decode steps too
        decode_needed = total_tokens_needed - len(input_ids)
    else:
        decode_needed = 0

    def capture_layer0_inputs(q, k_cache, v_cache, S_k):
        """Snapshot layer-0 attention inputs."""
        captured[S_k] = (q.copy(), k_cache.copy(), v_cache.copy())

    # Run prefill
    x = None
    for pos, token_id in enumerate(input_ids):
        x = model._embed(token_id)
        for layer_idx in range(model.n_layers):
            h = _cpu_rmsnorm(x, model.norm1_weights[layer_idx], eps=eps)

            model.qkv_model.restore_weight_region(
                model._qkv_snaps[layer_idx])
            qkv = model.qkv_model(h=h)

            q = qkv["q"].reshape(
                model.n_q_heads, 1, model.head_dim).astype(np.float32)
            k = qkv["k"].reshape(
                model.n_kv_heads, 1, model.head_dim).astype(np.float32)
            v = qkv["v"].reshape(
                model.n_kv_heads, 1, model.head_dim).astype(np.float32)

            q = _cpu_head_rmsnorm(
                q, model.q_norm_weights[layer_idx], eps=eps)
            k = _cpu_head_rmsnorm(
                k, model.k_norm_weights[layer_idx], eps=eps)

            q = _apply_rope(q, model.rope_cos, model.rope_sin, pos)
            k = _apply_rope(k, model.rope_cos, model.rope_sin, pos)

            kc, vc = kv_cache[layer_idx]
            if kc is None:
                kc, vc = k, v
            else:
                kc = np.concatenate([kc, k], axis=1)
                vc = np.concatenate([vc, v], axis=1)
            kv_cache[layer_idx] = (kc, vc)

            S_k = kc.shape[1]
            if layer_idx == 0:
                capture_layer0_inputs(q, kc, vc, S_k)

            attn_out = _cpu_gqa_attention(
                q, kc, vc, model.n_kv_heads)
            attn_out_fp16 = attn_out.astype(np.float16)

            model.o_model.restore_weight_region(
                model._o_snaps[layer_idx])
            o_result = model.o_model(attn_out=attn_out_fp16)
            o = o_result["o"]

            res2 = (o.astype(np.float32) +
                    x.astype(np.float32)).astype(np.float16)
            h2 = _cpu_rmsnorm(
                res2, model.norm2_weights[layer_idx], eps=eps)

            model.gateup_model.restore_weight_region(
                model._gateup_snaps[layer_idx])
            gu = model.gateup_model(h2=h2)
            gate = np.concatenate(
                [gu["gate_lo"], gu["gate_hi"]], axis=-1)
            up = np.concatenate(
                [gu["up_lo"], gu["up_hi"]], axis=-1)
            h_mlp = _cpu_silu_mul(gate, up)

            model.down_model.restore_weight_region(
                model._down_snaps[layer_idx])
            result = model.down_model(h_mlp=h_mlp, res2=res2)
            x = result["x_out"]

        if (pos + 1) % 10 == 0:
            print(f"    Prefill {pos+1}/{len(input_ids)}")

    # Final norm + lm_head
    h_final = _cpu_rmsnorm(x, model.final_norm_weight, eps=eps)
    logits = model._lm_head(h_final)
    next_token = int(np.argmax(logits))

    print(f"  Prefill done ({len(input_ids)} tokens)")

    # Decode to reach higher S_k
    for step in range(decode_needed):
        pos = len(input_ids) + step
        x = model._embed(next_token)
        for layer_idx in range(model.n_layers):
            h = _cpu_rmsnorm(x, model.norm1_weights[layer_idx], eps=eps)

            model.qkv_model.restore_weight_region(
                model._qkv_snaps[layer_idx])
            qkv = model.qkv_model(h=h)

            q = qkv["q"].reshape(
                model.n_q_heads, 1, model.head_dim).astype(np.float32)
            k = qkv["k"].reshape(
                model.n_kv_heads, 1, model.head_dim).astype(np.float32)
            v = qkv["v"].reshape(
                model.n_kv_heads, 1, model.head_dim).astype(np.float32)

            q = _cpu_head_rmsnorm(
                q, model.q_norm_weights[layer_idx], eps=eps)
            k = _cpu_head_rmsnorm(
                k, model.k_norm_weights[layer_idx], eps=eps)

            q = _apply_rope(q, model.rope_cos, model.rope_sin, pos)
            k = _apply_rope(k, model.rope_cos, model.rope_sin, pos)

            kc, vc = kv_cache[layer_idx]
            kc = np.concatenate([kc, k], axis=1)
            vc = np.concatenate([vc, v], axis=1)
            kv_cache[layer_idx] = (kc, vc)

            S_k = kc.shape[1]
            if layer_idx == 0:
                capture_layer0_inputs(q, kc, vc, S_k)

            attn_out = _cpu_gqa_attention(
                q, kc, vc, model.n_kv_heads)
            attn_out_fp16 = attn_out.astype(np.float16)

            model.o_model.restore_weight_region(
                model._o_snaps[layer_idx])
            o_result = model.o_model(attn_out=attn_out_fp16)
            o = o_result["o"]

            res2 = (o.astype(np.float32) +
                    x.astype(np.float32)).astype(np.float16)
            h2 = _cpu_rmsnorm(
                res2, model.norm2_weights[layer_idx], eps=eps)

            model.gateup_model.restore_weight_region(
                model._gateup_snaps[layer_idx])
            gu = model.gateup_model(h2=h2)
            gate = np.concatenate(
                [gu["gate_lo"], gu["gate_hi"]], axis=-1)
            up = np.concatenate(
                [gu["up_lo"], gu["up_hi"]], axis=-1)
            h_mlp = _cpu_silu_mul(gate, up)

            model.down_model.restore_weight_region(
                model._down_snaps[layer_idx])
            result = model.down_model(h_mlp=h_mlp, res2=res2)
            x = result["x_out"]

        h_final = _cpu_rmsnorm(x, model.final_norm_weight, eps=eps)
        logits = model._lm_head(h_final)
        next_token = int(np.argmax(logits))

        if (step + 1) % 20 == 0:
            print(f"    Decode {step+1}/{decode_needed}")

    if decode_needed > 0:
        print(f"  Decode done ({decode_needed} tokens)")

    return captured


def _cpu_rmsnorm(x_fp16, w_fp16, eps=1e-6):
    x = x_fp16.astype(np.float32)
    w = w_fp16.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return ((x / np.sqrt(var + eps)) * w).astype(np.float16)


def _cpu_head_rmsnorm(x, weight, eps=1e-6):
    w = weight.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w


def _apply_rope(x, cos, sin, position):
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c, s = cos[position], sin[position]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def _cpu_silu_mul(gate_fp16, up_fp16):
    gate = gate_fp16.astype(np.float32)
    up = up_fp16.astype(np.float32)
    return (gate * (1.0 / (1.0 + np.exp(-gate))) * up).astype(np.float16)


def bench_attention(model, captured, target_sks, n_iter, warmup):
    """Benchmark CPU vs NPU attention at various S_k values.

    Returns list of result dicts.
    """
    sdpa_cache = SDPAModelCache(
        model._device, model.n_q_heads, model.n_kv_heads, model.head_dim)

    results = []
    for S_k in target_sks:
        # Find closest captured S_k >= target
        available = sorted(captured.keys())
        actual_sk = None
        for sk in available:
            if sk >= S_k:
                actual_sk = sk
                break
        if actual_sk is None:
            actual_sk = available[-1]
        if actual_sk != S_k:
            print(f"  (Using S_k={actual_sk} instead of {S_k})")

        q, k_cache, v_cache = captured[actual_sk]

        # ── CPU benchmark ──
        for _ in range(warmup):
            _cpu_gqa_attention(q, k_cache, v_cache, model.n_kv_heads)

        cpu_times = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            cpu_out = _cpu_gqa_attention(
                q, k_cache, v_cache, model.n_kv_heads)
            cpu_times.append((time.perf_counter() - t0) * 1000)

        # ── NPU SDPA benchmark ──
        sdpa = sdpa_cache.get(actual_sk)

        # Reshape for SDPA: [n_heads, seq, D] -> [1, seq, heads*D]
        q_sdpa = q.transpose(1, 0, 2).reshape(
            1, 1, model.q_dim).astype(np.float16)
        k_sdpa = k_cache.transpose(1, 0, 2).reshape(
            1, actual_sk, model.kv_dim).astype(np.float16)
        v_sdpa = v_cache.transpose(1, 0, 2).reshape(
            1, actual_sk, model.kv_dim).astype(np.float16)

        # Warmup (includes first compile)
        sdpa.write_input("q", q_sdpa)
        sdpa.write_input("k", k_sdpa)
        sdpa.write_input("v", v_sdpa)
        for _ in range(warmup):
            sdpa.execute()

        # Timed runs with breakdown
        npu_total_times = []
        prep_times = []
        write_times = []
        exec_times = []
        read_times = []

        for _ in range(n_iter):
            t_total = time.perf_counter()

            # Prep: reshaping
            t0 = time.perf_counter()
            q_s = q.transpose(1, 0, 2).reshape(
                1, 1, model.q_dim).astype(np.float16)
            k_s = k_cache.transpose(1, 0, 2).reshape(
                1, actual_sk, model.kv_dim).astype(np.float16)
            v_s = v_cache.transpose(1, 0, 2).reshape(
                1, actual_sk, model.kv_dim).astype(np.float16)
            prep_times.append((time.perf_counter() - t0) * 1000)

            # Write
            t0 = time.perf_counter()
            sdpa.write_input("q", q_s)
            sdpa.write_input("k", k_s)
            sdpa.write_input("v", v_s)
            write_times.append((time.perf_counter() - t0) * 1000)

            # Execute
            t0 = time.perf_counter()
            sdpa.execute()
            exec_times.append((time.perf_counter() - t0) * 1000)

            # Read
            t0 = time.perf_counter()
            npu_out = sdpa.read_output("out").reshape(
                1, model.q_dim).astype(np.float32)
            read_times.append((time.perf_counter() - t0) * 1000)

            npu_total_times.append(
                (time.perf_counter() - t_total) * 1000)

        # Accuracy
        cpu_ref = cpu_out  # [1, q_dim] FP32
        npu_val = npu_out  # [1, q_dim] FP32
        abs_err = np.abs(cpu_ref - npu_val)
        max_err = float(abs_err.max())
        mean_err = float(abs_err.mean())

        results.append({
            'S_k': actual_sk,
            'cpu_ms': np.median(cpu_times),
            'npu_total_ms': np.median(npu_total_times),
            'prep_ms': np.median(prep_times),
            'write_ms': np.median(write_times),
            'exec_ms': np.median(exec_times),
            'read_ms': np.median(read_times),
            'max_err': max_err,
            'mean_err': mean_err,
        })

        print(f"  S_k={actual_sk:4d}: "
              f"CPU={np.median(cpu_times):.2f}ms  "
              f"NPU={np.median(npu_total_times):.2f}ms  "
              f"max_err={max_err:.4f}")

    sdpa_cache.close()
    return results


def print_results(results):
    """Print formatted results table."""
    print()
    print("=" * 85)
    print("  SDPA In-Model Benchmark: CPU vs NPU Attention (layer 0, S=1)")
    print("=" * 85)
    print()
    print(f"  {'S_k':>5s} | {'CPU (ms)':>8s} | {'NPU total':>9s} | "
          f"{'prep':>6s} | {'write':>6s} | {'exec':>6s} | "
          f"{'read':>6s} | {'NPU/CPU':>7s}")
    print(f"  {'-'*5}-+-{'-'*8}-+-{'-'*9}-+-"
          f"{'-'*6}-+-{'-'*6}-+-{'-'*6}-+-"
          f"{'-'*6}-+-{'-'*7}")

    for r in results:
        ratio = r['npu_total_ms'] / r['cpu_ms'] if r['cpu_ms'] > 0 else float('inf')
        print(f"  {r['S_k']:5d} | {r['cpu_ms']:8.2f} | {r['npu_total_ms']:9.2f} | "
              f"{r['prep_ms']:6.2f} | {r['write_ms']:6.2f} | {r['exec_ms']:6.2f} | "
              f"{r['read_ms']:6.2f} | {ratio:6.1f}x")

    print()
    print("  Accuracy (vs CPU FP32 reference):")
    for r in results:
        print(f"    S_k={r['S_k']:4d}: max_err={r['max_err']:.4f}, "
              f"mean_err={r['mean_err']:.6f}")

    print()
    # Find crossover
    crossover = None
    for r in results:
        if r['npu_total_ms'] <= r['cpu_ms']:
            crossover = r['S_k']
            break
    if crossover:
        print(f"  Crossover: NPU wins at S_k >= {crossover}")
    else:
        print(f"  Crossover: NPU does not win in tested range "
              f"(max S_k={results[-1]['S_k']})")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="In-model SDPA benchmark: CPU vs NPU attention")
    parser.add_argument("--sk", default="8,16,32,64,128,256",
                        help="Comma-separated S_k targets (default: 8,16,32,64,128,256)")
    parser.add_argument("-n", "--n-iter", type=int, default=30,
                        help="Benchmark iterations (default: 30)")
    parser.add_argument("--warmup", type=int, default=5,
                        help="Warmup iterations (default: 5)")
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--prompt",
                        default="Explain what a transformer is in three sentences.")
    args = parser.parse_args()

    target_sks = [int(s) for s in args.sk.split(",")]
    max_sk = max(target_sks)

    print("=" * 60)
    print("  In-Model SDPA Benchmark")
    print("=" * 60)
    print(f"  Target S_k: {target_sks}")
    print(f"  Iterations: {args.n_iter} (warmup: {args.warmup})")
    print()

    # Load model (CPU attention — we'll benchmark both paths manually)
    print("[1/3] Loading model...")
    t0 = time.perf_counter()
    model = Qwen3NPU(model_dir=args.model_dir, use_npu_sdpa=False)
    print(f"  Model ready in {(time.perf_counter()-t0)*1000:.0f}ms")
    print()

    # Collect attention inputs by running real inference
    print("[2/3] Running inference to collect attention inputs...")
    t0 = time.perf_counter()
    captured = collect_attention_inputs(model, args.prompt, max_sk)
    print(f"  Collected {len(captured)} S_k values in "
          f"{(time.perf_counter()-t0)*1000:.0f}ms")
    print(f"  Available S_k: {sorted(captured.keys())}")
    print()

    # Benchmark
    print(f"[3/3] Benchmarking attention ({args.n_iter} iters, "
          f"{args.warmup} warmup)...")
    results = bench_attention(
        model, captured, target_sks, args.n_iter, args.warmup)

    print_results(results)

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
