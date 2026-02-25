#!/usr/bin/env python3
"""SDPA benchmark: our 1-submit NPU path vs RKNN + CPU softmax.

Compares scaled dot-product attention on real NPU hardware across a sweep
of KV sequence lengths:

  Ours:  1 NPU submit — QK matmul → exp() LUT → AV matmul → rowsum matmul
         (all PC-chained) + tiny CPU division at the end

  RKNN:  Per KV-head group: QK matmul (RKNN) → CPU softmax → AV matmul (RKNN)
         Batch [M_eff, K] matmuls — RKNN's best-case with baked-in weights.
         Total: 2×kv_H RKNN inference calls + kv_H CPU softmax calls per SDPA.

Tests with realistic LLM dimensions (Qwen3-style: H=32, kv_H=8, D=128).

Usage:
    python3 tests/hardware/bench_sdpa.py                  # full sweep
    python3 tests/hardware/bench_sdpa.py --ours           # our path only
    python3 tests/hardware/bench_sdpa.py --rknn           # RKNN only
    python3 tests/hardware/bench_sdpa.py --seq 32,64,128  # specific S_k values
    python3 tests/hardware/bench_sdpa.py -n 100           # iterations
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

DEFAULT_SK_VALUES = [4, 8, 16, 32, 64, 128, 256]


# ================================================================
# NumPy FP32 reference
# ================================================================

def sdpa_reference(q, k, v, num_heads, kv_num_heads, scale):
    """Reference SDPA in FP32 — returns [B, S, H*D]."""
    B, S, q_hd = q.shape
    _, S_k, kv_hd = k.shape
    D = q_hd // num_heads
    rep = num_heads // kv_num_heads

    q32 = q.astype(np.float32).reshape(B, S, num_heads, D).transpose(0, 2, 1, 3)
    k32 = k.astype(np.float32).reshape(B, S_k, kv_num_heads, D).transpose(0, 2, 1, 3)
    v32 = v.astype(np.float32).reshape(B, S_k, kv_num_heads, D).transpose(0, 2, 1, 3)

    # Group query: [B, kv_H, rep, S, D] @ [B, kv_H, S_k, D]^T
    qg = q32.reshape(B, kv_num_heads, rep, S, D)
    scores = np.einsum('bgrsd,bgtd->bgrst', qg, k32) * scale
    scores -= np.max(scores, axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= np.sum(attn, axis=-1, keepdims=True)
    ctx = np.einsum('bgrst,bgtd->bgrsd', attn, v32)
    out = ctx.reshape(B, num_heads, S, D).transpose(0, 2, 1, 3)
    return out.reshape(B, S, num_heads * D).astype(np.float16)


# ================================================================
# Our NPU compiler (1-submit SDPA)
# ================================================================

def benchmark_ours(q, k, v, num_heads, kv_num_heads, scale,
                   n_iter=50, warmup=10, verbose=True):
    from npu.ir.tensors import Tensor
    from npu.ir.ops import GroupQueryAttentionOp
    from npu.ir.graph import OpGraph
    from npu.runtime.compiled import CompiledModel

    B, S, q_hd = q.shape
    _, S_k, kv_hd = k.shape

    q_t = Tensor(name="q", shape=(B, S, q_hd), dtype="float16")
    k_t = Tensor(name="k", shape=(B, S_k, kv_hd), dtype="float16")
    v_t = Tensor(name="v", shape=(B, S_k, kv_hd), dtype="float16")
    out_t = Tensor(name="out", shape=(B, S, q_hd), dtype="float16")

    graph = OpGraph()
    for t in (q_t, k_t, v_t, out_t):
        graph.add_tensor(t)
    graph.add_op(GroupQueryAttentionOp(
        name="gqa", query=q_t, key=k_t, value=v_t, output=out_t,
        num_heads=num_heads, kv_num_heads=kv_num_heads, scale=scale,
    ))
    graph.set_inputs(["q", "k", "v"])
    graph.set_outputs(["out"])

    if verbose:
        print("  Compiling...")
    t0 = time.perf_counter()
    model = CompiledModel(graph, weights={},
                          config={'enable_sdpa_npu': True}, trace=False)
    t_compile = (time.perf_counter() - t0) * 1000
    if verbose:
        print(f"  Compiled in {t_compile:.0f}ms  ({model._num_tasks} HW tasks)")

    # Write inputs
    model.write_input("q", q)
    model.write_input("k", k)
    model.write_input("v", v)

    try:
        # Warmup
        for _ in range(warmup):
            model.execute()

        # Benchmark
        wall_times = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            model.execute()
            t1 = time.perf_counter()
            wall_times.append((t1 - t0) * 1000)

        output = model.read_output("out")
    finally:
        model.close()

    return dict(wall=wall_times, out=output)


# ================================================================
# RKNN + CPU softmax baseline
# ================================================================

def _make_matmul_onnx(name, M_dim, K_dim, N_dim, weight_fp16, cache_dir):
    """Create minimal ONNX matmul with input shape [M, K] and return path."""
    import onnx
    from onnx import helper, TensorProto, numpy_helper

    onnx_p = os.path.join(cache_dir, f'{name}.onnx')
    w32 = weight_fp16.astype(np.float32)
    inp = helper.make_tensor_value_info('input', TensorProto.FLOAT, [M_dim, K_dim])
    out = helper.make_tensor_value_info('output', TensorProto.FLOAT, [M_dim, N_dim])
    w_init = numpy_helper.from_array(w32, name='weight')
    node = helper.make_node('MatMul', ['input', 'weight'], ['output'])
    graph = helper.make_graph([node], 'matmul', [inp], [out], [w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    onnx.save(model, onnx_p)
    return onnx_p


def _convert_to_rknn(onnx_path, rknn_path):
    """Convert ONNX to RKNN (cached, subprocess to avoid import conflicts)."""
    script = f"""
import os, sys
os.environ['LOGLEVEL'] = 'WARNING'
from rknn.api import RKNN
rknn = RKNN(verbose=False)
rknn.config(target_platform='rk3588')
assert rknn.load_onnx(model='{onnx_path}') == 0, 'load_onnx failed'
assert rknn.build(do_quantization=False) == 0, 'build failed'
assert rknn.export_rknn('{rknn_path}') == 0, 'export_rknn failed'
rknn.release()
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"RKNN conversion failed:\n{result.stderr[-500:]}")


def _build_rknn_models(q, k, v, num_heads, kv_num_heads, verbose=True):
    """Build and load per-group RKNN matmul models with batch [M_eff, K] inputs.

    Returns dict: (group, 'qk'|'av') -> RKNNLite instance.
    """
    import hashlib
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    import io, contextlib
    with contextlib.redirect_stderr(io.StringIO()):
        from rknnlite.api import RKNNLite

    B, S, q_hd = q.shape
    _, S_k, kv_hd = k.shape
    D = q_hd // num_heads
    rep = num_heads // kv_num_heads
    M_eff = S * rep

    cache_dir = '/tmp/rknn_sdpa_cache'
    os.makedirs(cache_dir, exist_ok=True)

    # Hash KV data so cache is invalidated when weights change
    kv_hash = hashlib.md5(k.tobytes() + v.tobytes()).hexdigest()[:8]

    k_2d = k.astype(np.float32).reshape(S_k, kv_hd)
    v_2d = v.astype(np.float32).reshape(S_k, kv_hd)

    if verbose:
        print("  Preparing per-group RKNN matmul models...")

    rknn_models = {}
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr = os.dup(2)

    for g in range(kv_num_heads):
        k_g = k_2d[:, g * D:(g + 1) * D].T.astype(np.float16)  # [D, S_k]
        v_g = v_2d[:, g * D:(g + 1) * D].astype(np.float16)    # [S_k, D]

        for tag, weight, K_mm, N_mm in [
            ('qk', k_g, D, S_k),
            ('av', v_g, S_k, D),
        ]:
            name = f'g{g}_{tag}_{kv_hash}'
            rknn_p = os.path.join(
                cache_dir, f'{name}_M{M_eff}_K{K_mm}_N{N_mm}.rknn')
            if not os.path.exists(rknn_p):
                if verbose:
                    print(f"    Converting {name} "
                          f"[{M_eff}x{K_mm}]@[{K_mm}x{N_mm}]...")
                onnx_p = _make_matmul_onnx(
                    name, M_eff, K_mm, N_mm, weight, cache_dir)
                _convert_to_rknn(onnx_p, rknn_p)

            os.dup2(devnull_fd, 2)
            rknn = RKNNLite(verbose=False)
            assert rknn.load_rknn(rknn_p) == 0, f"Failed to load {rknn_p}"
            assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
            os.dup2(saved_stderr, 2)
            rknn_models[(g, tag)] = rknn

    os.close(devnull_fd)
    os.close(saved_stderr)

    return rknn_models


def _release_rknn_models(rknn_models):
    """Release all RKNN models, suppressing stderr spam."""
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    for rknn in rknn_models.values():
        rknn.release()
    sys.stderr.flush()
    os.dup2(old_stderr, 2)
    os.close(devnull)
    os.close(old_stderr)


def benchmark_rknn(q, k, v, num_heads, kv_num_heads, scale,
                   n_iter=50, warmup=10, verbose=True):
    """RKNN baseline: per-group batch QK matmul → CPU softmax → batch AV matmul.

    Each KV head group: 1 RKNN QK inference [M_eff, D]@[D, S_k]
                      + CPU softmax
                      + 1 RKNN AV inference [M_eff, S_k]@[S_k, D]
    Total: 2×kv_H RKNN calls + kv_H CPU softmax calls.
    """
    from npu.runtime.cpu_ops import CPU_OPS

    B, S, q_hd = q.shape
    _, S_k, kv_hd = k.shape
    D = q_hd // num_heads
    rep = num_heads // kv_num_heads
    M_eff = S * rep

    rknn_models = _build_rknn_models(
        q, k, v, num_heads, kv_num_heads, verbose=verbose)

    q_2d = q.astype(np.float16).reshape(S, q_hd)

    def run_sdpa():
        """One full SDPA via RKNN batch matmuls + CPU softmax."""
        out_groups = []
        for g in range(kv_num_heads):
            # Slice Q for this group: [M_eff, D]
            [q_g] = CPU_OPS['sdpa_slice_q'](
                [q_2d],
                {'group': g, 'rep': rep, 'D': D, 'S': S,
                 'num_heads': num_heads})

            # QK matmul via RKNN — single batch call [M_eff, D] → [M_eff, S_k]
            scores = rknn_models[(g, 'qk')].inference(
                inputs=[q_g.astype(np.float32)])
            scores = np.array(scores[0]).reshape(M_eff, S_k).astype(np.float32)

            # CPU softmax
            scores *= scale
            scores -= np.max(scores, axis=-1, keepdims=True)
            attn = np.exp(scores)
            attn /= np.sum(attn, axis=-1, keepdims=True)

            # AV matmul via RKNN — single batch call [M_eff, S_k] → [M_eff, D]
            out_g = rknn_models[(g, 'av')].inference(
                inputs=[attn.astype(np.float32)])
            out_g = np.array(out_g[0]).reshape(M_eff, D).astype(np.float32)
            out_groups.append(out_g)

        # Gather
        [output] = CPU_OPS['sdpa_gather_output'](
            out_groups,
            {'rep': rep, 'D': D, 'S': S, 'kv_num_heads': kv_num_heads})
        return output.reshape(1, S, q_hd)

    # Warmup
    for _ in range(warmup):
        run_sdpa()

    # Benchmark
    wall_times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        output = run_sdpa()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)

    output = run_sdpa()
    _release_rknn_models(rknn_models)

    return dict(wall=wall_times, out=output)


# ================================================================
# Reporting
# ================================================================

def _print_accuracy(label, got, expected):
    g = got.astype(np.float32).flatten()
    e = expected.astype(np.float32).flatten()
    diff = np.abs(g - e)
    max_err = np.max(diff)
    mean_err = np.mean(diff)
    denom = np.max(np.abs(e)) + 1e-8
    rel = max_err / denom * 100
    print(f"  {label:40s}  max={max_err:.6f}  mean={mean_err:.6f}  "
          f"rel={rel:.4f}%")
    return max_err


def _print_stats(name, times):
    t = np.array(times)
    print(f"  {name:25s}  mean={np.mean(t):.3f}ms  "
          f"std={np.std(t):.3f}  min={np.min(t):.3f}  "
          f"P50={np.percentile(t, 50):.3f}  P99={np.percentile(t, 99):.3f}")


def _print_summary_table(results, H, kv_H, D, n_iter):
    """Print the final sweep summary table."""
    print()
    print("=" * 70)
    print("SDPA Benchmark: Our NPU vs RKNN + CPU Softmax")
    print(f"Config: Qwen3 (H={H}, kv_H={kv_H}, D={D}, S=1), {n_iter} iters")
    print()
    print(f"  {'S_k':>5s} | {'Ours (ms)':>10s} | {'RKNN+CPU (ms)':>13s} | {'Speedup':>7s}")
    print(f"  {'-'*5}-+-{'-'*10}-+-{'-'*13}-+-{'-'*7}")

    for r in results:
        s_k = r['S_k']
        ours_ms = r.get('ours_ms')
        rknn_ms = r.get('rknn_ms')

        ours_str = f"{ours_ms:.3f}" if ours_ms is not None else "—"
        rknn_str = f"{rknn_ms:.3f}" if rknn_ms is not None else "—"

        if ours_ms is not None and rknn_ms is not None:
            speedup = rknn_ms / ours_ms
            speedup_str = f"{speedup:.1f}x"
        else:
            speedup_str = "—"

        print(f"  {s_k:>5d} | {ours_str:>10s} | {rknn_str:>13s} | {speedup_str:>7s}")

    print()


# ================================================================
# Single-config benchmark
# ================================================================

def run_single_config(S_k, H, kv_H, D, n_iter, warmup, run_ours, run_rknn,
                      verbose=True):
    """Benchmark a single S_k configuration. Returns result dict."""
    S = 1
    scale = 1.0 / np.sqrt(D)

    np.random.seed(42 + S_k)
    q = (np.random.randn(1, S, H * D) * 0.5).astype(np.float16)
    k = (np.random.randn(1, S_k, kv_H * D) * 0.5).astype(np.float16)
    v = (np.random.randn(1, S_k, kv_H * D) * 0.5).astype(np.float16)

    ref = sdpa_reference(q, k, v, H, kv_H, scale)

    result = {'S_k': S_k, 'ours_ms': None, 'rknn_ms': None}

    if run_ours:
        if verbose:
            print(f"\n  [S_k={S_k}] Our NPU compiler...")
        our_r = benchmark_ours(q, k, v, H, kv_H, scale,
                               n_iter=n_iter, warmup=warmup, verbose=verbose)
        result['ours_ms'] = np.mean(our_r['wall'])
        max_err = _print_accuracy("  ours vs ref", our_r['out'], ref) \
            if verbose else np.max(np.abs(
                our_r['out'].astype(np.float32).flatten() -
                ref.astype(np.float32).flatten()))
        if max_err > 0.1:
            print(f"    WARNING: max_err={max_err:.4f} > 0.1")
        if verbose:
            _print_stats("wall-clock", our_r['wall'])

    if run_rknn:
        if verbose:
            print(f"\n  [S_k={S_k}] RKNN + CPU softmax...")
        rknn_r = benchmark_rknn(q, k, v, H, kv_H, scale,
                                n_iter=n_iter, warmup=warmup, verbose=verbose)
        result['rknn_ms'] = np.mean(rknn_r['wall'])
        max_err = _print_accuracy("  rknn vs ref", rknn_r['out'], ref) \
            if verbose else np.max(np.abs(
                rknn_r['out'].astype(np.float32).flatten() -
                ref.astype(np.float32).flatten()))
        if max_err > 0.1:
            print(f"    WARNING: max_err={max_err:.4f} > 0.1")
        if verbose:
            _print_stats("wall-clock", rknn_r['wall'])

    return result


# ================================================================
# Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="SDPA benchmark: our 1-submit NPU vs RKNN + CPU softmax")
    parser.add_argument('--ours', action='store_true',
                        help="Our compiler only")
    parser.add_argument('--rknn', action='store_true',
                        help="RKNN+CPU only")
    parser.add_argument('-n', type=int, default=50,
                        help="Benchmark iterations (default: 50)")
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--seq', type=str, default=None,
                        help="Comma-separated S_k values "
                             "(default: 4,8,16,32,64,128,256)")
    parser.add_argument('--heads', type=int, default=32,
                        help="Query heads H (default: 32)")
    parser.add_argument('--kv-heads', type=int, default=8,
                        help="KV heads (default: 8)")
    parser.add_argument('--dim', type=int, default=128,
                        help="Head dimension D (default: 128)")
    args = parser.parse_args()

    run_ours = args.ours or (not args.ours and not args.rknn)
    run_rknn = args.rknn or (not args.ours and not args.rknn)

    if args.seq is not None:
        sk_values = [int(x.strip()) for x in args.seq.split(',')]
    else:
        sk_values = DEFAULT_SK_VALUES

    H = args.heads
    kv_H = args.kv_heads
    D = args.dim

    paths = []
    if run_ours:
        paths.append("Our NPU (1-submit)")
    if run_rknn:
        paths.append("RKNN + CPU softmax")

    print(f"SDPA Benchmark Sweep")
    print(f"  Config: H={H}, kv_H={kv_H}, D={D}, S=1 (decode step)")
    print(f"  S_k values: {sk_values}")
    print(f"  Paths: {', '.join(paths)}")
    print(f"  Iterations: {args.n} (warmup: {args.warmup})")
    print("=" * 70)

    results = []
    for s_k in sk_values:
        print(f"\n--- S_k = {s_k} ---")
        try:
            r = run_single_config(
                s_k, H, kv_H, D, args.n, args.warmup,
                run_ours, run_rknn, verbose=True)
            results.append(r)
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({'S_k': s_k, 'ours_ms': None, 'rknn_ms': None})

    # Summary table
    _print_summary_table(results, H, kv_H, D, args.n)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
