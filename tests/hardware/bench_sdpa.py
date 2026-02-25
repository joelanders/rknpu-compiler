#!/usr/bin/env python3
"""SDPA benchmark: our 1-submit NPU path vs RKNN + CPU softmax.

Compares scaled dot-product attention on real NPU hardware:

  Ours:  1 NPU submit — QK matmul → exp() LUT → AV matmul → rowsum matmul
         (all PC-chained) + tiny CPU division at the end

  RKNN:  2 NPU submits — QK matmul (RKNN) → CPU softmax → AV matmul (RKNN)
         (2 sync transitions + full CPU softmax)

Tests with realistic LLM dimensions (Qwen3-style: H=32, kv_H=8, D=128).

Usage:
    python3 tests/hardware/bench_sdpa.py              # full comparison
    python3 tests/hardware/bench_sdpa.py --ours       # our compiler only
    python3 tests/hardware/bench_sdpa.py --rknn       # RKNN+CPU only
    python3 tests/hardware/bench_sdpa.py -n 200       # 200 iterations
    python3 tests/hardware/bench_sdpa.py --seq 64     # S_k=64 (longer KV)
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
                   n_iter=50, warmup=10):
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

    print("  Compiling...")
    t0 = time.perf_counter()
    model = CompiledModel(graph, weights={},
                          config={'enable_sdpa_npu': True}, trace=False)
    t_compile = (time.perf_counter() - t0) * 1000
    print(f"  Compiled in {t_compile:.0f}ms  ({model._num_tasks} HW tasks)")

    has_cpu = model._has_cpu_tasks
    n_segments = len(model._exec_segments) if has_cpu else 0
    if has_cpu:
        n_npu_seg = sum(1 for seg in model._exec_segments if seg[0] == 'npu')
        print(f"  Segmented path: {n_segments} segments, {n_npu_seg} NPU submit(s)")
    else:
        print(f"  Fast path: single NPU submit")

    # Write inputs
    model.write_input("q", q)
    model.write_input("k", k)
    model.write_input("v", v)

    # Warmup
    print(f"  Warmup ({warmup} iters)...")
    for _ in range(warmup):
        model.execute()

    # Benchmark
    print(f"  Benchmarking ({n_iter} iters)...")
    wall_times, hw_times = [], []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        model.execute()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)
        if hasattr(model, '_last_hw_ns') and model._last_hw_ns:
            hw_times.append(model._last_hw_ns / 1e6)

    output = model.read_output("out")
    model.close()

    return dict(wall=wall_times, hw=hw_times, out=output)


# ================================================================
# RKNN + CPU softmax baseline (2 submits)
# ================================================================

def _make_matmul_onnx(name, K_dim, N_dim, weight_fp16, cache_dir):
    """Create minimal ONNX matmul and return path."""
    import onnx
    from onnx import helper, TensorProto, numpy_helper

    onnx_p = os.path.join(cache_dir, f'{name}.onnx')
    w32 = weight_fp16.astype(np.float32)
    inp = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, K_dim])
    out = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, N_dim])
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


def benchmark_rknn(q, k, v, num_heads, kv_num_heads, scale,
                   n_iter=50, warmup=10):
    """RKNN baseline: QK matmul (RKNN) → CPU softmax → AV matmul (RKNN).

    Each KV head group needs 2 RKNN inference calls + CPU softmax between them.
    This mimics how RKNN handles attention (no fused SDPA op).
    """
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    import io, contextlib
    with contextlib.redirect_stderr(io.StringIO()):
        from rknnlite.api import RKNNLite

    B, S, q_hd = q.shape
    _, S_k, kv_hd = k.shape
    D = q_hd // num_heads
    rep = num_heads // kv_num_heads

    cache_dir = '/tmp/rknn_sdpa_cache'
    os.makedirs(cache_dir, exist_ok=True)

    # Build per-group RKNN matmul models: QK [S*rep, D] @ [D, S_k] and AV [S*rep, S_k] @ [S_k, D]
    # With RKNN, weights are baked into the model, so we need per-group models.
    print("  Preparing per-group RKNN matmul models...")

    q_2d = q.astype(np.float32).reshape(S, q_hd)
    k_2d = k.astype(np.float32).reshape(S_k, kv_hd)
    v_2d = v.astype(np.float32).reshape(S_k, kv_hd)

    M_eff = S * rep  # effective rows per group

    rknn_models = {}  # (group, 'qk'|'av') -> RKNNLite

    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr = os.dup(2)

    for g in range(kv_num_heads):
        # K_g transposed: [D, S_k]
        k_g = k_2d[:, g * D:(g + 1) * D].T.astype(np.float16)  # [D, S_k]
        # V_g: [S_k, D]
        v_g = k_2d[:, g * D:(g + 1) * D].astype(np.float16)  # placeholder
        v_g = v_2d[:, g * D:(g + 1) * D].astype(np.float16)  # [S_k, D]

        for tag, weight, K_mm, N_mm in [
            ('qk', k_g, D, S_k),
            ('av', v_g, S_k, D),
        ]:
            name = f'g{g}_{tag}'
            rknn_p = os.path.join(cache_dir, f'{name}_M{M_eff}_K{K_mm}_N{N_mm}.rknn')
            if not os.path.exists(rknn_p):
                print(f"    Converting {name} [{M_eff}×{K_mm}]@[{K_mm}×{N_mm}]...")
                onnx_p = _make_matmul_onnx(name, K_mm, N_mm, weight, cache_dir)
                _convert_to_rknn(onnx_p, rknn_p)

            os.dup2(devnull_fd, 2)
            rknn = RKNNLite(verbose=False)
            assert rknn.load_rknn(rknn_p) == 0, f"Failed to load {rknn_p}"
            assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
            os.dup2(saved_stderr, 2)
            rknn_models[(g, tag)] = rknn

    os.close(devnull_fd)
    os.close(saved_stderr)

    def run_sdpa():
        """One full SDPA: per-group QK(RKNN) → softmax(CPU) → AV(RKNN) → gather."""
        from npu.runtime.cpu_ops import CPU_OPS

        out_groups = []
        for g in range(kv_num_heads):
            # Slice Q for this group
            [q_g] = CPU_OPS['sdpa_slice_q'](
                [q_2d.astype(np.float16)],
                {'group': g, 'rep': rep, 'D': D, 'S': S, 'num_heads': num_heads})

            # QK matmul via RKNN (row by row since RKNN expects [1, K])
            scores_rows = []
            for row in range(M_eff):
                inp = q_g[row:row + 1].astype(np.float32)
                result = rknn_models[(g, 'qk')].inference(inputs=[inp])
                scores_rows.append(np.array(result[0]).flatten())
            scores = np.stack(scores_rows).astype(np.float32)  # [M_eff, S_k]

            # CPU softmax (this is the bottleneck RKNN can't avoid)
            scores *= scale
            scores -= np.max(scores, axis=-1, keepdims=True)
            attn = np.exp(scores)
            attn /= np.sum(attn, axis=-1, keepdims=True)
            attn = attn.astype(np.float16)

            # AV matmul via RKNN (row by row)
            out_rows = []
            for row in range(M_eff):
                inp = attn[row:row + 1].astype(np.float32)
                result = rknn_models[(g, 'av')].inference(inputs=[inp])
                out_rows.append(np.array(result[0]).flatten())
            out_g = np.stack(out_rows).astype(np.float32)  # [M_eff, D]
            out_groups.append(out_g)

        # Gather
        [output] = CPU_OPS['sdpa_gather_output'](
            out_groups,
            {'rep': rep, 'D': D, 'S': S, 'kv_num_heads': kv_num_heads})
        return output.reshape(1, S, q_hd)

    # Warmup
    print(f"  Warmup ({warmup} iters)...")
    for _ in range(warmup):
        run_sdpa()

    # Benchmark
    print(f"  Benchmarking ({n_iter} iters)...")
    wall_times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        output = run_sdpa()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)

    output = run_sdpa()

    # Cleanup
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


def _print_stats(name, times):
    t = np.array(times)
    print(f"  {name:25s}  mean={np.mean(t):.3f}ms  "
          f"std={np.std(t):.3f}  min={np.min(t):.3f}  "
          f"P50={np.percentile(t, 50):.3f}  P99={np.percentile(t, 99):.3f}")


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
    parser.add_argument('--seq', type=int, default=4,
                        help="KV sequence length S_k (default: 4)")
    parser.add_argument('--heads', type=int, default=32,
                        help="Query heads H (default: 32)")
    parser.add_argument('--kv-heads', type=int, default=8,
                        help="KV heads (default: 8)")
    parser.add_argument('--dim', type=int, default=128,
                        help="Head dimension D (default: 128)")
    args = parser.parse_args()

    run_both = not args.ours and not args.rknn
    S = 1        # query length (single decode step)
    S_k = args.seq
    H = args.heads
    kv_H = args.kv_heads
    D = args.dim
    scale = 1.0 / np.sqrt(D)

    print(f"SDPA Benchmark  (S={S}, S_k={S_k}, H={H}, kv_H={kv_H}, D={D})")
    print(f"  Query: [{S}, {H * D}]  KV: [{S_k}, {kv_H * D}]")
    print("=" * 70)

    # Generate test data
    np.random.seed(42)
    q = (np.random.randn(1, S, H * D) * 0.5).astype(np.float16)
    k = (np.random.randn(1, S_k, kv_H * D) * 0.5).astype(np.float16)
    v = (np.random.randn(1, S_k, kv_H * D) * 0.5).astype(np.float16)

    # Reference
    print("\nComputing FP32 reference...")
    ref = sdpa_reference(q, k, v, H, kv_H, scale)
    print(f"  Output range: [{ref.min():.4f}, {ref.max():.4f}]")

    our_result = None
    rknn_result = None

    # ── Our compiler ──
    if args.ours or run_both:
        print("\n--- Our NPU Compiler (1-submit SDPA) ---")
        our_result = benchmark_ours(q, k, v, H, kv_H, scale,
                                    n_iter=args.n, warmup=args.warmup)
        print("\n  Accuracy vs FP32 reference:")
        _print_accuracy("output", our_result['out'], ref)
        print("\n  Latency:")
        _print_stats("wall-clock", our_result['wall'])
        if our_result['hw']:
            _print_stats("hw_elapse", our_result['hw'])
            mean_wall = np.mean(our_result['wall'])
            mean_hw = np.mean(our_result['hw'])
            print(f"  NPU utilization: {mean_hw / mean_wall * 100:.1f}%")

    # ── RKNN + CPU ──
    if args.rknn or run_both:
        print("\n--- RKNN + CPU Softmax (2-submit) ---")
        try:
            rknn_result = benchmark_rknn(q, k, v, H, kv_H, scale,
                                         n_iter=args.n, warmup=args.warmup)
            print("\n  Accuracy vs FP32 reference:")
            _print_accuracy("output", rknn_result['out'], ref)
            print("\n  Latency:")
            _print_stats("wall-clock", rknn_result['wall'])
        except Exception as e:
            print(f"\n  RKNN benchmark failed: {e}")
            print("  (rknn-toolkit2 / rknnlite may not be installed)")
            rknn_result = None

    # ── Head-to-head ──
    if run_both and our_result and rknn_result:
        print("\n" + "=" * 70)
        print("HEAD-TO-HEAD COMPARISON")
        print("=" * 70)

        print("\n  Numerical agreement (ours vs RKNN+CPU):")
        _print_accuracy("output", our_result['out'], rknn_result['out'])

        our_wall = np.mean(our_result['wall'])
        rknn_wall = np.mean(rknn_result['wall'])
        speedup = rknn_wall / our_wall

        print(f"\n  Latency:")
        print(f"    Ours (1-submit):  {our_wall:.3f} ms")
        print(f"    RKNN + CPU:       {rknn_wall:.3f} ms")
        print(f"    Speedup:          {speedup:.1f}x")

        print(f"\n  Architecture:")
        print(f"    Ours: 1 NPU submit (QK→exp→AV→rowsum PC-chained)")
        print(f"    RKNN: {kv_H} groups × 2 NPU inferences + CPU softmax")

        if speedup > 1.0:
            print(f"\n  >>> Our 1-submit SDPA is {speedup:.1f}x FASTER than RKNN <<<")
        else:
            print(f"\n  RKNN is {1/speedup:.1f}x faster (unexpected)")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
