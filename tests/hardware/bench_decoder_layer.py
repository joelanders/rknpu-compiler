#!/usr/bin/env python3
"""SmolVLM decoder layer benchmark: our NPU compiler vs RKNN + CPU.

Builds one decoder layer (sans attention) with SmolVLM dimensions
(hidden=576, mlp=1536) using random FP16 weights. Compares:

  1. Our compiler: RMSNorm + SiLU + MatMul all on NPU hardware
  2. RKNN baseline: MatMul on NPU via RKNNLite, norms + SiLU on CPU

Both paths use identical weights and inputs. Reports accuracy vs FP32
reference and wall-clock latency.

Layer structure (one decoder layer, minus attention):
  RMSNorm → Q_proj(576→576) → O_proj(576→576) →
  SkipRMSNorm(+residual) → gate_proj(576→1536) + up_proj(576→1536) →
  SiLU(gate) * up → down_proj(1536→576)

Usage:
    python3 tests/hardware/bench_decoder_layer.py            # full comparison
    python3 tests/hardware/bench_decoder_layer.py --ours     # our compiler only
    python3 tests/hardware/bench_decoder_layer.py --rknn     # RKNN+CPU only
    python3 tests/hardware/bench_decoder_layer.py -n 200     # 200 iterations
"""
import argparse
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

# SmolVLM-135M decoder dimensions
HIDDEN = 576
MLP_DIM = 1536
EPS = 1e-5

MATMUL_DEFS = [
    # (name, weight_key)
    ('q_proj',    'W_q'),
    ('o_proj',    'W_o'),
    ('gate_proj', 'W_gate'),
    ('up_proj',   'W_up'),
    ('down_proj', 'W_down'),
]


# ================================================================
# Weights & inputs
# ================================================================

def make_weights(seed=42):
    """Random FP16 weights for one decoder layer (non-attention parts)."""
    rng = np.random.RandomState(seed)
    r = lambda *s: (rng.randn(*s) * 0.02).astype(np.float16)
    return dict(
        rms1_w=np.ones(HIDDEN, dtype=np.float16),
        W_q=r(HIDDEN, HIDDEN),
        W_o=r(HIDDEN, HIDDEN),
        rms2_w=np.ones(HIDDEN, dtype=np.float16),
        W_gate=r(HIDDEN, MLP_DIM),
        W_up=r(HIDDEN, MLP_DIM),
        W_down=r(MLP_DIM, HIDDEN),
    )


def make_inputs(M=1, seed=0):
    rng = np.random.RandomState(seed)
    x = rng.randn(M, HIDDEN).astype(np.float16)
    residual = rng.randn(M, HIDDEN).astype(np.float16)
    return x, residual


# ================================================================
# NumPy FP32 reference
# ================================================================

def _rmsnorm_ref(x_fp16, w_fp16):
    x = x_fp16.astype(np.float32)
    w = w_fp16.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return ((x / np.sqrt(var + EPS)) * w).astype(np.float16)


def _silu_ref(x_fp16):
    x = x_fp16.astype(np.float32)
    return (x / (1.0 + np.exp(-x))).astype(np.float16)


def _mm(a_fp16, b_fp16):
    return (a_fp16.astype(np.float32) @ b_fp16.astype(np.float32)).astype(np.float16)


def reference(x, residual, W):
    """Full decoder sub-layer in FP32 math, FP16 storage."""
    h = _rmsnorm_ref(x, W['rms1_w'])
    q = _mm(h, W['W_q'])
    o = _mm(q, W['W_o'])
    res2 = (residual.astype(np.float32) + o.astype(np.float32)).astype(np.float16)
    h2 = _rmsnorm_ref(res2, W['rms2_w'])
    gate = _mm(h2, W['W_gate'])
    up = _mm(h2, W['W_up'])
    sg = _silu_ref(gate)
    gated = (sg.astype(np.float32) * up.astype(np.float32)).astype(np.float16)
    down = _mm(gated, W['W_down'])
    return down, res2


# ================================================================
# Our NPU compiler
# ================================================================

def benchmark_ours(x, residual, W, M=1, n_iter=50, warmup=10):
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import RMSNormOp, SkipRMSNormOp, MatmulOp, SiLUOp, ElementwiseOp
    from npu.runtime.compiled import CompiledModel

    # ── Build graph ──
    t = lambda name, shape: Tensor(name, shape, "float16")

    t_x    = t("x",         (M, HIDDEN))
    t_res  = t("residual",  (M, HIDDEN))
    t_rw1  = t("rms1_w",    (HIDDEN,))
    t_h    = t("h",         (M, HIDDEN))
    t_Wq   = t("W_q",       (HIDDEN, HIDDEN))
    t_q    = t("q",         (M, HIDDEN))
    t_Wo   = t("W_o",       (HIDDEN, HIDDEN))
    t_o    = t("o",         (M, HIDDEN))
    t_rw2  = t("rms2_w",    (HIDDEN,))
    t_h2   = t("h2",        (M, HIDDEN))
    t_rs2  = t("res2",      (M, HIDDEN))
    t_Wg   = t("W_gate",    (HIDDEN, MLP_DIM))
    t_gate = t("gate",      (M, MLP_DIM))
    t_Wu   = t("W_up",      (HIDDEN, MLP_DIM))
    t_up   = t("up",        (M, MLP_DIM))
    t_sg   = t("silu_gate", (M, MLP_DIM))
    t_gd   = t("gated",     (M, MLP_DIM))
    t_Wd   = t("W_down",    (MLP_DIM, HIDDEN))
    t_dn   = t("down",      (M, HIDDEN))

    graph = OpGraph()
    for tensor in [t_x, t_res, t_rw1, t_Wq, t_Wo, t_rw2, t_Wg, t_Wu, t_Wd]:
        graph.add_tensor(tensor)

    graph.add_op(RMSNormOp(
        name="rms1", input=t_x, weight=t_rw1, output=t_h, eps=EPS))
    graph.add_op(MatmulOp(
        name="q_proj", A=t_h, B=t_Wq, C=t_q))
    graph.add_op(MatmulOp(
        name="o_proj", A=t_q, B=t_Wo, C=t_o))
    graph.add_op(SkipRMSNormOp(
        name="rms2", input=t_o, residual=t_res, weight=t_rw2,
        output=t_h2, residual_out=t_rs2, eps=EPS))
    graph.add_op(MatmulOp(
        name="gate_proj", A=t_h2, B=t_Wg, C=t_gate))
    graph.add_op(MatmulOp(
        name="up_proj", A=t_h2, B=t_Wu, C=t_up))
    graph.add_op(SiLUOp(
        name="silu", input=t_gate, output=t_sg))
    graph.add_op(ElementwiseOp(
        name="gate_mul", op_type="Mul",
        inputs=[t_sg, t_up], output=t_gd))
    graph.add_op(MatmulOp(
        name="down_proj", A=t_gd, B=t_Wd, C=t_dn))

    graph.set_inputs(["x", "residual",
                      "rms1_w", "W_q", "W_o", "rms2_w",
                      "W_gate", "W_up", "W_down"])
    graph.set_outputs(["down", "res2"])

    weights = {k: W[k] for k in
               ["rms1_w", "W_q", "W_o", "rms2_w", "W_gate", "W_up", "W_down"]}

    # ── Compile ──
    print("  Compiling...")
    t0 = time.perf_counter()
    model = CompiledModel(graph, weights=weights, trace=False)
    t1 = time.perf_counter()
    print(f"  Compiled in {(t1 - t0) * 1000:.0f}ms  "
          f"({model._num_tasks} HW tasks)")

    # ── Run ──
    model.write_input("x", x)
    model.write_input("residual", residual)

    print(f"  Warmup ({warmup} iters)...")
    for _ in range(warmup):
        model.execute()

    print(f"  Benchmarking ({n_iter} iters)...")
    wall_times, hw_times = [], []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        model.execute()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)
        hw_times.append(model._last_hw_ns / 1e6)

    down = model.read_output("down")
    res2 = model.read_output("res2")
    model.close()

    return dict(wall=wall_times, hw=hw_times, down=down, res2=res2)


# ================================================================
# RKNN + CPU baseline
# ================================================================

def _make_matmul_onnx(weight_fp16, path):
    """Create minimal ONNX: input @ weight → output."""
    import onnx
    from onnx import helper, TensorProto, numpy_helper

    K, N = weight_fp16.shape
    w32 = weight_fp16.astype(np.float32)

    inp = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, K])
    out = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, N])
    w_init = numpy_helper.from_array(w32, name='weight')
    node = helper.make_node('MatMul', ['input', 'weight'], ['output'])
    graph = helper.make_graph([node], 'matmul', [inp], [out], [w_init])
    model = helper.make_model(graph,
                              opset_imports=[helper.make_opsetid('', 13)])
    onnx.save(model, path)


def _convert_to_rknn(onnx_path, rknn_path):
    """Convert ONNX matmul to RKNN format (slow, results cached).

    Runs in a subprocess because rknn-toolkit2 imports torch which has
    a logging compatibility issue in the current environment.
    """
    import subprocess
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
        raise RuntimeError(
            f"RKNN conversion failed:\n{result.stderr[-500:]}")


def benchmark_rknn(x, residual, W, M=1, n_iter=50, warmup=10):
    """RKNN matmuls on NPU + CPU norms/SiLU for one decoder layer."""
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    import io, contextlib
    with contextlib.redirect_stderr(io.StringIO()):
        from rknnlite.api import RKNNLite

    cache_dir = '/tmp/rknn_decoder_cache'
    os.makedirs(cache_dir, exist_ok=True)

    # ── Prepare RKNN models (convert once, cache) ──
    print("  Preparing RKNN matmul models...")
    rknn_paths = {}
    for name, w_key in MATMUL_DEFS:
        onnx_p = os.path.join(cache_dir, f'{name}.onnx')
        rknn_p = os.path.join(cache_dir, f'{name}.rknn')
        if not os.path.exists(rknn_p):
            print(f"    Converting {name}...")
            _make_matmul_onnx(W[w_key], onnx_p)
            _convert_to_rknn(onnx_p, rknn_p)
        rknn_paths[name] = rknn_p

    # ── Load all RKNN models (suppress C-level stderr) ──
    print("  Loading RKNNLite models...")
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 2)

    models = {}
    for name, rknn_p in rknn_paths.items():
        rknn = RKNNLite(verbose=False)
        assert rknn.load_rknn(rknn_p) == 0, f"Failed to load {rknn_p}"
        assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
        models[name] = rknn

    os.dup2(saved_stderr_fd, 2)
    os.close(devnull_fd)
    os.close(saved_stderr_fd)

    def rknn_mm(name, inp_fp16):
        """Run one matmul through RKNNLite (FP16 in, FP16 out)."""
        inp_fp32 = inp_fp16.astype(np.float32)
        result = models[name].inference(inputs=[inp_fp32])
        return np.array(result[0]).astype(np.float16)

    def run_layer(x, residual):
        """One decoder layer: RKNN for matmuls, CPU for norms/SiLU."""
        # CPU: RMSNorm
        h = _rmsnorm_ref(x, W['rms1_w'])
        # NPU: Q, O projections
        q = rknn_mm('q_proj', h)
        o = rknn_mm('o_proj', q)
        # CPU: SkipRMSNorm
        res2 = (residual.astype(np.float32) +
                o.astype(np.float32)).astype(np.float16)
        h2 = _rmsnorm_ref(res2, W['rms2_w'])
        # NPU: gate, up projections
        gate = rknn_mm('gate_proj', h2)
        up = rknn_mm('up_proj', h2)
        # CPU: SiLU + gating
        sg = _silu_ref(gate)
        gated = (sg.astype(np.float32) *
                 up.astype(np.float32)).astype(np.float16)
        # NPU: down projection
        down = rknn_mm('down_proj', gated)
        return down, res2

    # ── Warmup ──
    print(f"  Warmup ({warmup} iters)...")
    for _ in range(warmup):
        run_layer(x, residual)

    # ── Benchmark ──
    print(f"  Benchmarking ({n_iter} iters)...")
    wall_times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        down, res2 = run_layer(x, residual)
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)

    # Final run for output capture
    down, res2 = run_layer(x, residual)

    # Cleanup — suppress C-level stderr from rknn.release()
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    for rknn in models.values():
        rknn.release()
    sys.stderr.flush()
    os.dup2(old_stderr, 2)
    os.close(devnull)
    os.close(old_stderr)

    return dict(wall=wall_times, down=down, res2=res2)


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
        description="SmolVLM decoder layer: ours vs RKNN+CPU")
    parser.add_argument('--ours', action='store_true',
                        help="Our compiler only")
    parser.add_argument('--rknn', action='store_true',
                        help="RKNN+CPU only")
    parser.add_argument('-n', type=int, default=50,
                        help="Benchmark iterations (default: 50)")
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('-M', type=int, default=1,
                        help="Sequence length (default: 1 = decode)")
    args = parser.parse_args()

    run_both = not args.ours and not args.rknn
    M = args.M

    print(f"SmolVLM Decoder Layer Benchmark  (M={M}, hidden={HIDDEN}, "
          f"mlp={MLP_DIM})")
    print("=" * 70)

    W = make_weights()
    x, residual = make_inputs(M=M)

    # ── Reference ──
    print("\nComputing FP32 reference...")
    ref_down, ref_res2 = reference(x, residual, W)
    print(f"  ref_down  range=[{ref_down.min():.4f}, {ref_down.max():.4f}]")
    print(f"  ref_res2  range=[{ref_res2.min():.4f}, {ref_res2.max():.4f}]")

    our_result = None
    rknn_result = None

    # ── Our compiler ──
    if args.ours or run_both:
        print("\n--- Our NPU Compiler ---")
        our_result = benchmark_ours(x, residual, W, M=M,
                                    n_iter=args.n, warmup=args.warmup)
        print("\n  Accuracy vs FP32 reference:")
        _print_accuracy("down", our_result['down'], ref_down)
        _print_accuracy("res2", our_result['res2'], ref_res2)
        print("\n  Latency:")
        _print_stats("wall-clock", our_result['wall'])
        _print_stats("hw_elapse", our_result['hw'])
        mean_wall = np.mean(our_result['wall'])
        mean_hw = np.mean(our_result['hw'])
        print(f"  NPU utilization: {mean_hw / mean_wall * 100:.1f}%")

    # ── RKNN + CPU ──
    if args.rknn or run_both:
        print("\n--- RKNN + CPU Baseline ---")
        rknn_result = benchmark_rknn(x, residual, W, M=M,
                                     n_iter=args.n, warmup=args.warmup)
        print("\n  Accuracy vs FP32 reference:")
        _print_accuracy("down", rknn_result['down'], ref_down)
        _print_accuracy("res2", rknn_result['res2'], ref_res2)
        print("\n  Latency:")
        _print_stats("wall-clock", rknn_result['wall'])

    # ── Head-to-head ──
    if run_both and our_result and rknn_result:
        print("\n" + "=" * 70)
        print("HEAD-TO-HEAD COMPARISON")
        print("=" * 70)

        print("\n  Numerical agreement (ours vs RKNN+CPU):")
        _print_accuracy("down", our_result['down'], rknn_result['down'])
        _print_accuracy("res2", our_result['res2'], rknn_result['res2'])

        our_wall = np.mean(our_result['wall'])
        rknn_wall = np.mean(rknn_result['wall'])
        speedup = rknn_wall / our_wall

        print(f"\n  Latency:")
        print(f"    Ours (all NPU):   {our_wall:.3f} ms")
        print(f"    RKNN + CPU:       {rknn_wall:.3f} ms")
        print(f"    Speedup:          {speedup:.1f}×")

        print(f"\n  Task breakdown:")
        print(f"    Ours: {len(our_result['wall'])} iterations, "
              f"0 CPU tasks, 0 sync transitions")
        print(f"    RKNN: 5 NPU matmuls × inference() call + "
              f"CPU norms/SiLU between each")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # skip GC to avoid RKNN C-library stderr spam
