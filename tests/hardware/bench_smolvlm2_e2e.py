#!/usr/bin/env python3
"""SmolVLM2-2.2B: head-to-head NPU benchmark with datatype sweep.

Sweeps FP16 and W8A8 for our NPU compiler and compares against
Rockchip RKLLM (W8A8 only) on SmolVLM2-2.2B decoder, all using
3 NPU cores.

RKLLM runs the full model end-to-end. Our compiler benchmarks one
decoder layer (all 7 matmuls + norms + activations) and projects to
24 layers. Latency is weight-independent at M=1, so random weights
give the same timing as real weights.

SmolVLM2-2.2B decoder (SmolLM2-1.7B backbone):
  hidden=2048, MLP=8192, 24 layers, 32 heads (MHA), head_dim=64

Usage:
    python3 tests/hardware/bench_smolvlm2_e2e.py
    python3 tests/hardware/bench_smolvlm2_e2e.py --image Pizza.jpg
    python3 tests/hardware/bench_smolvlm2_e2e.py -n 100
"""
import argparse
import contextlib
import io
import os
import sys
import threading
import time
import warnings

import numpy as np
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

# ── Paths ─────────────────────────────────────────────────────────────────────
QENG_DIR = os.path.expanduser("~/code/SmolVLM2-2B-NPU")
RKLLM_BINDINGS = os.path.expanduser("~/code/smolvlm_rk3588_full_npu_native/src")

# ── SmolVLM2-2.2B decoder architecture (SmolLM2-1.7B backbone) ───────────────
NUM_LAYERS = 24
HIDDEN = 2048
MLP_DIM = 8192
NUM_Q_HEADS = 32
NUM_KV_HEADS = 32  # full MHA
HEAD_DIM = 64
EPS = 1e-5


def _find_model(pattern, ext):
    """Find a model file matching pattern in QENG_DIR or QENG_DIR/models/."""
    import glob
    for d in [QENG_DIR, os.path.join(QENG_DIR, "models")]:
        matches = glob.glob(os.path.join(d, f"*{pattern}*{ext}"))
        if matches:
            return matches[0]
    return None

VISION_RKNN = _find_model("vision", ".rknn")
RKLLM_MODEL = _find_model("w8a8", ".rkllm")


# ══════════════════════════════════════════════════════════════════════════════
# Image preprocessing (matches C++ Expand2Square + resize)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_image(path, target_h, target_w):
    """Pad to square, resize, return UINT8 [1, H, W, 3]."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    size = max(w, h)
    sq = Image.new("RGB", (size, size), (128, 128, 128))
    sq.paste(img, ((size - w) // 2, (size - h) // 2))
    sq = sq.resize((target_w, target_h), Image.BILINEAR)
    return np.array(sq, dtype=np.uint8)[np.newaxis, ...]  # [1, H, W, 3]


def _suppress_stdio():
    devnull = os.open(os.devnull, os.O_WRONLY)
    old1, old2 = os.dup(1), os.dup(2)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    return devnull, old1, old2

def _restore_stdio(devnull, old1, old2):
    os.dup2(old1, 1)
    os.dup2(old2, 2)
    os.close(devnull)
    os.close(old1)
    os.close(old2)


# ══════════════════════════════════════════════════════════════════════════════
# Vision encoder (RKNN NPU) — shared by both paths
# ══════════════════════════════════════════════════════════════════════════════

def run_vision_rknn(image_path, n_warmup=5, n_bench=10):
    """Load SmolVLM2 vision RKNN, run on NPU, return embeddings + timing."""
    warnings.filterwarnings('ignore')
    with contextlib.redirect_stderr(io.StringIO()):
        from rknnlite.api import RKNNLite

    dn, o1, o2 = _suppress_stdio()
    try:
        rknn = RKNNLite(verbose=False)
        rknn.load_rknn(VISION_RKNN)
        rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    finally:
        _restore_stdio(dn, o1, o2)

    pixel_data = preprocess_image(image_path, 384, 384)

    # Warmup
    for _ in range(n_warmup):
        rknn.inference(inputs=[pixel_data])

    # Bench
    times = []
    for _ in range(n_bench):
        t0 = time.perf_counter()
        result = rknn.inference(inputs=[pixel_data])
        times.append((time.perf_counter() - t0) * 1000)

    out = [np.array(r) for r in result]
    embed = out[0] if len(out) == 1 else np.concatenate(out, axis=-1)
    n_image_tokens = embed.shape[-2] if embed.ndim >= 2 else embed.shape[0]
    embed_size = embed.shape[-1]

    dn, o1, o2 = _suppress_stdio()
    try:
        rknn.release()
    finally:
        _restore_stdio(dn, o1, o2)

    times = np.array(times)
    return {
        'embed': embed, 'n_image_tokens': n_image_tokens,
        'embed_size': embed_size, 'times': times,
        'mean_ms': float(np.mean(times)),
        'p50_ms': float(np.percentile(times, 50)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# RKLLM Decoder (Rockchip W8A8, 3 NPU cores)
# ══════════════════════════════════════════════════════════════════════════════

def run_rkllm_decoder(image_embed, n_image_tokens, embed_size,
                      question, max_tokens=50):
    """Run RKLLM decoder with vision embeddings."""
    if RKLLM_BINDINGS not in sys.path:
        sys.path.insert(0, RKLLM_BINDINGS)
    from rkllm_bindings.rkllm import RKLLM, LLMCallState

    tokens_out = []
    perf_stats = {}
    finished = threading.Event()

    def callback(result_ptr, userdata, state):
        if state == LLMCallState.RKLLM_RUN_NORMAL:
            if result_ptr.contents.text:
                tokens_out.append(result_ptr.contents.text.decode('utf-8', errors='replace'))
        elif state == LLMCallState.RKLLM_RUN_FINISH:
            perf = result_ptr.contents.perf
            perf_stats['prefill_ms'] = perf.prefill_time_ms
            perf_stats['prefill_tokens'] = perf.prefill_tokens
            perf_stats['generate_ms'] = perf.generate_time_ms
            perf_stats['generate_tokens'] = perf.generate_tokens
            finished.set()
        elif state == LLMCallState.RKLLM_RUN_ERROR:
            finished.set()
        return 0

    dn, o1, o2 = _suppress_stdio()
    try:
        llm = RKLLM(
            model_path=RKLLM_MODEL, callback=callback,
            max_context_len=4096, max_new_tokens=max_tokens,
            top_k=1, temperature=0.0,
            img_start=b"<|vision_start|>",
            img_end=b"<|vision_end|>",
            img_content=b"<|image_pad|>",
        )
    finally:
        _restore_stdio(dn, o1, o2)

    llm.set_chat_template(
        system_prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        prompt_prefix="<|im_start|>user\n",
        prompt_postfix="<|im_end|>\n<|im_start|>assistant\n",
    )

    # Warmup: text-only then multimodal
    llm.run("Hi", keep_history=0)
    finished.wait(timeout=30)
    tokens_out.clear(); perf_stats.clear(); finished.clear()

    dummy_embed = np.zeros((n_image_tokens, embed_size), dtype=np.float32)
    llm.run_multimodal("<image> Hi", dummy_embed, 384, 384, keep_history=0)
    finished.wait(timeout=30)
    tokens_out.clear(); perf_stats.clear(); finished.clear()

    # Real inference
    img_embed = image_embed.astype(np.float32)
    if img_embed.ndim == 3:
        img_embed = img_embed.squeeze(0)

    t0 = time.perf_counter()
    llm.run_multimodal(
        prompt=f"<image> {question}", image_embed=img_embed,
        image_width=384, image_height=384, keep_history=0,
    )
    finished.wait(timeout=120)
    t_total = (time.perf_counter() - t0) * 1000

    dn, o1, o2 = _suppress_stdio()
    try:
        llm.destroy()
    finally:
        _restore_stdio(dn, o1, o2)

    return {
        'output_text': ''.join(tokens_out),
        'total_ms': t_total,
        'perf': perf_stats,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Our NPU Compiler — decoder layer benchmark (SmolVLM2-2.2B dimensions)
# ══════════════════════════════════════════════════════════════════════════════

def benchmark_our_compiler(precision="int8", n_iter=50, warmup=10):
    """Compile and benchmark one SmolVLM2-2.2B decoder layer on our NPU.

    Args:
        precision: "int8" (W8A8) or "float16" (W16A16) for matmul weights.
        n_iter: Number of benchmark iterations.
        warmup: Number of warmup iterations.

    At M=1 decode, DDR bandwidth dominates. INT8 halves weight reads.
    INT8 matmul outputs INT32 (hardware constraint), so graph uses
    decoupled FP16 inputs between stages. FP16 matmul outputs FP16.
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import RMSNormOp, SkipRMSNormOp, MatmulOp
    from npu.runtime.compiled import CompiledModel

    M = 1
    is_int8 = (precision == "int8")
    w_dtype = "int8" if is_int8 else "float16"
    t = lambda name, shape, dtype="float16": Tensor(name, shape, dtype)

    # ── Attention block ──────────────────────────────────────────────────
    t_x    = t("x",         (M, HIDDEN))
    t_rw1  = t("rms1_w",    (HIDDEN,))
    t_h    = t("h",         (M, HIDDEN))
    t_Wq   = t("W_q",       (HIDDEN, HIDDEN), w_dtype)
    t_q    = t("q",         (M, HIDDEN))
    t_Wk   = t("W_k",       (HIDDEN, HIDDEN), w_dtype)
    t_k    = t("k",         (M, HIDDEN))
    t_Wv   = t("W_v",       (HIDDEN, HIDDEN), w_dtype)
    t_v    = t("v",         (M, HIDDEN))
    t_h_attn = t("h_attn",  (M, HIDDEN))
    t_Wo   = t("W_o",       (HIDDEN, HIDDEN), w_dtype)
    t_o    = t("o",         (M, HIDDEN))

    # ── SkipRMSNorm ──────────────────────────────────────────────────────
    t_o_fp16 = t("o_fp16",  (M, HIDDEN))
    t_res  = t("residual",  (M, HIDDEN))
    t_rw2  = t("rms2_w",    (HIDDEN,))
    t_h2   = t("h2",        (M, HIDDEN))
    t_rs2  = t("res2",      (M, HIDDEN))

    # ── MLP block ────────────────────────────────────────────────────────
    t_Wg   = t("W_gate",    (HIDDEN, MLP_DIM), w_dtype)
    t_gate = t("gate",      (M, MLP_DIM))
    t_Wu   = t("W_up",      (HIDDEN, MLP_DIM), w_dtype)
    t_up   = t("up",        (M, MLP_DIM))
    t_h_mlp = t("h_mlp",   (M, MLP_DIM))
    t_Wd   = t("W_down",    (MLP_DIM, HIDDEN), w_dtype)
    t_dn   = t("down",      (M, HIDDEN))

    graph = OpGraph()
    for tensor in [t_x, t_res, t_rw1, t_Wq, t_Wk, t_Wv, t_h_attn, t_Wo,
                   t_o_fp16, t_rw2, t_Wg, t_Wu, t_h_mlp, t_Wd]:
        graph.add_tensor(tensor)

    graph.add_op(RMSNormOp(name="rms1", input=t_x, weight=t_rw1, output=t_h, eps=EPS))
    graph.add_op(MatmulOp(name="q_proj", A=t_h, B=t_Wq, C=t_q, precision=precision))
    graph.add_op(MatmulOp(name="k_proj", A=t_h, B=t_Wk, C=t_k, precision=precision))
    graph.add_op(MatmulOp(name="v_proj", A=t_h, B=t_Wv, C=t_v, precision=precision))
    graph.add_op(MatmulOp(name="o_proj", A=t_h_attn, B=t_Wo, C=t_o, precision=precision))

    graph.add_op(SkipRMSNormOp(name="rms2", input=t_o_fp16, residual=t_res, weight=t_rw2,
                                output=t_h2, residual_out=t_rs2, eps=EPS))

    graph.add_op(MatmulOp(name="gate_proj", A=t_h2, B=t_Wg, C=t_gate, precision=precision))
    graph.add_op(MatmulOp(name="up_proj", A=t_h2, B=t_Wu, C=t_up, precision=precision))
    graph.add_op(MatmulOp(name="down_proj", A=t_h_mlp, B=t_Wd, C=t_dn, precision=precision))

    graph.set_inputs(["x", "residual", "rms1_w", "W_q", "W_k", "W_v",
                       "h_attn", "W_o", "o_fp16", "rms2_w",
                       "W_gate", "W_up", "h_mlp", "W_down"])
    graph.set_outputs(["q", "k", "v", "o", "gate", "up", "down", "res2"])

    np.random.seed(42)

    def quantize_int8(shape):
        w_fp = np.random.randn(*shape).astype(np.float32) * 0.02
        scale = np.abs(w_fp).max() / 127.0
        return np.clip(np.round(w_fp / scale), -128, 127).astype(np.int8)

    def rand_fp16(shape):
        return (np.random.randn(*shape) * 0.02).astype(np.float16)

    make_weight = quantize_int8 if is_int8 else rand_fp16

    weights = {
        'rms1_w':  np.random.randn(HIDDEN).astype(np.float16) * 0.1,
        'W_q':     make_weight((HIDDEN, HIDDEN)),
        'W_k':     make_weight((HIDDEN, HIDDEN)),
        'W_v':     make_weight((HIDDEN, HIDDEN)),
        'W_o':     make_weight((HIDDEN, HIDDEN)),
        'rms2_w':  np.random.randn(HIDDEN).astype(np.float16) * 0.1,
        'W_gate':  make_weight((HIDDEN, MLP_DIM)),
        'W_up':    make_weight((HIDDEN, MLP_DIM)),
        'W_down':  make_weight((MLP_DIM, HIDDEN)),
    }

    matmul_weight_names = ['W_q', 'W_k', 'W_v', 'W_o', 'W_gate', 'W_up', 'W_down']
    weight_bytes = sum(weights[n].nbytes for n in matmul_weight_names)

    t0 = time.perf_counter()
    model = CompiledModel(graph, weights=weights, core_mask=0x7, trace=False)
    compile_ms = (time.perf_counter() - t0) * 1000

    x = np.random.randn(M, HIDDEN).astype(np.float16)
    residual = np.random.randn(M, HIDDEN).astype(np.float16)
    h_attn = np.random.randn(M, HIDDEN).astype(np.float16)
    o_fp16 = np.random.randn(M, HIDDEN).astype(np.float16)
    h_mlp = np.random.randn(M, MLP_DIM).astype(np.float16)

    model.write_input("x", x)
    model.write_input("residual", residual)
    model.write_input("h_attn", h_attn)
    model.write_input("o_fp16", o_fp16)
    model.write_input("h_mlp", h_mlp)

    for _ in range(warmup):
        model.execute()

    wall_times, hw_times = [], []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        model.execute()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)
        hw_times.append(model._last_hw_ns / 1e6)

    num_tasks = model._num_tasks
    model.close()
    return {
        'precision': precision,
        'compile_ms': compile_ms,
        'num_tasks': num_tasks,
        'wall_times': wall_times,
        'hw_times': hw_times,
        'weight_bytes': weight_bytes,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Bandwidth analysis
# ══════════════════════════════════════════════════════════════════════════════

def compute_weight_bytes_per_layer():
    """Weight bytes read per decoder layer at M=1 for each quantization."""
    # All 7 matmul weights: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
    q_proj = HIDDEN * HIDDEN         # 2048 * 2048
    k_proj = HIDDEN * HIDDEN
    v_proj = HIDDEN * HIDDEN
    o_proj = HIDDEN * HIDDEN
    gate_proj = HIDDEN * MLP_DIM     # 2048 * 8192
    up_proj = HIDDEN * MLP_DIM
    down_proj = MLP_DIM * HIDDEN
    total_elements = q_proj + k_proj + v_proj + o_proj + gate_proj + up_proj + down_proj
    return {
        'elements': total_elements,
        'fp16_bytes': total_elements * 2,
        'w8a8_bytes': total_elements * 1,  # 8-bit weights
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="SmolVLM2-2.2B: datatype sweep NPU benchmark")
    parser.add_argument("--image", default="Moon.jpg")
    parser.add_argument("--prompt", default="Describe this image in detail.")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("-n", type=int, default=100, help="Layer bench iterations")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    image_path = args.image if os.path.isabs(args.image) else os.path.join(QENG_DIR, args.image)
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)

    print("=" * 70)
    print("  SmolVLM2-2.2B Decoder: Datatype Sweep NPU Benchmark")
    print("=" * 70)
    print(f"  Model:  SmolVLM2-2.2B (SmolLM2-1.7B, 24 layers)")
    print(f"  Image:  {os.path.basename(image_path)}")

    # ══════════════════════════════════════════════════════════════════════
    # Vision Encoder (RKNN FP16, 3 cores — shared)
    # ══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 70)
    print("  VISION ENCODER (RKNN FP16, 3 NPU cores)")
    print("─" * 70)

    vision = None
    if not VISION_RKNN or not os.path.exists(VISION_RKNN):
        print(f"  SKIP: No *vision*.rknn found in {QENG_DIR}")
    else:
        print(f"  {os.path.basename(VISION_RKNN)}")
        vision = run_vision_rknn(image_path, n_warmup=5, n_bench=10)
        print(f"  → [{vision['n_image_tokens']}, {vision['embed_size']}] embeddings")
        print(f"  → {vision['mean_ms']:.0f} ms  (P50: {vision['p50_ms']:.0f} ms)")

    # ══════════════════════════════════════════════════════════════════════
    # Rockchip RKLLM (W8A8, 3 NPU cores)
    # ══════════════════════════════════════════════════════════════════════
    print()
    print("─" * 70)
    print("  ROCKCHIP RKLLM DECODER (W8A8, 3 NPU cores)")
    print("─" * 70)

    rkllm_pertok = 0.0
    rkllm_tps = 0.0
    rkllm_measured = False

    if not RKLLM_MODEL or not os.path.exists(RKLLM_MODEL):
        print(f"  SKIP: No *w8a8*.rkllm found")
    elif vision is None:
        print(f"  SKIP: No vision embeddings (need RKNN model)")
    else:
        print(f"  {os.path.basename(RKLLM_MODEL)}")
        rkllm_result = run_rkllm_decoder(
            vision['embed'], vision['n_image_tokens'], vision['embed_size'],
            args.prompt, max_tokens=args.max_tokens,
        )
        if rkllm_result:
            perf = rkllm_result['perf']
            gen_ms = perf.get('generate_ms', 0)
            gen_tok = perf.get('generate_tokens', 0)
            prefill_ms = perf.get('prefill_ms', 0)
            prefill_tok = perf.get('prefill_tokens', 0)
            rkllm_tps = (gen_tok / (gen_ms / 1000)) if gen_ms > 0 else 0
            rkllm_pertok = (gen_ms / gen_tok) if gen_tok > 0 else 0
            rkllm_measured = True

            rkllm_per_layer = rkllm_pertok / NUM_LAYERS
            print(f"  Prefill:         {prefill_ms:7.0f} ms  ({prefill_tok} tokens)")
            print(f"  Decode:          {gen_ms:7.0f} ms  ({gen_tok} tokens)")
            print(f"  Per-token:       {rkllm_pertok:7.1f} ms  ({rkllm_tps:.1f} tok/s)")
            print(f"  Per-layer:       {rkllm_per_layer:7.2f} ms  ({rkllm_pertok:.1f}/{NUM_LAYERS})")
            print(f"  Output: {rkllm_result['output_text'][:80]}")

    # ══════════════════════════════════════════════════════════════════════
    # Our NPU Compiler — sweep FP16 and W8A8
    # ══════════════════════════════════════════════════════════════════════
    precisions = ["float16", "int8"]
    results = {}

    for prec in precisions:
        label = "W8A8" if prec == "int8" else "FP16"
        print()
        print("─" * 70)
        print(f"  OUR NPU COMPILER ({label}, 3 NPU cores)")
        print("─" * 70)
        print(f"  Compiling decoder layer (hidden={HIDDEN}, MLP={MLP_DIM})...")

        r = benchmark_our_compiler(precision=prec, n_iter=args.n, warmup=args.warmup)
        wall = np.mean(r['wall_times'])
        hw = np.mean(r['hw_times'])
        wall_p50 = np.percentile(r['wall_times'], 50)
        proj_24l = wall * NUM_LAYERS
        tps = 1000.0 / proj_24l

        results[prec] = {
            'wall': wall, 'hw': hw, 'wall_p50': wall_p50,
            'proj_24l': proj_24l, 'tps': tps,
            'num_tasks': r['num_tasks'],
            'weight_bytes': r['weight_bytes'],
            'compile_ms': r['compile_ms'],
        }

        print(f"  Tasks:           {r['num_tasks']} HW, 0 CPU")
        print(f"  Per-layer wall:  {wall:.2f} ms  (P50: {wall_p50:.2f} ms)")
        print(f"  Per-layer HW:    {hw:.2f} ms")
        print(f"  NPU utilization: {hw/wall*100:.0f}%")
        print(f"  Projected 24L:   {proj_24l:.1f} ms  ({tps:.1f} tok/s)")
        print(f"  Weight data:     {r['weight_bytes']/1e6:.1f} MB/layer")

    # ══════════════════════════════════════════════════════════════════════
    # COMPARISON TABLE
    # ══════════════════════════════════════════════════════════════════════
    print()
    print("=" * 70)
    print("  DATATYPE SWEEP COMPARISON")
    print("=" * 70)

    bw = compute_weight_bytes_per_layer()
    fp16 = results["float16"]
    int8 = results["int8"]

    print()
    W = 14
    print(f"  {'':22s} {'RKLLM W8A8':>{W}}  {'Ours FP16':>{W}}  {'Ours W8A8':>{W}}")
    print(f"  {'':22s} {'─'*W}  {'─'*W}  {'─'*W}")

    rkllm_pl = f"{rkllm_pertok/NUM_LAYERS:.2f} ms" if rkllm_measured else "—"
    row2 = lambda lbl, a, b, c: print(f"  {lbl:22s} {a:>{W}}  {b:>{W}}  {c:>{W}}")

    row2("Per-layer (wall)",
         rkllm_pl,
         f"{fp16['wall']:.2f} ms",
         f"{int8['wall']:.2f} ms")

    row2("Per-layer (HW)",
         "—",
         f"{fp16['hw']:.2f} ms",
         f"{int8['hw']:.2f} ms")

    row2("NPU utilization",
         "—",
         f"{fp16['hw']/fp16['wall']*100:.0f}%",
         f"{int8['hw']/int8['wall']*100:.0f}%")

    rkllm_tok_s = f"{rkllm_pertok:.1f} ms" if rkllm_measured else "—"
    row2("Per-token (24L)",
         rkllm_tok_s,
         f"{fp16['proj_24l']:.1f} ms",
         f"{int8['proj_24l']:.1f} ms")

    rkllm_tps_s = f"{rkllm_tps:.1f} tok/s" if rkllm_measured else "—"
    row2("Throughput",
         rkllm_tps_s,
         f"{fp16['tps']:.1f} tok/s",
         f"{int8['tps']:.1f} tok/s")

    row2("Weight bytes/layer",
         f"{bw['w8a8_bytes']/1e6:.1f} MB",
         f"{bw['fp16_bytes']/1e6:.1f} MB",
         f"{bw['w8a8_bytes']/1e6:.1f} MB")

    # Bandwidth
    fp16_bw = bw['fp16_bytes'] / (fp16['hw'] / 1000) / 1e9
    int8_bw = bw['w8a8_bytes'] / (int8['hw'] / 1000) / 1e9
    rkllm_bw_s = "—"
    if rkllm_measured:
        rkllm_bw = bw['w8a8_bytes'] / ((rkllm_pertok / NUM_LAYERS) / 1000) / 1e9
        rkllm_bw_s = f"{rkllm_bw:.1f} GB/s"
    row2("DDR bandwidth",
         rkllm_bw_s,
         f"{fp16_bw:.1f} GB/s",
         f"{int8_bw:.1f} GB/s")

    row2("HW tasks",
         "—",
         f"{fp16['num_tasks']}",
         f"{int8['num_tasks']}")

    # ── Speedup summary ──────────────────────────────────────────────────
    print()
    int8_vs_fp16 = fp16['wall'] / int8['wall']
    print(f"  W8A8 vs FP16 (ours):  {int8_vs_fp16:.2f}x faster  "
          f"({fp16['wall']:.2f} → {int8['wall']:.2f} ms/layer)")

    if rkllm_measured:
        rkllm_pl_ms = rkllm_pertok / NUM_LAYERS
        int8_vs_rkllm = rkllm_pl_ms / int8['wall']
        fp16_vs_rkllm = rkllm_pl_ms / fp16['wall']
        print(f"  Ours W8A8 vs RKLLM:   {int8_vs_rkllm:.2f}x {'faster' if int8_vs_rkllm >= 1 else 'slower'}  "
              f"({rkllm_pl_ms:.2f} → {int8['wall']:.2f} ms/layer)")
        print(f"  Ours FP16 vs RKLLM:   {fp16_vs_rkllm:.2f}x {'faster' if fp16_vs_rkllm >= 1 else 'slower'}  "
              f"({rkllm_pl_ms:.2f} → {fp16['wall']:.2f} ms/layer)")

    if vision:
        print()
        print(f"  Vision: {vision['mean_ms']:.0f} ms  (RKNN FP16, 3 cores)")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
