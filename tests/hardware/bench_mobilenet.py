#!/usr/bin/env python3
"""MobileNetV2 inference benchmark: our NPU compiler vs RKNNLite.

Usage:
    python3 tests/hardware/bench_mobilenet.py                # both runtimes
    python3 tests/hardware/bench_mobilenet.py --rknnlite     # RKNNLite only
    python3 tests/hardware/bench_mobilenet.py --ours         # our compiler only
    python3 tests/hardware/bench_mobilenet.py -n 100         # 100 iterations
"""
import argparse
import os
import sys
import time

import numpy as np

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

ONNX_PATH = os.path.join(SCRIPT_DIR, 'sweep_models/mobilenet/mobilenetv2-12.onnx')
RKNN_PATH = os.path.join(SCRIPT_DIR, 'sweep_models/mobilenet/mobilenet_v2_fp16.rknn')


# ===================================================================
# ONNX → OpGraph builder
# ===================================================================

def load_mobilenetv2(max_ops=None):
    """Load MobileNetV2 from ONNX and build OpGraph + weights dict.

    Args:
        max_ops: If set, stop after this many ops (for incremental testing).

    Fuses Conv+Clip(relu6) and Conv+Add(residual) pairs.
    Implements GlobalAveragePool as depthwise conv with uniform 1/49 weights.
    Implements Gemm as MatmulOp with transposed weights + bias.

    Returns:
        (OpGraph, weights_dict) where weights_dict maps tensor name to numpy array.
    """
    import onnx
    from onnx import numpy_helper
    from npu.ir import Tensor, Conv2DOp, MatmulOp, OpGraph

    model = onnx.load(ONNX_PATH)
    g = model.graph

    # Extract all initializers (weights + biases)
    inits = {}
    for init in g.initializer:
        inits[init.name] = numpy_helper.to_array(init)

    nodes = list(g.node)

    # Pre-build Clip fusion map: conv_output_name → clip_output_name
    clip_map = {}
    for n in nodes:
        if n.op_type == 'Clip':
            clip_map[n.input[0]] = n.output[0]

    # Build OpGraph
    op_graph = OpGraph()
    weights_dict = {}

    # ONNX tensor name → IR Tensor object
    tensor_map = {}

    # Create graph input: ONNX [1,3,224,224] NCHW → our [224,224,3] HWC
    input_t = Tensor(name="input", shape=(224, 224, 3), dtype="float16")
    op_graph.add_tensor(input_t)
    tensor_map['input'] = input_t

    op_idx = 0
    input_names = ["input"]

    for i, n in enumerate(nodes):
        if n.op_type == 'Conv':
            # --- Input ---
            inp_t = tensor_map[n.input[0]]
            H, W, C = inp_t.shape

            # --- Weight & bias ---
            w_data = inits[n.input[1]]  # [N, C/g, kH, kW]
            b_data = inits[n.input[2]] if len(n.input) > 2 else None
            N_out = w_data.shape[0]
            kH, kW = w_data.shape[2], w_data.shape[3]

            # --- Attributes ---
            group = 1
            stride_h, stride_w = 1, 1
            pads = (0, 0, 0, 0)
            for a in n.attribute:
                if a.name == 'group':
                    group = a.i
                elif a.name == 'strides':
                    stride_h, stride_w = a.ints[0], a.ints[1]
                elif a.name == 'pads':
                    pads = tuple(a.ints)  # (top, left, bottom, right)

            # ONNX pads: [top, left, bottom, right]
            # Our convention: (top, bottom, left, right)
            pad_top, pad_left, pad_bottom, pad_right = pads
            padding = (pad_top, pad_bottom, pad_left, pad_right)
            stride = (stride_h, stride_w)

            # --- Output spatial dims ---
            H_out = (H + pad_top + pad_bottom - kH) // stride_h + 1
            W_out = (W + pad_left + pad_right - kW) // stride_w + 1

            # --- Check for fused Clip (relu6) ---
            conv_out_name = n.output[0]
            has_clip = conv_out_name in clip_map
            effective_out = clip_map[conv_out_name] if has_clip else conv_out_name

            # --- Check for fused Add (residual) ---
            residual_t = None
            final_out_name = effective_out
            for j in range(i + 1, min(i + 5, len(nodes))):
                nj = nodes[j]
                if nj.op_type == 'Add' and effective_out in nj.input:
                    skip_name = [x for x in nj.input if x != effective_out][0]
                    residual_t = tensor_map[skip_name]
                    final_out_name = nj.output[0]
                    break

            # --- Create IR tensors ---
            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=w_data.shape, dtype="float16")
            op_graph.add_tensor(w_tensor)
            weights_dict[wt_name] = w_data
            input_names.append(wt_name)

            bias_tensor = None
            if b_data is not None:
                bt_name = f"b{op_idx}"
                bias_tensor = Tensor(name=bt_name, shape=b_data.shape, dtype="float32")
                op_graph.add_tensor(bias_tensor)
                weights_dict[bt_name] = b_data
                input_names.append(bt_name)

            ot_name = f"t{op_idx}"
            out_tensor = Tensor(name=ot_name, shape=(H_out, W_out, N_out), dtype="float16")
            op_graph.add_tensor(out_tensor)

            # --- Create Conv2DOp ---
            conv_op = Conv2DOp(
                name=f"conv{op_idx}",
                input=inp_t,
                weight=w_tensor,
                output=out_tensor,
                kernel_size=(kH, kW),
                strides=stride,
                padding=padding,
                relu=has_clip,
                clip_max=6.0 if has_clip else 0.0,   # ReLU6 (Clip(0, 6))
                bias=bias_tensor,
                residual=residual_t,
                mode=0,
                groups=group,
            )
            op_graph.add_op(conv_op)

            # Map ONNX tensor names to our output tensor
            tensor_map[conv_out_name] = out_tensor
            if has_clip:
                tensor_map[clip_map[conv_out_name]] = out_tensor
            if residual_t is not None:
                tensor_map[final_out_name] = out_tensor

            op_idx += 1
            if max_ops and op_idx >= max_ops:
                break

        elif n.op_type == 'GlobalAveragePool':
            # Implement as depthwise conv with uniform 1/(H*W) weights
            inp_t = tensor_map[n.input[0]]
            H, W, C = inp_t.shape  # 7, 7, 1280

            # Depthwise weight: [C, 1, H, W] = [1280, 1, 7, 7]
            gap_w = np.full((C, 1, H, W), 1.0 / (H * W), dtype=np.float32)
            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=gap_w.shape, dtype="float16")
            op_graph.add_tensor(w_tensor)
            weights_dict[wt_name] = gap_w
            input_names.append(wt_name)

            # Output: [1, C] for direct matmul input (M=1, K=C)
            # Both conv2d output [N_al/8, M_pad, 1, 8] and matmul input
            # [K_al/8, Mp, 1, 8] are contiguous 1280 FP16 values when M=1.
            ot_name = f"t{op_idx}"
            out_tensor = Tensor(name=ot_name, shape=(1, C), dtype="float16")
            op_graph.add_tensor(out_tensor)

            gap_op = Conv2DOp(
                name=f"conv{op_idx}",
                input=inp_t,
                weight=w_tensor,
                output=out_tensor,
                kernel_size=(H, W),
                strides=(1, 1),
                padding=(0, 0, 0, 0),
                relu=False,
                mode=0,
                groups=C,
            )
            op_graph.add_op(gap_op)

            tensor_map[n.output[0]] = out_tensor
            op_idx += 1
            if max_ops and op_idx >= max_ops:
                break

        elif n.op_type == 'Reshape':
            # Pass-through: map output to same tensor as input
            if n.input[0] in tensor_map:
                tensor_map[n.output[0]] = tensor_map[n.input[0]]

        elif n.op_type == 'Gemm':
            # Gemm: Y = alpha * A @ B^T + beta * C (transB=1)
            inp_t = tensor_map[n.input[0]]  # [1, 1280]

            w_data = inits[n.input[1]]  # [1000, 1280]
            b_data = inits[n.input[2]]  # [1000]

            # Transpose weight for our MatmulOp: B = [K, N] = [1280, 1000]
            w_data_t = w_data.T.copy()

            M, K = inp_t.shape  # 1, 1280
            N = w_data_t.shape[1]  # 1000

            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=(K, N), dtype="float16")
            op_graph.add_tensor(w_tensor)
            weights_dict[wt_name] = w_data_t
            input_names.append(wt_name)

            bt_name = f"b{op_idx}"
            bias_tensor = Tensor(name=bt_name, shape=(N,), dtype="float32")
            op_graph.add_tensor(bias_tensor)
            weights_dict[bt_name] = b_data
            input_names.append(bt_name)

            out_tensor = Tensor(name="output", shape=(M, N), dtype="float16")
            op_graph.add_tensor(out_tensor)

            matmul_op = MatmulOp(
                name="fc",
                A=inp_t,
                B=w_tensor,
                C=out_tensor,
                bias=bias_tensor,
            )
            op_graph.add_op(matmul_op)

            tensor_map[n.output[0]] = out_tensor
            op_idx += 1
            if max_ops and op_idx >= max_ops:
                break

        # Skip: Clip (fused), Add (fused), Shape, Constant, Gather,
        #        Unsqueeze, Concat (only used for Reshape dim computation)

    # Determine output: last tensor added
    if max_ops and op_idx < 54:
        last_out = f"t{op_idx - 1}"
        op_graph.set_outputs([last_out])
    else:
        op_graph.set_outputs(["output"])

    op_graph.set_inputs(input_names)
    load_mobilenetv2.tensor_map = tensor_map   # ONNX name -> IR tensor (for debugging)

    return op_graph, weights_dict


# ===================================================================
# RKNNLite benchmark
# ===================================================================

def benchmark_rknnlite(n_iter=50, warmup=10):
    """Benchmark RKNNLite runtime."""
    try:
        from rknnlite.api import RKNNLite
    except ImportError:
        print("  RKNNLite not installed, skipping.")
        return None

    rknn = RKNNLite(verbose=False)
    ret = rknn.load_rknn(RKNN_PATH)
    if ret != 0:
        print(f"  Failed to load RKNN model: {ret}")
        return None

    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    if ret != 0:
        print(f"  Failed to init RKNN runtime: {ret}")
        return None

    # Random input (NHWC uint8 — standard for MobileNet)
    np.random.seed(42)
    img = np.random.randint(0, 256, (1, 224, 224, 3), dtype=np.uint8)

    # Warmup
    print(f"  Warmup ({warmup} iterations)...")
    for _ in range(warmup):
        rknn.inference(inputs=[img])

    # Benchmark
    print(f"  Benchmarking ({n_iter} iterations)...")
    times = []
    outputs = None
    for j in range(n_iter):
        t0 = time.perf_counter()
        result = rknn.inference(inputs=[img])
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms
        if j == 0:
            outputs = result

    rknn.release()
    return times, outputs


# ===================================================================
# Our compiler benchmark
# ===================================================================

def benchmark_ours(n_iter=50, warmup=10):
    """Benchmark our NPU compiler."""
    from npu.runtime import CompiledModel

    print("  Loading ONNX model and building graph...")
    graph, weights = load_mobilenetv2()
    print(f"  Graph: {len(graph.ops)} ops, {len(graph.tensors)} tensors, "
          f"{len(weights)} weight arrays")

    print("  Compiling...")
    t0 = time.perf_counter()

    np.random.seed(42)
    img = np.random.randn(224, 224, 3).astype(np.float32) * 0.5

    with CompiledModel(graph, weights=weights) as model:
        t1 = time.perf_counter()
        print(f"  Compiled in {(t1-t0)*1000:.0f}ms "
              f"({model._num_tasks} tasks)")

        # Warmup
        print(f"  Warmup ({warmup} iterations)...")
        for _ in range(warmup):
            model(input=img)

        # Benchmark
        print(f"  Benchmarking ({n_iter} iterations)...")
        wall_times = []
        hw_times = []
        outputs = None
        for j in range(n_iter):
            t0 = time.perf_counter()
            result = model(input=img)
            t1 = time.perf_counter()
            wall_times.append((t1 - t0) * 1000)  # ms
            hw_times.append(model._last_hw_ns / 1e6)  # ns → ms
            if j == 0:
                outputs = result

    return wall_times, hw_times, outputs


# ===================================================================
# Statistics
# ===================================================================

def print_stats(name, times):
    """Print timing statistics."""
    times = np.array(times)
    n = len(times)
    print(f"\n{'='*60}")
    print(f"  {name}: {n} iterations")
    print(f"{'='*60}")
    print(f"  Mean:       {np.mean(times):8.3f} ms")
    print(f"  Stddev:     {np.std(times):8.3f} ms")
    print(f"  Min:        {np.min(times):8.3f} ms")
    print(f"  Max:        {np.max(times):8.3f} ms")
    print(f"  P50:        {np.percentile(times, 50):8.3f} ms")
    print(f"  P95:        {np.percentile(times, 95):8.3f} ms")
    print(f"  P99:        {np.percentile(times, 99):8.3f} ms")
    print(f"  Throughput: {1000.0 / np.mean(times):8.1f} inf/s")


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="MobileNetV2 NPU Benchmark")
    parser.add_argument('--rknnlite', action='store_true', help="RKNNLite only")
    parser.add_argument('--ours', action='store_true', help="Our compiler only")
    parser.add_argument('-n', type=int, default=50, help="Number of iterations")
    parser.add_argument('--warmup', type=int, default=10, help="Warmup iterations")
    args = parser.parse_args()

    run_both = not args.rknnlite and not args.ours

    rknn_results = None
    our_results = None

    if args.rknnlite or run_both:
        print("\n--- RKNNLite Benchmark ---")
        rknn_results = benchmark_rknnlite(args.n, args.warmup)
        if rknn_results:
            times, _ = rknn_results
            print_stats("RKNNLite (wall-clock)", times)

    if args.ours or run_both:
        print("\n--- Our Compiler Benchmark ---")
        our_results = benchmark_ours(args.n, args.warmup)
        if our_results:
            wall_times, hw_times, _ = our_results
            print_stats("Ours (wall-clock)", wall_times)
            print_stats("Ours (hw_elapse_time)", hw_times)

            # NPU utilization
            mean_wall = np.mean(wall_times)
            mean_hw = np.mean(hw_times)
            if mean_wall > 0:
                print(f"\n  NPU utilization: {mean_hw/mean_wall*100:.1f}% "
                      f"(hw={mean_hw:.3f}ms / wall={mean_wall:.3f}ms)")

    # Accuracy comparison
    if run_both and rknn_results and our_results:
        _, rknn_out = rknn_results
        _, _, our_out = our_results

        print(f"\n{'='*60}")
        print(f"  Accuracy Sanity Check")
        print(f"{'='*60}")

        if rknn_out and our_out and 'output' in our_out:
            rknn_logits = np.array(rknn_out[0]).flatten()
            our_logits = our_out['output'].flatten()[:1000]

            rknn_top5 = np.argsort(rknn_logits)[-5:][::-1]
            our_top5 = np.argsort(our_logits)[-5:][::-1]

            print(f"  RKNNLite top-5: {rknn_top5.tolist()}")
            print(f"  Ours     top-5: {our_top5.tolist()}")
            overlap = len(set(rknn_top5) & set(our_top5))
            print(f"  Overlap: {overlap}/5")


if __name__ == '__main__':
    main()
