#!/usr/bin/env python3
"""ResNet50-v2 inference benchmark: our NPU compiler vs RKNNLite.

Demonstrates BN folding, CPU MaxPool (stopgap until PPU support), and
residual connections on a second model beyond MobileNetV2.

Usage:
    python3 tests/hardware/bench_resnet.py --ours -n 10
    python3 tests/hardware/bench_resnet.py --ours -n 1 --trace
"""
import argparse
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

ONNX_PATH = os.path.expanduser('~/code/rknn_model_zoo/examples/resnet/model/resnet50-v2-7.onnx')


# ===================================================================
# BN folding
# ===================================================================

def fold_bn_into_conv(conv_weight, gamma, beta, mean, var, eps=1e-5,
                      conv_bias=None):
    """Fold BatchNormalization into Conv weights.

    BN: y = gamma * (x - mean) / sqrt(var + eps) + beta
    Conv+BN: y = Conv(x, w*scale) + (b - mean)*scale + beta
    where scale = gamma / sqrt(var + eps)

    Returns (new_weight, new_bias).
    """
    scale = gamma / np.sqrt(var + eps)
    # scale is [N_out], broadcast over [N_out, C_in/g, kH, kW]
    new_weight = conv_weight * scale.reshape(-1, 1, 1, 1)
    if conv_bias is not None:
        new_bias = (conv_bias - mean) * scale + beta
    else:
        new_bias = -mean * scale + beta
    return new_weight, new_bias


def bn_to_depthwise_conv(gamma, beta, mean, var, eps=1e-5):
    """Convert a standalone BN into depthwise 1x1 Conv weights + bias.

    BN(x)_c = scale_c * x_c + offset_c
    This is equivalent to a depthwise 1x1 conv with weight=scale, bias=offset.

    Returns (weight [C,1,1,1], bias [C]).
    """
    scale = gamma / np.sqrt(var + eps)
    offset = -mean * scale + beta
    weight = scale.reshape(-1, 1, 1, 1)
    return weight, offset


# ===================================================================
# CPU MaxPool (stopgap until PPU support)
# ===================================================================

def maxpool_3x3_s2_p1(x):
    """3x3 MaxPool with stride 2 and padding 1.

    Input: [H, W, C] float32
    Output: [H_out, W_out, C] float32  where H_out = (H+1)//2
    """
    H, W, C = x.shape
    # Pad input
    padded = np.full((H + 2, W + 2, C), -np.inf, dtype=x.dtype)
    padded[1:H+1, 1:W+1, :] = x
    H_out = (H + 1) // 2
    W_out = (W + 1) // 2
    result = np.empty((H_out, W_out, C), dtype=x.dtype)
    for h in range(H_out):
        for w in range(W_out):
            sh, sw = h * 2, w * 2
            result[h, w, :] = padded[sh:sh+3, sw:sw+3, :].max(axis=(0, 1))
    return result


# ===================================================================
# ONNX → OpGraph builder
# ===================================================================

def load_resnet50():
    """Load ResNet50-v2 from ONNX and build two OpGraphs.

    Returns (stem_graph, stem_weights, body_graph, body_weights, bn0_params)

    Architecture: BN0(input) → Conv0+BN1+ReLU → MaxPool → body
    The stem graph handles BN0→Conv0+BN1+ReLU.
    The body graph handles everything after MaxPool.
    BN0 is applied on CPU before stem inference.
    """
    import onnx
    from onnx import numpy_helper
    from npu.ir import Tensor, Conv2DOp, MatmulOp, OpGraph

    model = onnx.load(ONNX_PATH)
    g = model.graph

    # Extract all initializers
    inits = {}
    for init in g.initializer:
        inits[init.name] = numpy_helper.to_array(init)

    nodes = list(g.node)

    # Build output→node and node_idx→node maps
    output_to_idx = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            output_to_idx[o] = i

    # Extract BN parameters by node index
    def get_bn_params(node):
        gamma = inits[node.input[1]]
        beta = inits[node.input[2]]
        mean = inits[node.input[3]]
        var = inits[node.input[4]]
        attrs = {a.name: a for a in node.attribute}
        eps = attrs['epsilon'].f if 'epsilon' in attrs else 1e-5
        return gamma, beta, mean, var, eps

    # --- Node 0: Input BN (apply on CPU) ---
    bn0 = get_bn_params(nodes[0])

    # --- Build stem graph: Conv0 + BN1 + ReLU ---
    # After CPU preprocessing with BN0, input is [224, 224, 3]
    # Conv0: 7x7, stride 2, pad 3 → 112x112x64
    conv0_w = inits[nodes[1].input[1]]  # [64, 3, 7, 7]
    bn1_params = get_bn_params(nodes[2])
    # Fold BN1 into Conv0
    stem_w, stem_b = fold_bn_into_conv(conv0_w, *bn1_params)
    # ReLU (node 3) fused

    stem_graph = OpGraph()
    stem_weights = {}

    inp_t = Tensor(name="input", shape=(224, 224, 3), dtype="float16")
    stem_graph.add_tensor(inp_t)
    w_t = Tensor(name="w0", shape=stem_w.shape, dtype="float16")
    stem_graph.add_tensor(w_t)
    stem_weights["w0"] = stem_w
    b_t = Tensor(name="b0", shape=stem_b.shape, dtype="float32")
    stem_graph.add_tensor(b_t)
    stem_weights["b0"] = stem_b

    out_t = Tensor(name="stem_out", shape=(112, 112, 64), dtype="float16")
    stem_graph.add_tensor(out_t)

    stem_graph.add_op(Conv2DOp(
        name="conv0", input=inp_t, weight=w_t, output=out_t,
        kernel_size=(7, 7), strides=(2, 2),
        padding=(3, 3, 3, 3),  # top, bottom, left, right
        relu=True, bias=b_t, mode=0, groups=1,
    ))
    stem_graph.set_inputs(["input", "w0", "b0"])
    stem_graph.set_outputs(["stem_out"])

    # --- Build body graph: everything after MaxPool ---
    # Input: 56x56x64 (after MaxPool)
    body_graph = OpGraph()
    body_weights = {}

    # ONNX tensor name → IR Tensor
    tensor_map = {}

    body_input = Tensor(name="input", shape=(56, 56, 64), dtype="float16")
    body_graph.add_tensor(body_input)
    tensor_map[nodes[4].output[0]] = body_input  # pool0_fwd → input
    input_names = ["input"]

    op_idx = 0

    # Process nodes 5..end
    i = 5
    while i < len(nodes):
        n = nodes[i]

        if n.op_type == 'BatchNormalization':
            # Standalone BN (pre-activation): implement as DW 1x1 Conv
            bn_params = get_bn_params(n)
            dw_w, dw_b = bn_to_depthwise_conv(*bn_params)
            C = dw_w.shape[0]

            inp_t = tensor_map[n.input[0]]
            H, W, C_in = inp_t.shape

            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=dw_w.shape, dtype="float16")
            body_graph.add_tensor(w_tensor)
            body_weights[wt_name] = dw_w
            input_names.append(wt_name)

            bt_name = f"b{op_idx}"
            bias_tensor = Tensor(name=bt_name, shape=dw_b.shape, dtype="float32")
            body_graph.add_tensor(bias_tensor)
            body_weights[bt_name] = dw_b
            input_names.append(bt_name)

            # Check if next node is ReLU
            has_relu = (i + 1 < len(nodes) and nodes[i + 1].op_type == 'Relu'
                        and nodes[i + 1].input[0] == n.output[0])

            ot_name = f"t{op_idx}"
            out_tensor = Tensor(name=ot_name, shape=(H, W, C), dtype="float16")
            body_graph.add_tensor(out_tensor)

            body_graph.add_op(Conv2DOp(
                name=f"bn_dw{op_idx}", input=inp_t, weight=w_tensor,
                output=out_tensor, kernel_size=(1, 1), strides=(1, 1),
                padding=(0, 0, 0, 0), relu=has_relu, bias=bias_tensor,
                mode=0, groups=C,
            ))

            tensor_map[n.output[0]] = out_tensor
            if has_relu:
                tensor_map[nodes[i + 1].output[0]] = out_tensor
                i += 1  # skip ReLU

            op_idx += 1

        elif n.op_type == 'Conv':
            inp_t = tensor_map[n.input[0]]
            H, W, C_in = inp_t.shape

            conv_w = inits[n.input[1]]
            N_out = conv_w.shape[0]

            attrs = {a.name: a for a in n.attribute}
            ks = tuple(attrs['kernel_shape'].ints) if 'kernel_shape' in attrs else (1, 1)
            st = tuple(attrs['strides'].ints) if 'strides' in attrs else (1, 1)
            pads = tuple(attrs['pads'].ints) if 'pads' in attrs else (0, 0, 0, 0)
            group = attrs['group'].i if 'group' in attrs else 1
            pad_top, pad_left, pad_bottom, pad_right = pads
            padding = (pad_top, pad_bottom, pad_left, pad_right)

            H_out = (H + pad_top + pad_bottom - ks[0]) // st[0] + 1
            W_out = (W + pad_left + pad_right - ks[1]) // st[1] + 1

            # Check if next node is BN (fold it)
            has_bn = (i + 1 < len(nodes) and nodes[i + 1].op_type == 'BatchNormalization'
                      and nodes[i + 1].input[0] == n.output[0])
            if has_bn:
                bn_params = get_bn_params(nodes[i + 1])
                conv_w, conv_b = fold_bn_into_conv(conv_w, *bn_params)
                bn_out = nodes[i + 1].output[0]
                # Check if next-next is ReLU
                has_relu = (i + 2 < len(nodes) and nodes[i + 2].op_type == 'Relu'
                            and nodes[i + 2].input[0] == bn_out)
            else:
                conv_b = None
                has_relu = (i + 1 < len(nodes) and nodes[i + 1].op_type == 'Relu'
                            and nodes[i + 1].input[0] == n.output[0])

            # Create tensors
            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=conv_w.shape, dtype="float16")
            body_graph.add_tensor(w_tensor)
            body_weights[wt_name] = conv_w
            input_names.append(wt_name)

            bias_tensor = None
            if conv_b is not None:
                bt_name = f"b{op_idx}"
                bias_tensor = Tensor(name=bt_name, shape=conv_b.shape, dtype="float32")
                body_graph.add_tensor(bias_tensor)
                body_weights[bt_name] = conv_b
                input_names.append(bt_name)

            ot_name = f"t{op_idx}"
            out_tensor = Tensor(name=ot_name, shape=(H_out, W_out, N_out), dtype="float16")
            body_graph.add_tensor(out_tensor)

            # Check for residual Add after this Conv (for bottleneck expand Conv)
            residual_t = None
            effective_out = n.output[0]
            if has_bn:
                effective_out = bn_out
            if has_relu:
                effective_out = nodes[i + (2 if has_bn else 1)].output[0]
            # Look for Add consuming this output
            for j in range(i + 1, min(i + 5, len(nodes))):
                nj = nodes[j]
                if nj.op_type == 'Add' and effective_out in nj.input:
                    skip_name = [x for x in nj.input if x != effective_out][0]
                    if skip_name in tensor_map:
                        residual_t = tensor_map[skip_name]
                        tensor_map[nj.output[0]] = out_tensor
                    break

            body_graph.add_op(Conv2DOp(
                name=f"conv{op_idx}", input=inp_t, weight=w_tensor,
                output=out_tensor, kernel_size=ks, strides=st,
                padding=padding, relu=has_relu, bias=bias_tensor,
                residual=residual_t, mode=0, groups=group,
            ))

            # Map outputs
            tensor_map[n.output[0]] = out_tensor
            skip = 0
            if has_bn:
                tensor_map[nodes[i + 1].output[0]] = out_tensor
                skip += 1
            if has_relu:
                tensor_map[nodes[i + 1 + (1 if has_bn else 0)].output[0]] = out_tensor
                skip += 1

            i += skip
            op_idx += 1

        elif n.op_type == 'Add':
            # If not already fused into a Conv residual, skip
            # (the Conv handler above fuses Adds when possible)
            if n.output[0] not in tensor_map:
                # Unfused Add — shouldn't happen for ResNet50
                print(f"WARNING: unfused Add at node {i}: {n.output[0]}")
                # Map to first input as fallback
                tensor_map[n.output[0]] = tensor_map[n.input[0]]

        elif n.op_type == 'Relu':
            # Standalone ReLU (not fused) — shouldn't happen
            if n.input[0] in tensor_map and n.output[0] not in tensor_map:
                tensor_map[n.output[0]] = tensor_map[n.input[0]]

        elif n.op_type == 'GlobalAveragePool':
            inp_t = tensor_map[n.input[0]]
            H, W, C = inp_t.shape

            gap_w = np.full((C, 1, H, W), 1.0 / (H * W), dtype=np.float32)
            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=gap_w.shape, dtype="float16")
            body_graph.add_tensor(w_tensor)
            body_weights[wt_name] = gap_w
            input_names.append(wt_name)

            ot_name = f"t{op_idx}"
            out_tensor = Tensor(name=ot_name, shape=(1, C), dtype="float16")
            body_graph.add_tensor(out_tensor)

            body_graph.add_op(Conv2DOp(
                name=f"gap{op_idx}", input=inp_t, weight=w_tensor,
                output=out_tensor, kernel_size=(H, W), strides=(1, 1),
                padding=(0, 0, 0, 0), relu=False, mode=0, groups=C,
            ))
            tensor_map[n.output[0]] = out_tensor
            op_idx += 1

        elif n.op_type == 'Reshape':
            if n.input[0] in tensor_map:
                tensor_map[n.output[0]] = tensor_map[n.input[0]]

        elif n.op_type == 'Gemm':
            inp_t = tensor_map[n.input[0]]
            w_data = inits[n.input[1]]  # [1000, 2048]
            b_data = inits[n.input[2]]  # [1000]

            attrs = {a.name: a for a in n.attribute}
            transB = attrs.get('transB')
            if transB and transB.i:
                w_data = w_data.T.copy()

            M, K = inp_t.shape
            N = w_data.shape[1]

            wt_name = f"w{op_idx}"
            w_tensor = Tensor(name=wt_name, shape=(K, N), dtype="float16")
            body_graph.add_tensor(w_tensor)
            body_weights[wt_name] = w_data
            input_names.append(wt_name)

            bt_name = f"b{op_idx}"
            bias_tensor = Tensor(name=bt_name, shape=(N,), dtype="float32")
            body_graph.add_tensor(bias_tensor)
            body_weights[bt_name] = b_data
            input_names.append(bt_name)

            out_tensor = Tensor(name="output", shape=(M, N), dtype="float16")
            body_graph.add_tensor(out_tensor)

            body_graph.add_op(MatmulOp(
                name="fc", A=inp_t, B=w_tensor, C=out_tensor, bias=bias_tensor,
            ))
            tensor_map[n.output[0]] = out_tensor
            op_idx += 1

        i += 1

    body_graph.set_inputs(input_names)
    body_graph.set_outputs(["output"])

    return stem_graph, stem_weights, body_graph, body_weights, bn0


# ===================================================================
# Benchmark
# ===================================================================

def benchmark_ours(n_iter=50, warmup=10, trace=False):
    """Benchmark our NPU compiler on ResNet50."""
    from npu.runtime import CompiledModel

    print("  Loading ONNX model and building graphs...")
    stem_graph, stem_weights, body_graph, body_weights, bn0_params = load_resnet50()
    print(f"  Stem: {len(stem_graph.ops)} ops")
    print(f"  Body: {len(body_graph.ops)} ops, {len(body_weights)} weights")

    print("  Compiling stem...")
    t0 = time.perf_counter()
    stem_model = CompiledModel(stem_graph, weights=stem_weights, trace=trace)
    print(f"  Stem compiled: {stem_model._num_tasks} tasks")

    print("  Compiling body...")
    body_model = CompiledModel(body_graph, weights=body_weights, trace=trace)
    t1 = time.perf_counter()
    print(f"  Body compiled: {body_model._num_tasks} tasks")
    print(f"  Total compile time: {(t1-t0)*1000:.0f}ms")

    # Prepare input
    np.random.seed(42)
    img = np.random.randn(224, 224, 3).astype(np.float32)

    # Apply BN0 on CPU (input normalization)
    gamma, beta, mean, var, eps = bn0_params
    scale = gamma / np.sqrt(var + eps)
    offset = -mean * scale + beta
    img_bn = img * scale + offset

    try:
        # Warmup
        print(f"  Warmup ({warmup} iterations)...")
        for _ in range(warmup):
            stem_out = stem_model(input=img_bn)['stem_out']
            pool_out = maxpool_3x3_s2_p1(stem_out)
            result = body_model(input=pool_out)

        # Benchmark
        print(f"  Benchmarking ({n_iter} iterations)...")
        wall_times = []
        hw_times = []
        outputs = None
        for j in range(n_iter):
            t0 = time.perf_counter()
            stem_out = stem_model(input=img_bn)['stem_out']
            pool_out = maxpool_3x3_s2_p1(stem_out)
            result = body_model(input=pool_out)
            t1 = time.perf_counter()
            wall_times.append((t1 - t0) * 1000)
            hw_times.append((stem_model._last_hw_ns + body_model._last_hw_ns) / 1e6)
            if j == 0:
                outputs = result

        return wall_times, hw_times, outputs
    finally:
        stem_model.close()
        body_model.close()


def print_stats(name, times):
    """Print timing statistics."""
    times = np.array(times)
    print(f"\n{'='*60}")
    print(f"  {name}: {len(times)} iterations")
    print(f"{'='*60}")
    print(f"  Mean:       {np.mean(times):8.3f} ms")
    print(f"  Stddev:     {np.std(times):8.3f} ms")
    print(f"  Min:        {np.min(times):8.3f} ms")
    print(f"  Max:        {np.max(times):8.3f} ms")
    print(f"  Throughput: {1000.0 / np.mean(times):8.1f} inf/s")


def main():
    parser = argparse.ArgumentParser(description="ResNet50-v2 NPU Benchmark")
    parser.add_argument('--ours', action='store_true', help="Our compiler only")
    parser.add_argument('-n', type=int, default=10, help="Number of iterations")
    parser.add_argument('--warmup', type=int, default=5, help="Warmup iterations")
    parser.add_argument('--trace', action='store_true', help="Enable trace logging")
    args = parser.parse_args()

    print("\n--- ResNet50-v2 Benchmark (Our Compiler) ---")
    result = benchmark_ours(args.n, args.warmup, args.trace)
    if result:
        wall_times, hw_times, outputs = result
        print_stats("ResNet50 (wall-clock)", wall_times)
        print_stats("ResNet50 (hw_elapse_time)", hw_times)

        mean_wall = np.mean(wall_times)
        mean_hw = np.mean(hw_times)
        print(f"\n  NPU utilization: {mean_hw/mean_wall*100:.1f}%")

        if outputs and 'output' in outputs:
            logits = outputs['output'].flatten()[:1000]
            top5 = np.argsort(logits)[-5:][::-1]
            print(f"  Top-5 classes: {top5.tolist()}")
            print(f"  Top-5 logits:  {[f'{logits[i]:.2f}' for i in top5]}")


if __name__ == '__main__':
    main()
