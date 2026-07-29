#!/usr/bin/env python3
"""YOLOv5s-relu inference benchmark: NPU compiler with hardware-native ops.

Architecture: 3 NPU segments split at 2 Resize ops.
  Segment A: Backbone + SPPF + model.10 conv (nodes 0-86)
  CPU: Resize 2x + Concat
  Segment B: FPN C3 block (nodes 91-103)
  CPU: Resize 2x + Concat
  Segment C: FPN/PAN + detection heads (nodes 108-152)
  CPU: Sigmoid on 3 final outputs

Usage:
    python3 tests/hardware/bench_yolov5.py --ours -n 1     # correctness
    python3 tests/hardware/bench_yolov5.py --ours -n 20     # benchmark
    python3 tests/hardware/bench_yolov5.py --ours -n 1 --trace
"""
import argparse
import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from npu.runtime.scatter_gather import npu_layout_resize_2x, npu_layout_concat

ONNX_PATH = os.path.expanduser('~/code/rknn_model_zoo/examples/yolov5/model/yolov5s_relu.onnx')


# ===================================================================
# Shape inference helpers
# ===================================================================

def conv_output_shape(H, W, C_out, kH, kW, sH, sW, pads):
    """Compute Conv output shape given input spatial dims and params."""
    pt, pl, pb, pr = pads
    H_out = (H + pt + pb - kH) // sH + 1
    W_out = (W + pl + pr - kW) // sW + 1
    return (H_out, W_out, C_out)


# ===================================================================
# ONNX → OpGraph builder
# ===================================================================

def load_yolov5():
    """Load YOLOv5s-relu from ONNX and build 3 OpGraphs.

    Returns:
        (segments, all_weights, cross_segment_info) where:
        - segments: list of (graph, weight_names) for segments A, B, C
        - all_weights: dict of all weight numpy arrays
        - cross_segment_info: dict describing inter-segment data flow
    """
    import onnx
    from onnx import numpy_helper
    from npu.ir.tensors import Tensor
    from npu.ir.ops import Conv2DOp, MaxPoolOp, ConcatOp, SigmoidOp
    from npu.ir.graph import OpGraph

    model = onnx.load(ONNX_PATH)
    g = model.graph

    # Extract initializers
    inits = {}
    for init in g.initializer:
        inits[init.name] = numpy_helper.to_array(init)

    nodes = list(g.node)

    # ---------------------------------------------------------------
    # Phase 1: Shape inference (NCHW) for all tensors
    # ---------------------------------------------------------------
    # Track shapes in NCHW format
    shapes = {}
    shapes['images'] = (1, 3, 640, 640)

    for i, n in enumerate(nodes):
        attrs = {a.name: a for a in n.attribute}

        if n.op_type == 'Conv':
            inp_shape = shapes[n.input[0]]
            _, C_in, H, W = inp_shape
            w = inits[n.input[1]]
            N_out = w.shape[0]
            ks = tuple(attrs['kernel_shape'].ints)
            st = tuple(attrs['strides'].ints)
            pads = tuple(attrs['pads'].ints)  # [t, l, b, r]
            H_out = (H + pads[0] + pads[2] - ks[0]) // st[0] + 1
            W_out = (W + pads[1] + pads[3] - ks[1]) // st[1] + 1
            shapes[n.output[0]] = (1, N_out, H_out, W_out)

        elif n.op_type == 'Relu':
            shapes[n.output[0]] = shapes[n.input[0]]

        elif n.op_type == 'Add':
            shapes[n.output[0]] = shapes[n.input[0]]

        elif n.op_type == 'MaxPool':
            inp_shape = shapes[n.input[0]]
            _, C, H, W = inp_shape
            ks = tuple(attrs['kernel_shape'].ints)
            st = tuple(attrs['strides'].ints)
            pads = tuple(attrs['pads'].ints)
            H_out = (H + pads[0] + pads[2] - ks[0]) // st[0] + 1
            W_out = (W + pads[1] + pads[3] - ks[1]) // st[1] + 1
            shapes[n.output[0]] = (1, C, H_out, W_out)

        elif n.op_type == 'Concat':
            axis = attrs['axis'].i
            inp_shapes = [shapes[x] for x in n.input]
            total_c = sum(s[axis] for s in inp_shapes)
            out_shape = list(inp_shapes[0])
            out_shape[axis] = total_c
            shapes[n.output[0]] = tuple(out_shape)

        elif n.op_type == 'Resize':
            inp_shape = shapes[n.input[0]]
            # Nearest 2x upsample
            _, C, H, W = inp_shape
            shapes[n.output[0]] = (1, C, H * 2, W * 2)

        elif n.op_type == 'Sigmoid':
            shapes[n.output[0]] = shapes[n.input[0]]

        elif n.op_type == 'Constant':
            shapes[n.output[0]] = (0,)  # placeholder

    # Print key shapes
    key_nodes = [0, 2, 4, 16, 35, 59, 75, 82, 86, 89, 90, 103, 106, 107, 147, 149, 151]
    for idx in key_nodes:
        if idx < len(nodes):
            n = nodes[idx]
            if n.output[0] in shapes:
                s = shapes[n.output[0]]
                print(f"  Node {idx:3d} ({n.op_type:8s}): {n.output[0][:50]:50s} shape={s}")

    # ---------------------------------------------------------------
    # Phase 2: Build OpGraphs for each segment
    # ---------------------------------------------------------------
    # Helper to get HWC shape from NCHW
    def hwc(name):
        s = shapes[name]
        return (s[2], s[3], s[1])

    # ONNX tensor name → segment IR tensor name
    # We build each segment independently with clean tensor names

    all_weights = {}

    def build_segment(node_range, seg_name, extra_inputs=None):
        """Build OpGraph for a range of ONNX nodes.

        Args:
            node_range: tuple (start, end) inclusive
            seg_name: segment name prefix
            extra_inputs: dict of {onnx_name: ir_tensor_name} for cross-segment inputs

        Returns:
            (graph, weight_names, tensor_map)
            where tensor_map maps ONNX tensor name → IR Tensor
        """
        start, end = node_range
        graph = OpGraph()
        weights_names = []
        tensor_map = {}  # ONNX name → IR Tensor
        op_idx = 0

        # Determine which ONNX tensors are produced outside this segment
        segment_outputs = set()
        for i in range(start, end + 1):
            for o in nodes[i].output:
                segment_outputs.add(o)

        # Create extra input tensors
        if extra_inputs:
            for onnx_name, ir_name in extra_inputs.items():
                shape_hwc = hwc(onnx_name)
                t = Tensor(name=ir_name, shape=shape_hwc, dtype="float16")
                graph.add_tensor(t)
                tensor_map[onnx_name] = t

        def get_input_tensor(onnx_name):
            """Get or create input tensor for an ONNX tensor name."""
            if onnx_name in tensor_map:
                return tensor_map[onnx_name]
            # This is a segment input
            ir_name = f"{seg_name}_in_{len(tensor_map)}"
            shape_hwc = hwc(onnx_name)
            t = Tensor(name=ir_name, shape=shape_hwc, dtype="float16")
            graph.add_tensor(t)
            tensor_map[onnx_name] = t
            return t

        for i in range(start, end + 1):
            n = nodes[i]

            if n.op_type == 'Conv':
                inp_t = get_input_tensor(n.input[0])

                w_data = inits[n.input[1]]
                N_out = w_data.shape[0]

                attrs = {a.name: a for a in n.attribute}
                ks = tuple(attrs['kernel_shape'].ints)
                st = tuple(attrs['strides'].ints)
                pads = tuple(attrs['pads'].ints)  # [t, l, b, r]
                pad_top, pad_left, pad_bottom, pad_right = pads
                padding = (pad_top, pad_bottom, pad_left, pad_right)

                has_bias = len(n.input) >= 3 and n.input[2] in inits
                b_data = inits[n.input[2]] if has_bias else None

                # Check if next node is Relu (fuse)
                has_relu = (i + 1 <= end and nodes[i + 1].op_type == 'Relu'
                            and nodes[i + 1].input[0] == n.output[0])

                # Check if this conv output feeds an Add (residual fusion)
                effective_out = n.output[0]
                if has_relu:
                    effective_out = nodes[i + 1].output[0]

                residual_t = None
                add_node_idx = None
                for j in range(i + 1, min(i + 4, end + 1)):
                    nj = nodes[j]
                    if nj.op_type == 'Add' and effective_out in nj.input:
                        skip_name = [x for x in nj.input if x != effective_out][0]
                        if skip_name in tensor_map:
                            residual_t = tensor_map[skip_name]
                            add_node_idx = j
                        break

                out_shape = hwc(n.output[0])

                wt_name = f"{seg_name}_w{op_idx}"
                w_tensor = Tensor(name=wt_name, shape=w_data.shape, dtype="float16")
                graph.add_tensor(w_tensor)
                all_weights[wt_name] = w_data
                weights_names.append(wt_name)

                bias_tensor = None
                if b_data is not None:
                    bt_name = f"{seg_name}_b{op_idx}"
                    bias_tensor = Tensor(name=bt_name, shape=b_data.shape, dtype="float32")
                    graph.add_tensor(bias_tensor)
                    all_weights[bt_name] = b_data
                    weights_names.append(bt_name)

                ot_name = f"{seg_name}_t{op_idx}"
                out_tensor = Tensor(name=ot_name, shape=out_shape, dtype="float16")
                graph.add_tensor(out_tensor)

                graph.add_op(Conv2DOp(
                    name=f"{seg_name}_conv{op_idx}",
                    input=inp_t, weight=w_tensor, output=out_tensor,
                    kernel_size=ks, strides=st, padding=padding,
                    relu=has_relu, bias=bias_tensor,
                    residual=residual_t, mode=0, groups=1,
                ))

                tensor_map[n.output[0]] = out_tensor
                if has_relu:
                    tensor_map[nodes[i + 1].output[0]] = out_tensor
                if add_node_idx is not None:
                    tensor_map[nodes[add_node_idx].output[0]] = out_tensor

                op_idx += 1

            elif n.op_type == 'Relu':
                # Already fused into Conv above (check)
                if n.output[0] not in tensor_map and n.input[0] in tensor_map:
                    tensor_map[n.output[0]] = tensor_map[n.input[0]]

            elif n.op_type == 'Add':
                # If not already fused as residual, map through
                if n.output[0] not in tensor_map:
                    if n.input[0] in tensor_map:
                        tensor_map[n.output[0]] = tensor_map[n.input[0]]

            elif n.op_type == 'MaxPool':
                inp_t = get_input_tensor(n.input[0])

                attrs = {a.name: a for a in n.attribute}
                ks = tuple(attrs['kernel_shape'].ints)
                st = tuple(attrs['strides'].ints)
                pads = tuple(attrs['pads'].ints)
                pad_top, pad_left, pad_bottom, pad_right = pads
                padding = (pad_top, pad_bottom, pad_left, pad_right)

                out_shape = hwc(n.output[0])
                ot_name = f"{seg_name}_t{op_idx}"
                out_tensor = Tensor(name=ot_name, shape=out_shape, dtype="float16")
                graph.add_tensor(out_tensor)

                graph.add_op(MaxPoolOp(
                    name=f"{seg_name}_pool{op_idx}",
                    input=inp_t, output=out_tensor,
                    kernel_size=ks, strides=st, padding=padding,
                ))

                tensor_map[n.output[0]] = out_tensor
                op_idx += 1

            elif n.op_type == 'Concat':
                attrs = {a.name: a for a in n.attribute}
                inp_tensors = []
                for inp_name in n.input:
                    inp_tensors.append(get_input_tensor(inp_name))

                out_shape = hwc(n.output[0])
                ot_name = f"{seg_name}_t{op_idx}"
                out_tensor = Tensor(name=ot_name, shape=out_shape, dtype="float16")
                graph.add_tensor(out_tensor)

                graph.add_op(ConcatOp(
                    name=f"{seg_name}_cat{op_idx}",
                    concat_inputs=inp_tensors, output=out_tensor,
                ))

                tensor_map[n.output[0]] = out_tensor
                op_idx += 1

            elif n.op_type in ('Constant', 'Resize', 'Sigmoid'):
                # Handled at segment boundaries / CPU
                pass

        # Determine graph inputs and outputs
        # Inputs: tensors consumed but not produced within this segment
        produced = set()
        for i in range(start, end + 1):
            for o in nodes[i].output:
                if o in tensor_map:
                    produced.add(tensor_map[o].name)

        input_names = []
        seen = set()
        for name, tensor in graph.tensors.items():
            if name not in produced and name not in seen:
                input_names.append(name)
                seen.add(name)
        # Also add weight names
        for wn in weights_names:
            if wn not in seen:
                input_names.append(wn)
                seen.add(wn)

        graph.set_inputs(input_names)

        return graph, weights_names, tensor_map

    # ---------------------------------------------------------------
    # Build Segment A: nodes 0-86 (backbone + SPPF + model.10)
    # ---------------------------------------------------------------
    print("\n--- Building Segment A (backbone + SPPF) ---")
    seg_a_graph, seg_a_weights, seg_a_map = build_segment(
        (0, 86), "a")

    # Identify cross-segment outputs from segment A
    # node 35 output: /model.4/cv3/act/Relu_output_0
    # node 59 output: /model.6/cv3/act/Relu_output_0
    # node 86 output: /model.10/act/Relu_output_0
    node35_onnx = nodes[35].output[0]  # /model.4/cv3/act/Relu
    node59_onnx = nodes[59].output[0]  # /model.6/cv3/act/Relu
    node86_onnx = nodes[86].output[0]  # /model.10/act/Relu

    seg_a_out_35 = seg_a_map[node35_onnx].name
    seg_a_out_59 = seg_a_map[node59_onnx].name
    seg_a_out_86 = seg_a_map[node86_onnx].name

    # Set segment A outputs
    seg_a_graph.set_outputs([seg_a_out_35, seg_a_out_59, seg_a_out_86])
    print(f"  Segment A: {len(seg_a_graph.ops)} ops, {len(seg_a_weights)} weights")
    print(f"  Outputs: {seg_a_out_35} {hwc(node35_onnx)}, "
          f"{seg_a_out_59} {hwc(node59_onnx)}, "
          f"{seg_a_out_86} {hwc(node86_onnx)}")

    # ---------------------------------------------------------------
    # CPU: Resize (node 89) + Concat (node 90)
    # ---------------------------------------------------------------
    # Resize: node86 output → 2x
    # Concat: [resized, node59 output] on channel axis
    cpu_resize_89_in = node86_onnx  # [20, 20, 256]
    cpu_concat_90_inputs = [nodes[89].output[0], node59_onnx]
    cpu_concat_90_out = nodes[90].output[0]  # /model.12/Concat_output_0

    # ---------------------------------------------------------------
    # Build Segment B: nodes 91-103 (FPN C3)
    # ---------------------------------------------------------------
    print("\n--- Building Segment B (FPN C3) ---")
    seg_b_graph, seg_b_weights, seg_b_map = build_segment(
        (91, 103), "b",
        extra_inputs={cpu_concat_90_out: "b_input"})

    node103_onnx = nodes[103].output[0]  # /model.14/act/Relu
    seg_b_out = seg_b_map[node103_onnx].name

    seg_b_graph.set_outputs([seg_b_out])
    print(f"  Segment B: {len(seg_b_graph.ops)} ops, {len(seg_b_weights)} weights")
    print(f"  Output: {seg_b_out} {hwc(node103_onnx)}")

    # ---------------------------------------------------------------
    # CPU: Resize (node 106) + Concat (node 107)
    # ---------------------------------------------------------------
    cpu_resize_106_in = node103_onnx  # [40, 40, 128]
    cpu_concat_107_out = nodes[107].output[0]  # /model.16/Concat_output_0

    # ---------------------------------------------------------------
    # Build Segment C: nodes 108-152 (FPN/PAN + detection heads)
    # ---------------------------------------------------------------
    print("\n--- Building Segment C (FPN/PAN + heads) ---")
    # Segment C needs:
    # 1. /model.16/Concat_output_0 (CPU concat output) → main input
    # 2. /model.14/act/Relu_output_0 (seg B output) → for Concat at node 121
    # 3. /model.10/act/Relu_output_0 (seg A output) → for Concat at node 135
    # Detection head convs at 147, 149, 151 → their outputs go to CPU Sigmoid

    # We skip the Sigmoid nodes (148, 150, 152) — they're CPU ops
    # Also skip the detection head convs' consumers (Sigmoid) — we handle them on CPU

    # For Segment C, we need the detection head Conv outputs
    # Node 147: Conv → /model.24/m.0/Conv_output_0 (80x80x255)
    # Node 149: Conv → /model.24/m.1/Conv_output_0 (40x40x255)
    # Node 151: Conv → /model.24/m.2/Conv_output_0 (20x20x255)
    seg_c_graph, seg_c_weights, seg_c_map = build_segment(
        (108, 151), "c",
        extra_inputs={
            cpu_concat_107_out: "c_input_80",
            node103_onnx: "c_input_40",
            node86_onnx: "c_input_20",
        })

    # Detection head outputs — add NPU sigmoid after each conv
    node147_onnx = nodes[147].output[0]
    node149_onnx = nodes[149].output[0]
    node151_onnx = nodes[151].output[0]

    seg_c_out_80 = seg_c_map[node147_onnx].name
    seg_c_out_40 = seg_c_map[node149_onnx].name
    seg_c_out_20 = seg_c_map[node151_onnx].name

    # Add SigmoidOp after each detection head conv (moves sigmoid from CPU to NPU)
    sig_outputs = []
    for conv_out_name, onnx_name, idx in [
        (seg_c_out_80, node147_onnx, 0),
        (seg_c_out_40, node149_onnx, 1),
        (seg_c_out_20, node151_onnx, 2),
    ]:
        conv_out_t = seg_c_map[onnx_name]
        shape_hwc = hwc(onnx_name)
        sig_out_name = f"c_sig_{idx}"
        sig_out_t = Tensor(name=sig_out_name, shape=shape_hwc, dtype="float16")
        seg_c_graph.add_tensor(sig_out_t)
        seg_c_graph.add_op(SigmoidOp(
            name=f"c_sigmoid_{idx}",
            input=conv_out_t,
            output=sig_out_t,
        ))
        sig_outputs.append(sig_out_name)

    seg_c_graph.set_outputs(sig_outputs)
    print(f"  Segment C: {len(seg_c_graph.ops)} ops, {len(seg_c_weights)} weights")
    print(f"  Outputs (post-sigmoid): {sig_outputs[0]} {hwc(node147_onnx)}, "
          f"{sig_outputs[1]} {hwc(node149_onnx)}, "
          f"{sig_outputs[2]} {hwc(node151_onnx)}")

    segments = [
        ('A', seg_a_graph, seg_a_weights,
         [seg_a_out_35, seg_a_out_59, seg_a_out_86]),
        ('B', seg_b_graph, seg_b_weights, [seg_b_out]),
        ('C', seg_c_graph, seg_c_weights, sig_outputs),
    ]

    cross_info = {
        'resize_89_shape': hwc(node86_onnx),   # [20, 20, 256]
        'concat_90_shapes': [hwc(nodes[89].output[0]), hwc(node59_onnx)],
        'resize_106_shape': hwc(node103_onnx),  # [40, 40, 128]
        'concat_107_shapes': [hwc(nodes[106].output[0]), hwc(node35_onnx)],
    }

    load_yolov5.tensor_maps = (seg_a_map, seg_b_map, seg_c_map)   # for debugging
    return segments, all_weights, cross_info


# ===================================================================
# CPU ops (between segments)
# ===================================================================

def cpu_sigmoid(x):
    """Sigmoid activation. In-place fp32 to minimize allocations."""
    out = np.empty(x.shape, dtype=np.float32)
    np.copyto(out, x)           # fp16 → fp32 (or fp32 → fp32)
    np.negative(out, out=out)
    np.clip(out, -88, 88, out=out)
    np.exp(out, out=out)
    out += 1.0
    np.reciprocal(out, out=out)
    return out


# ===================================================================
# Benchmark
# ===================================================================

def benchmark_ours(n_iter=10, warmup=5, trace=False):
    """Benchmark our NPU compiler on YOLOv5s-relu."""
    from npu.runtime import CompiledModel

    print("Loading ONNX model and building graphs...")
    segments, all_weights, cross_info = load_yolov5()

    # Compile each segment
    models = []
    for name, graph, weight_names, output_names in segments:
        seg_weights = {wn: all_weights[wn] for wn in weight_names}
        print(f"\nCompiling segment {name}...")
        t0 = time.perf_counter()
        model = CompiledModel(graph, weights=seg_weights, trace=trace)
        t1 = time.perf_counter()
        print(f"  Segment {name}: {model._num_tasks} tasks, "
              f"compiled in {(t1-t0)*1000:.0f}ms")
        models.append((name, model, output_names))

    model_a = models[0][1]
    model_b = models[1][1]
    model_c = models[2][1]

    out_names_a = models[0][2]
    out_names_b = models[1][2]
    out_names_c = models[2][2]

    # Prepare input: [640, 640, 3] HWC float16 (avoid fp32→fp16 cast each call)
    np.random.seed(42)
    img = (np.random.randn(640, 640, 3) * 0.1).astype(np.float16)

    # Find the primary input name for segment A
    seg_a_input_name = None
    for info in model_a._plan.inputs:
        if info.name not in model_a._weight_names:
            seg_a_input_name = info.name
            break

    if seg_a_input_name is None:
        raise RuntimeError("Could not find segment A activation input")
    print(f"\nSegment A input: '{seg_a_input_name}'")

    try:
        # Warmup
        print(f"\nWarmup ({warmup} iterations)...")
        raw_a_outs = set(out_names_a)  # all seg A outputs stay in NPU layout
        raw_b_outs = {out_names_b[0]}  # seg B output stays in NPU layout

        for wi in range(warmup):
            # Segment A: normal input, raw outputs
            seg_a_out = model_a(**{seg_a_input_name: img},
                                _raw_outputs=raw_a_outs)
            t86_raw = seg_a_out[out_names_a[2]]   # [32, 20, 20, 8]
            t59_raw = seg_a_out[out_names_a[1]]   # [32, 40, 40, 8]
            t35_raw = seg_a_out[out_names_a[0]]   # [16, 80, 80, 8]

            # CPU A→B in NPU layout
            resized_86 = npu_layout_resize_2x(t86_raw, 256, 20, 20)   # [32, 40, 40, 8]
            concat_90 = npu_layout_concat([resized_86, t59_raw])      # [64, 40, 40, 8]

            # Segment B: raw input, raw output
            seg_b_out = model_b(b_input=concat_90,
                                _raw_inputs={'b_input'}, _raw_outputs=raw_b_outs)
            t103_raw = seg_b_out[out_names_b[0]]  # [16, 40, 40, 8]

            # CPU B→C in NPU layout
            resized_103 = npu_layout_resize_2x(t103_raw, 128, 40, 40) # [16, 80, 80, 8]
            concat_107 = npu_layout_concat([resized_103, t35_raw])    # [32, 80, 80, 8]

            # Segment C: raw inputs, normal outputs (sigmoid results)
            seg_c_out = model_c(
                c_input_80=concat_107, c_input_40=t103_raw, c_input_20=t86_raw,
                _raw_inputs={'c_input_80', 'c_input_40', 'c_input_20'},
            )

            if wi == 0:
                # Print shapes for verification
                print(f"  Seg A outputs (raw): {', '.join(f'{k}={v.shape}' for k, v in seg_a_out.items())}")
                print(f"  Resize 86: {t86_raw.shape} → {resized_86.shape}")
                print(f"  Concat 90: {concat_90.shape}")
                print(f"  Seg B output (raw): {', '.join(f'{k}={v.shape}' for k, v in seg_b_out.items())}")
                print(f"  Resize 103: {t103_raw.shape} → {resized_103.shape}")
                print(f"  Concat 107: {concat_107.shape}")
                print(f"  Seg C outputs: {', '.join(f'{k}={v.shape}' for k, v in seg_c_out.items())}")

        # Benchmark
        print(f"\nBenchmarking ({n_iter} iterations)...")
        wall_times = []
        hw_times = []
        seg_times = {'A': [], 'B': [], 'C': [], 'cpu_ab': [], 'cpu_bc': [], 'cpu_sig': []}
        final_outputs = None

        for j in range(n_iter):
            t0 = time.perf_counter()

            # Segment A: normal input, raw outputs
            seg_a_out = model_a(**{seg_a_input_name: img},
                                _raw_outputs=raw_a_outs)
            t_after_a = time.perf_counter()

            # CPU A→B in NPU layout
            t86_raw = seg_a_out[out_names_a[2]]
            t59_raw = seg_a_out[out_names_a[1]]
            t35_raw = seg_a_out[out_names_a[0]]
            resized_86 = npu_layout_resize_2x(t86_raw, 256, 20, 20)
            concat_90 = npu_layout_concat([resized_86, t59_raw])
            t_after_cpu_ab = time.perf_counter()

            # Segment B: raw input, raw output
            seg_b_out = model_b(b_input=concat_90,
                                _raw_inputs={'b_input'}, _raw_outputs=raw_b_outs)
            t_after_b = time.perf_counter()

            # CPU B→C in NPU layout
            t103_raw = seg_b_out[out_names_b[0]]
            resized_103 = npu_layout_resize_2x(t103_raw, 128, 40, 40)
            concat_107 = npu_layout_concat([resized_103, t35_raw])
            t_after_cpu_bc = time.perf_counter()

            # Segment C: raw inputs, normal outputs (sigmoid results)
            seg_c_out = model_c(
                c_input_80=concat_107, c_input_40=t103_raw, c_input_20=t86_raw,
                _raw_inputs={'c_input_80', 'c_input_40', 'c_input_20'},
            )
            t_after_c = time.perf_counter()

            # Sigmoid is now done on NPU inside segment C
            det_80 = seg_c_out[out_names_c[0]]
            det_40 = seg_c_out[out_names_c[1]]
            det_20 = seg_c_out[out_names_c[2]]

            t1 = time.perf_counter()
            wall_ms = (t1 - t0) * 1000
            wall_times.append(wall_ms)

            seg_times['A'].append((t_after_a - t0) * 1000)
            seg_times['cpu_ab'].append((t_after_cpu_ab - t_after_a) * 1000)
            seg_times['B'].append((t_after_b - t_after_cpu_ab) * 1000)
            seg_times['cpu_bc'].append((t_after_cpu_bc - t_after_b) * 1000)
            seg_times['C'].append((t_after_c - t_after_cpu_bc) * 1000)
            seg_times['cpu_sig'].append(0.0)  # sigmoid now on NPU

            hw_ns = (model_a._last_hw_ns + model_b._last_hw_ns
                     + model_c._last_hw_ns)
            hw_times.append(hw_ns / 1e6)

            if j == 0:
                final_outputs = {
                    'det_80x80': det_80,
                    'det_40x40': det_40,
                    'det_20x20': det_20,
                }

        # Print per-segment timing breakdown
        print(f"\n  Per-segment timing (mean of {n_iter} iters):")
        for seg_name in ['A', 'cpu_ab', 'B', 'cpu_bc', 'C', 'cpu_sig']:
            mean_ms = np.mean(seg_times[seg_name])
            print(f"    {seg_name:8s}: {mean_ms:8.3f} ms")

        return wall_times, hw_times, final_outputs

    finally:
        model_a.close()
        model_b.close()
        model_c.close()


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
    print(f"  Median:     {np.median(times):8.3f} ms")
    p95 = np.percentile(times, 95)
    print(f"  P95:        {p95:8.3f} ms")
    print(f"  Throughput: {1000.0 / np.mean(times):8.1f} inf/s")


def benchmark_rknnlite(n_iter=10, warmup=5):
    """Benchmark RKNNLite on YOLOv5s-relu."""
    from rknnlite.api import RKNNLite

    rknn_path = os.path.expanduser('~/code/rknn_model_zoo/examples/yolov5/model/yolov5s_relu_fp.rknn')
    if not os.path.exists(rknn_path):
        print(f"RKNN model not found at {rknn_path}")
        return None

    rknn = RKNNLite(verbose=False)
    ret = rknn.load_rknn(rknn_path)
    if ret != 0:
        print(f"Load RKNN failed: {ret}")
        return None

    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    if ret != 0:
        print(f"Init runtime failed: {ret}")
        return None

    # Prepare input: [1, 640, 640, 3] NHWC uint8 (4D required by RKNNLite)
    np.random.seed(42)
    img = np.random.randint(0, 256, (1, 640, 640, 3), dtype=np.uint8)

    try:
        # Warmup
        print(f"\nRKNNLite warmup ({warmup} iterations)...")
        for _ in range(warmup):
            rknn.inference(inputs=[img])

        # Benchmark
        print(f"RKNNLite benchmarking ({n_iter} iterations)...")
        wall_times = []
        final_outputs = None

        for j in range(n_iter):
            t0 = time.perf_counter()
            outputs = rknn.inference(inputs=[img])
            t1 = time.perf_counter()
            wall_times.append((t1 - t0) * 1000)

            if j == 0:
                final_outputs = {}
                for i, out in enumerate(outputs):
                    name = f"output_{i}"
                    final_outputs[name] = out

        return wall_times, final_outputs
    finally:
        rknn.release()


def main():
    parser = argparse.ArgumentParser(description="YOLOv5s-relu NPU Benchmark")
    parser.add_argument('--ours', action='store_true', help="Our compiler only")
    parser.add_argument('--rknnlite', action='store_true', help="RKNNLite only")
    parser.add_argument('-n', type=int, default=10, help="Number of iterations")
    parser.add_argument('--warmup', type=int, default=5, help="Warmup iterations")
    parser.add_argument('--trace', action='store_true', help="Enable trace logging")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  YOLOv5s-relu NPU Benchmark")
    print("=" * 60)

    run_both = not args.ours and not args.rknnlite

    if args.ours or run_both:
        result = benchmark_ours(args.n, args.warmup, args.trace)
        if result:
            wall_times, hw_times, outputs = result

            print_stats("Ours — YOLOv5s (wall-clock)", wall_times)
            print_stats("Ours — YOLOv5s (hw_elapsed)", hw_times)

            mean_wall = np.mean(wall_times)
            mean_hw = np.mean(hw_times)
            print(f"\n  NPU utilization: {mean_hw/mean_wall*100:.1f}%")

            if outputs:
                for name, arr in outputs.items():
                    print(f"  {name}: shape={arr.shape}, "
                          f"mean={arr.mean():.4f}, std={arr.std():.4f}, "
                          f"min={arr.min():.4f}, max={arr.max():.4f}")

    if args.rknnlite or run_both:
        result = benchmark_rknnlite(args.n, args.warmup)
        if result:
            wall_times, outputs = result

            print_stats("RKNNLite — YOLOv5s (wall-clock)", wall_times)

            if outputs:
                for name, arr in outputs.items():
                    print(f"  {name}: shape={arr.shape}, "
                          f"mean={arr.mean():.4f}, std={arr.std():.4f}, "
                          f"min={arr.min():.4f}, max={arr.max():.4f}")


if __name__ == '__main__':
    main()
