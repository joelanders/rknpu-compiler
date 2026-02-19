#!/usr/bin/env python3
"""SmolVLM MLP block benchmark: our NPU compiler vs RKNNLite.

Compiles the real SmolVLM vision encoder MLP block from the codebook ONNX,
runs it on the NPU, compares numerical results against Rockchip's RKNNLite
runtime, and benchmarks latency.

Usage:
    python3 tests/hardware/bench_smolvlm.py                # both runtimes
    python3 tests/hardware/bench_smolvlm.py --rknnlite     # RKNNLite only
    python3 tests/hardware/bench_smolvlm.py --ours         # our compiler only
    python3 tests/hardware/bench_smolvlm.py -n 100         # 100 iterations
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

CODEBOOK = os.path.expanduser('~/code/smolvlm_rk3588_full_npu_native/00-codebook/blocks')
ONNX_PATH = os.path.join(CODEBOOK, 'mlp_block/model.onnx')
RKNN_PATH = os.path.join(CODEBOOK, 'mlp_block/model.rknn')

# MLP block shape: input [1, 1024, 768], output [1, 1024, 768]
INPUT_SHAPE_3D = (1, 1024, 768)
INPUT_SHAPE_2D = (1024, 768)  # after batch collapse


# ===================================================================
# Our compiler path
# ===================================================================

def benchmark_ours(n_iter=50, warmup=10):
    """Compile and benchmark the MLP block with our NPU compiler."""
    import onnx
    from npu.onnx import PatternMatcher
    from npu.runtime.compiled import CompiledModel

    print("  Loading ONNX model...")
    model_onnx = onnx.load(ONNX_PATH)

    print("  Pattern matching...")
    matcher = PatternMatcher()
    graph = matcher.match(model_onnx)
    print(f"  Graph: {len(graph.ops)} ops, {len(graph.tensors)} tensors")
    for op in graph.ops:
        print(f"    {op}")

    # Extract weights from ONNX initializers + broadcast constants.
    # After pattern matching, some constants may have been broadcast to new names
    # (e.g., 'bias' → 'bias_bc_node_add_b'). We use matcher.tensor_info which
    # contains both originals and broadcast constants with their data.
    from onnx import numpy_helper
    weights = {}
    initializer_names = {init.name for init in model_onnx.graph.initializer}
    input_names = {inp.name for inp in model_onnx.graph.input}
    activation_inputs = input_names - initializer_names

    # Collect all constant tensors with data from pattern matcher.
    # Pre-build the full set, then let CompiledModel filter to what's needed.
    all_constants = {}
    for tname in graph.tensors:
        tinfo = matcher.tensor_info.get(tname)
        if tinfo is not None and tinfo.is_constant and tinfo.value is not None:
            all_constants[tname] = tinfo.value

    print(f"  Constants: {len(all_constants)} tensors")

    print("  Compiling...")
    t0 = time.perf_counter()
    # CompiledModel will build the plan first, then we filter weights to
    # only those in the plan. Pass through a wrapper that skips unknown weights.
    model = CompiledModel(graph, weights=all_constants, trace=False)
    t1 = time.perf_counter()
    print(f"  Compiled in {(t1-t0)*1000:.0f}ms ({model._num_tasks} HW tasks)")

    # Test input (FP16, 2D after batch collapse)
    np.random.seed(42)
    test_input = np.random.randn(*INPUT_SHAPE_2D).astype(np.float16)

    # Determine the activation input name (the non-weight input)
    act_name = list(activation_inputs)[0]  # should be 'in'
    print(f"  Activation input: '{act_name}' shape={test_input.shape}")

    # Scatter input once (outside timing loop)
    model.write_input(act_name, test_input)

    # Warmup using split API (no scatter/gather per call)
    print(f"  Warmup ({warmup} iterations)...")
    for _ in range(warmup):
        model.execute()

    # Benchmark — only sync+submit+sync, no scatter/gather
    print(f"  Benchmarking ({n_iter} iterations)...")
    wall_times = []
    hw_times = []
    for j in range(n_iter):
        t0 = time.perf_counter()
        model.execute()
        t1 = time.perf_counter()
        wall_times.append((t1 - t0) * 1000)
        hw_times.append(model._last_hw_ns / 1e6)

    # Gather output once for numerical comparison
    out_name = list(model._output_names)[0]
    output_arr = model.read_output(out_name)
    outputs = {out_name: output_arr} if output_arr is not None else {}

    model.close()
    return wall_times, hw_times, outputs, test_input


# ===================================================================
# RKNNLite path
# ===================================================================

def benchmark_rknnlite(n_iter=50, warmup=10, test_input_3d=None):
    """Benchmark the MLP block with RKNNLite."""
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

    # Use same random input as our compiler (but 3D for RKNNLite)
    if test_input_3d is None:
        np.random.seed(42)
        test_input_3d = np.random.randn(*INPUT_SHAPE_3D).astype(np.float32)

    # Warmup
    print(f"  Warmup ({warmup} iterations)...")
    for _ in range(warmup):
        rknn.inference(inputs=[test_input_3d])

    # Benchmark
    print(f"  Benchmarking ({n_iter} iterations)...")
    times = []
    outputs = None
    for j in range(n_iter):
        t0 = time.perf_counter()
        result = rknn.inference(inputs=[test_input_3d])
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
        if j == 0:
            outputs = result

    rknn.release()
    return times, outputs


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
    parser = argparse.ArgumentParser(description="SmolVLM MLP Block NPU Benchmark")
    parser.add_argument('--rknnlite', action='store_true', help="RKNNLite only")
    parser.add_argument('--ours', action='store_true', help="Our compiler only")
    parser.add_argument('-n', type=int, default=50, help="Number of iterations")
    parser.add_argument('--warmup', type=int, default=10, help="Warmup iterations")
    args = parser.parse_args()

    run_both = not args.rknnlite and not args.ours

    rknn_results = None
    our_results = None

    # Run our compiler first to get the test input for comparison
    if args.ours or run_both:
        print("\n--- Our Compiler Benchmark (SmolVLM MLP Block) ---")
        our_results = benchmark_ours(args.n, args.warmup)
        if our_results:
            wall_times, hw_times, our_out, test_input_2d = our_results
            print_stats("Ours (wall-clock)", wall_times)
            print_stats("Ours (hw_elapse_time)", hw_times)

            mean_wall = np.mean(wall_times)
            mean_hw = np.mean(hw_times)
            if mean_wall > 0:
                print(f"\n  NPU utilization: {mean_hw/mean_wall*100:.1f}% "
                      f"(hw={mean_hw:.3f}ms / wall={mean_wall:.3f}ms)")

    if args.rknnlite or run_both:
        print("\n--- RKNNLite Benchmark (SmolVLM MLP Block) ---")
        # Create matching 3D FP32 input for RKNNLite
        if our_results:
            _, _, _, test_input_2d = our_results
            test_input_3d = test_input_2d.astype(np.float32).reshape(INPUT_SHAPE_3D)
        else:
            np.random.seed(42)
            test_input_3d = np.random.randn(*INPUT_SHAPE_3D).astype(np.float32)

        rknn_results = benchmark_rknnlite(args.n, args.warmup, test_input_3d)
        if rknn_results:
            times, _ = rknn_results
            print_stats("RKNNLite (wall-clock)", times)

    # Numerical comparison
    if run_both and rknn_results and our_results:
        _, _, our_out, _ = our_results
        _, rknn_out = rknn_results

        print(f"\n{'='*60}")
        print(f"  Numerical Comparison")
        print(f"{'='*60}")

        if rknn_out and our_out:
            # Get output arrays — use the 'out' key (graph output name)
            rknn_arr = np.array(rknn_out[0]).flatten().astype(np.float32)
            # Find our output by graph output name
            our_arr = None
            out_name = 'out'
            if out_name in our_out:
                val = our_out[out_name]
                our_arr = val.flatten().astype(np.float32)
                print(f"  Our output '{out_name}': shape={val.shape}, "
                      f"min={val.min():.4f}, max={val.max():.4f}")
            else:
                # Fallback: first output
                for name, val in our_out.items():
                    our_arr = val.flatten().astype(np.float32)
                    print(f"  Our output '{name}': shape={val.shape}, "
                          f"min={val.min():.4f}, max={val.max():.4f}")
                    break

            if our_arr is not None:
                # Truncate to same size
                n = min(len(rknn_arr), len(our_arr))
                rknn_arr = rknn_arr[:n]
                our_arr = our_arr[:n]

                max_abs_diff = np.max(np.abs(our_arr - rknn_arr))
                rel_error = max_abs_diff / (np.max(np.abs(rknn_arr)) + 1e-8)
                mean_abs_diff = np.mean(np.abs(our_arr - rknn_arr))
                cos_sim = np.dot(our_arr, rknn_arr) / (
                    np.linalg.norm(our_arr) * np.linalg.norm(rknn_arr) + 1e-8)

                print(f"  RKNNLite output: min={rknn_arr.min():.4f}, max={rknn_arr.max():.4f}")
                print(f"  Max absolute diff:  {max_abs_diff:.6f}")
                print(f"  Mean absolute diff: {mean_abs_diff:.6f}")
                print(f"  Relative error:     {rel_error:.6f}")
                print(f"  Cosine similarity:  {cos_sim:.6f}")

                # Top-level sanity: are outputs in same ballpark?
                if cos_sim > 0.99:
                    print("  >> PASS: Outputs are numerically close (cosine > 0.99)")
                elif cos_sim > 0.95:
                    print("  >> WARN: Outputs roughly match (cosine > 0.95)")
                else:
                    print("  >> FAIL: Outputs differ significantly (cosine < 0.95)")


if __name__ == '__main__':
    main()
