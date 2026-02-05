#!/usr/bin/env python3
"""Compare our compiler output with Rockchip reference data.

This script:
1. Runs our compiler on sweep models
2. Extracts metrics (RegCmd counts, buffer sizes, task counts)
3. Compares against Rockchip's expected behavior from runtime traces
4. Generates a comparison report
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Any

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from npu.onnx import PatternMatcher
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from tests.sweeps.model_generator import (
    create_tiling_test_models,
    create_layer_sweep_models,
    save_model,
)


# Expected RegCmd counts from Rockchip runtime trace analysis
# Based on API_AND_TASK_MAPPING.md and runtime traces
ROCKCHIP_EXPECTED = {
    # MatMul operations
    "matmul_small": {  # Small matrices (M <= 32, K <= 128, N <= 512)
        "regcmds": 112,
        "description": "Small matrix multiplication",
    },
    "matmul_large": {  # Large N dimension (N > 16384)
        "regcmds": 112,
        "description": "Large matrix multiplication with N-tiling",
        "n_tile": 16384,
    },

    # Elementwise operations
    "elementwise_unary": {
        "regcmds": 73,
        "description": "Unary elementwise (ReLU, Sigmoid, Tanh)",
    },
    "elementwise_binary": {
        "regcmds": 73,
        "description": "Binary elementwise (Add, Mul, Sub, Div)",
    },

    # Layer patterns
    "transformer_layer": {
        "regcmds": "~185-190",  # Approximate for matmul + elementwise
        "description": "Single transformer layer (matmul + relu)",
    },
}


def compile_model(model, model_name: str) -> Dict[str, Any]:
    """Compile ONNX model and extract metrics.

    Args:
        model: ONNX model
        model_name: Model identifier

    Returns:
        Dictionary with compilation metrics
    """
    try:
        # Step 1: Pattern match
        matcher = PatternMatcher()
        op_graph = matcher.match(model)

        # Step 2: Lower
        lowering = LoweringPass()
        npu_graph = lowering.run(op_graph)

        # Step 3: Allocate
        allocator = Allocator()
        total_size = allocator.allocate(npu_graph)

        # Step 4: Build ExecPlan
        builder = ExecPlanBuilder()
        regcmd_gen = RegCmdGenerator()
        plan = builder.build(npu_graph, regcmd_gen)

        # Analyze operation types
        op_types = {}
        for task in npu_graph.tasks:
            op_type = task.__class__.__name__
            op_types[op_type] = op_types.get(op_type, 0) + 1

        return {
            "model": model_name,
            "success": True,
            "num_ops": len(npu_graph.tasks),
            "num_regcmds": plan.total_regcmds,
            "buffer_size_bytes": total_size,
            "op_types": op_types,
            "regcmds_per_op": plan.total_regcmds / len(npu_graph.tasks) if npu_graph.tasks else 0,
        }

    except Exception as e:
        return {
            "model": model_name,
            "success": False,
            "error": str(e),
        }


def compare_tiling_sweep(n_values=None, output_file="tiling_comparison.json"):
    """Run tiling sweep and compare with Rockchip expectations.

    Args:
        n_values: List of N dimensions to test
        output_file: Output file for comparison results
    """
    if n_values is None:
        n_values = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    print("=" * 70)
    print("TILING SWEEP: Our Compiler vs Rockchip Expectations")
    print("=" * 70)

    results = {
        "sweep_type": "tiling",
        "models": [],
    }

    M = 1
    K = 128

    for model, M_val, K_val, N in create_tiling_test_models(n_values):
        model_name = f"matmul_{M}x{K}x{N}"

        print(f"\nTesting: {model_name}")
        print("-" * 70)

        # Compile with our compiler
        our_result = compile_model(model, model_name)

        # Get Rockchip expectations
        if N > 16384:
            expected = ROCKCHIP_EXPECTED["matmul_large"]
            expected_type = "matmul_large (with N-tiling)"
        else:
            expected = ROCKCHIP_EXPECTED["matmul_small"]
            expected_type = "matmul_small"

        # Compare
        print(f"  Our compiler:     {our_result['num_regcmds']} RegCmds")
        print(f"  Rockchip expect:  {expected['regcmds']} RegCmds ({expected_type})")

        match = our_result['num_regcmds'] == expected['regcmds']
        print(f"  Match:            {'✓ YES' if match else '✗ NO'}")

        # Store result
        result = {
            "model": model_name,
            "M": M,
            "K": K,
            "N": N,
            "our_result": our_result,
            "rockchip_expected": expected,
            "match": match,
        }
        results["models"].append(result)

    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Results saved to: {output_file}")

    # Summary
    total = len(results["models"])
    matched = sum(1 for r in results["models"] if r["match"])
    print(f"Summary: {matched}/{total} models match Rockchip expectations")

    return results


def compare_layer_sweep(layer_counts=None, output_file="layer_comparison.json"):
    """Run layer sweep and compare with Rockchip expectations.

    Args:
        layer_counts: List of layer counts to test
        output_file: Output file for comparison results
    """
    if layer_counts is None:
        layer_counts = [1, 2, 4, 8, 16, 32]

    print("=" * 70)
    print("LAYER SWEEP: Our Compiler vs Rockchip Expectations")
    print("=" * 70)

    results = {
        "sweep_type": "layers",
        "models": [],
    }

    hidden_size = 128

    for model, num_layers, h in create_layer_sweep_models(layer_counts):
        model_name = f"mlp_{num_layers}layers_{h}h"

        print(f"\nTesting: {model_name}")
        print("-" * 70)

        # Compile with our compiler
        our_result = compile_model(model, model_name)

        if not our_result["success"]:
            print(f"  ERROR: {our_result.get('error')}")
            continue

        # Get Rockchip expectations
        expected = ROCKCHIP_EXPECTED["transformer_layer"]
        expected_regcmds = num_layers * 185  # Approximate: 185 RegCmds per layer

        print(f"  Our compiler:     {our_result['num_regcmds']} RegCmds")
        print(f"  Rockchip expect:  ~{expected_regcmds} RegCmds (~185/layer)")
        print(f"  RegCmds/layer:    {our_result['regcmds_per_op']:.1f}")
        print(f"  Buffer size:      {our_result['buffer_size_bytes']} bytes ({our_result['buffer_size_bytes']/1024:.1f} KB)")

        # Check if within reasonable range
        within_range = abs(our_result['num_regcmds'] - expected_regcmds) < (expected_regcmds * 0.1)
        print(f"  Within range:     {'✓ YES' if within_range else '✗ NO'}")

        # Store result
        result = {
            "model": model_name,
            "num_layers": num_layers,
            "hidden_size": h,
            "our_result": our_result,
            "rockchip_expected": expected,
            "expected_regcmds": expected_regcmds,
            "within_range": within_range,
        }
        results["models"].append(result)

    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Results saved to: {output_file}")

    # Summary
    total = len(results["models"])
    within_range_count = sum(1 for r in results["models"] if r["within_range"])
    print(f"Summary: {within_range_count}/{total} models within expected range")

    return results


def main():
    """Run all comparisons."""
    import argparse

    parser = argparse.ArgumentParser(description='Compare compiler with Rockchip')
    parser.add_argument('--test', choices=['tiling', 'layers', 'both'], default='both',
                       help='Which comparison to run')
    parser.add_argument('--n-values', type=str, help='Comma-separated N values')
    parser.add_argument('--layers', type=str, help='Comma-separated layer counts')

    args = parser.parse_args()

    # Parse arguments
    n_values = None
    if args.n_values:
        n_values = [int(x) for x in args.n_values.split(',')]

    layer_counts = None
    if args.layers:
        layer_counts = [int(x) for x in args.layers.split(',')]

    # Run comparisons
    if args.test in ('tiling', 'both'):
        compare_tiling_sweep(n_values)

    if args.test in ('layers', 'both'):
        compare_layer_sweep(layer_counts)

    print("\n✓ Comparison complete!")


if __name__ == '__main__':
    main()
