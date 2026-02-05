#!/usr/bin/env python3
"""Tiling sweep: test various matrix dimensions and compare with Rockchip results."""

import sys
import os
import json
from pathlib import Path

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from npu.onnx import PatternMatcher
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from tests.sweeps.model_generator import create_tiling_test_models, save_model


def run_tiling_sweep(n_values=None, save_models=False, output_dir='tiling_sweep_results'):
    """Run tiling sweep across various N dimensions.

    Args:
        n_values: List of N dimensions to test
        save_models: Whether to save ONNX models to disk
        output_dir: Directory for results

    Returns:
        Dictionary of results
    """
    results = {
        'sweep_type': 'tiling',
        'models': [],
    }

    os.makedirs(output_dir, exist_ok=True)

    if n_values is None:
        # Test N dimensions that trigger tiling in RKLLM
        n_values = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    print(f"Running tiling sweep with N={n_values}")

    for model, M, K, N in create_tiling_test_models(n_values):
        print(f"\n{'='*60}")
        print(f"Testing: M={M}, K={K}, N={N}")
        print(f"{'='*60}")

        # Save model if requested
        if save_models:
            model_path = os.path.join(output_dir, f'model_M{M}_K{K}_N{N}.onnx')
            save_model(model, model_path)
            print(f"Model saved: {model_path}")

        # Run through our compiler pipeline
        try:
            # Step 1: Pattern match ONNX → OpGraph
            matcher = PatternMatcher()
            op_graph = matcher.match(model)

            # Step 2: Lower to NpuGraph
            lowering = LoweringPass()
            npu_graph = lowering.run(op_graph)

            # Step 3: Allocate buffers
            allocator = Allocator()
            total_size = allocator.allocate(npu_graph)

            # Step 4: Build ExecPlan
            builder = ExecPlanBuilder()
            regcmd_gen = RegCmdGenerator()
            plan = builder.build(npu_graph, regcmd_gen)

            # Collect results
            result = {
                'M': M,
                'K': K,
                'N': N,
                'n_tiled': N > 16384,  # Does this require tiling?
                'num_ops': len(npu_graph.tasks),
                'num_regcmds': plan.total_regcmds,
                'buffer_size_bytes': total_size,
                'success': True,
            }

            # Check if AbstractMatmulTask has tiling
            for task in npu_graph.tasks:
                if hasattr(task, 'N_tile') and task.N_tile is not None:
                    result['n_tile'] = task.N_tile
                    result['is_ntile'] = task.is_ntile
                    result['n_offset'] = task.n_offset

            print(f"  Ops: {result['num_ops']}")
            print(f"  RegCmds: {result['num_regcmds']}")
            print(f"  Buffer: {result['buffer_size_bytes']} bytes")
            if 'n_tile' in result:
                print(f"  N-tile: {result['n_tile']}, is_ntile={result['is_ntile']}")

        except Exception as e:
            print(f"  ERROR: {e}")
            result = {
                'M': M,
                'K': K,
                'N': N,
                'success': False,
                'error': str(e),
            }

        results['models'].append(result)

    # Save results
    results_path = os.path.join(output_dir, 'tiling_sweep_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to: {results_path}")
    print(f"Total models tested: {len(results['models'])}")

    return results


def compare_with_rockchip_reference(our_results, rockchip_path):
    """Compare our results with Rockchip's reference conversion.

    Args:
        our_results: Results from our compiler
        rockchip_path: Path to Rockchip conversion results JSON
    """
    try:
        with open(rockchip_path, 'r') as f:
            rockchip_data = json.load(f)

        print("\n" + "="*60)
        print("COMPARISON WITH ROCKCHIP REFERENCE")
        print("="*60)

        # Create lookup for Rockchip results
        rockchip_lookup = {}
        for model in rockchip_data.get('models', []):
            key = f"{model['M']}_{model['K']}_{model['N']}"
            rockchip_lookup[key] = model

        # Compare each model
        for our_model in our_results.get('models', []):
            key = f"{our_model['M']}_{our_model['K']}_{our_model['N']}"

            if key in rockchip_lookup:
                rockchip_model = rockchip_lookup[key]

                print(f"\nModel: M={our_model['M']}, K={our_model['K']}, N={our_model['N']}")
                print(f"  Our compiler:    {our_model['num_regcmds']} RegCmds")
                print(f"  Rockchip:        {rockchip_model.get('regcmd_count', 'N/A')} RegCmds")

                # Check if counts match
                if our_model['num_regcmds'] == rockchip_model.get('regcmd_count'):
                    print(f"  ✓ MATCH")
                else:
                    print(f"  ✗ MISMATCH ({our_model['num_regcmds']} vs {rockchip_model.get('regcmd_count')})")

            else:
                print(f"\nModel: M={our_model['M']}, K={our_model['K']}, N={our_model['N']}")
                print(f"  Not found in Rockchip reference")

    except FileNotFoundError:
        print(f"\nRockchip reference not found: {rockchip_path}")
    except Exception as e:
        print(f"\nError loading Rockchip reference: {e}")


def main():
    """Run tiling sweep and comparison."""
    import argparse

    parser = argparse.ArgumentParser(description='Run tiling sweep')
    parser.add_argument('--save-models', action='store_true', help='Save ONNX models to disk')
    parser.add_argument('--output-dir', default='tiling_sweep_results', help='Output directory')
    parser.add_argument('--compare', type=str, help='Path to Rockchip reference JSON')
    parser.add_argument('--n-values', type=str, help='Comma-separated N values (e.g., "256,512,1024")')

    args = parser.parse_args()

    # Parse N values if provided
    n_values = None
    if args.n_values:
        n_values = [int(x) for x in args.n_values.split(',')]

    # Run sweep
    results = run_tiling_sweep(
        n_values=n_values,
        save_models=args.save_models,
        output_dir=args.output_dir,
    )

    # Compare with Rockchip if requested
    if args.compare:
        compare_with_rockchip_reference(results, args.compare)


if __name__ == '__main__':
    main()
