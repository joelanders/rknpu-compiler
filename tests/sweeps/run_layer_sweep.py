#!/usr/bin/env python3
"""Deep layer sweep: test many matmul layers and compare with Rockchip results."""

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
from tests.sweeps.model_generator import create_layer_sweep_models, save_model


def run_layer_sweep(layer_counts=None, hidden_size=128, save_models=False, output_dir='layer_sweep_results'):
    """Run layer count sweep across various network depths.

    Args:
        layer_counts: List of layer counts to test
        hidden_size: Hidden dimension for all layers
        save_models: Whether to save ONNX models to disk
        output_dir: Directory for results

    Returns:
        Dictionary of results
    """
    results = {
        'sweep_type': 'layers',
        'hidden_size': hidden_size,
        'models': [],
    }

    os.makedirs(output_dir, exist_ok=True)

    if layer_counts is None:
        layer_counts = [1, 2, 4, 8, 16, 32, 64, 128]

    print(f"Running layer sweep with {len(layer_counts)} configurations")
    print(f"Hidden size: {hidden_size}")

    for model, num_layers, h in create_layer_sweep_models(layer_counts):
        print(f"\n{'='*60}")
        print(f"Testing: {num_layers} layers, hidden={h}")
        print(f"{'='*60}")

        # Save model if requested
        if save_models:
            model_path = os.path.join(output_dir, f'model_{num_layers}layers_{h}h.onnx')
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
                'num_layers': num_layers,
                'hidden_size': h,
                'num_ops': len(npu_graph.tasks),
                'num_regcmds': plan.total_regcmds,
                'buffer_size_bytes': total_size,
                'success': True,
            }

            print(f"  Ops: {result['num_ops']}")
            print(f"  RegCmds: {result['num_regcmds']}")
            print(f"  Buffer: {result['buffer_size_bytes']} bytes ({result['buffer_size_bytes']/1024:.1f} KB)")

        except Exception as e:
            print(f"  ERROR: {e}")
            result = {
                'num_layers': num_layers,
                'hidden_size': h,
                'success': False,
                'error': str(e),
            }

        results['models'].append(result)

    # Save results
    results_path = os.path.join(output_dir, 'layer_sweep_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to: {results_path}")
    print(f"Total models tested: {len(results['models'])}")

    return results


def compare_with_rockchip_reference(our_results, rockchip_path):
    """Compare our layer sweep results with Rockchip's reference.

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
            key = f"{model.get('hidden_size', 'N/A')}_{model['num_layers']}"
            rockchip_lookup[key] = model

        # Compare each model
        for our_model in our_results.get('models', []):
            if not our_model['success']:
                continue

            key = f"{our_model['hidden_size']}_{our_model['num_layers']}"

            if key in rockchip_lookup:
                rockchip_model = rockchip_lookup[key]

                print(f"\nModel: {our_model['num_layers']} layers, hidden={our_model['hidden_size']}")
                print(f"  Our compiler:    {our_model['num_regcmds']} RegCmds")
                print(f"  Rockchip:        {rockchip_model.get('regcmd_count', 'N/A')} RegCmds")

                # Check if counts match
                if our_model['num_regcmds'] == rockchip_model.get('regcmd_count'):
                    print(f"  ✓ MATCH")
                else:
                    print(f"  ✗ MISMATCH ({our_model['num_regcmds']} vs {rockchip_model.get('regcmd_count')})")
                    diff = our_model['num_regcmds'] - rockchip_model.get('regcmd_count', 0)
                    print(f"    Difference: {diff} RegCmds")

            else:
                print(f"\nModel: {our_model['num_layers']} layers, hidden={our_model['hidden_size']}")
                print(f"  Not found in Rockchip reference")

    except FileNotFoundError:
        print(f"\nRockchip reference not found: {rockchip_path}")
    except Exception as e:
        print(f"\nError loading Rockchip reference: {e}")


def main():
    """Run layer sweep and comparison."""
    import argparse

    parser = argparse.ArgumentParser(description='Run layer sweep')
    parser.add_argument('--layers', type=str, help='Comma-separated layer counts (e.g., "1,2,4,8")')
    parser.add_argument('--hidden-size', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--save-models', action='store_true', help='Save ONNX models to disk')
    parser.add_argument('--output-dir', default='layer_sweep_results', help='Output directory')
    parser.add_argument('--compare', type=str, help='Path to Rockchip reference JSON')

    args = parser.parse_args()

    # Parse layer counts if provided
    layer_counts = None
    if args.layers:
        layer_counts = [int(x) for x in args.layers.split(',')]

    # Run sweep
    results = run_layer_sweep(
        layer_counts=layer_counts,
        hidden_size=args.hidden_size,
        save_models=args.save_models,
        output_dir=args.output_dir,
    )

    # Compare with Rockchip if requested
    if args.compare:
        compare_with_rockchip_reference(results, args.compare)


if __name__ == '__main__':
    main()
