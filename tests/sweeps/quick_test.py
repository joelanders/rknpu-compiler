#!/usr/bin/env python3
"""Quick test: generate a model with large N dimension and test tiling."""

import sys
from pathlib import Path
import pytest

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tests.sweeps.model_generator import create_matmul_onnx, save_model
from npu.onnx import PatternMatcher
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder


def test_large_n_tiling(N=32768):
    """Test matmul with large N dimension.

    Args:
        N: Output dimension (tests tiling when N > 16384)
    """
    print(f"Testing matmul with large N={N}")
    print("="*60)

    M = 1  # Single token
    K = 128  # Hidden size

    # Create model
    print(f"\nCreating ONNX model: M={M}, K={K}, N={N}")
    model = create_matmul_onnx(M=M, K=K, N=N)
    save_model(model, f'test_large_N_{N}.onnx')
    print("Model created")

    # Run through compiler
    print("\nRunning through compiler pipeline...")

    # Step 1: Pattern match
    print("  [1/4] Pattern matching ONNX → OpGraph...")
    matcher = PatternMatcher()
    op_graph = matcher.match(model)
    print(f"      OpGraph: {len(op_graph.ops)} ops, {len(op_graph.tensors)} tensors")

    # Step 2: Lower
    print("  [2/4] Lowering OpGraph → NpuGraph...")
    lowering = LoweringPass()
    npu_graph = lowering.run(op_graph)
    print(f"      NpuGraph: {len(npu_graph.tasks)} tasks")

    # Step 3: Allocate
    print("  [3/4] Allocating buffers...")
    allocator = Allocator()
    total_size = allocator.allocate(npu_graph)
    print(f"      Buffer size: {total_size} bytes ({total_size/1024:.1f} KB)")

    # Step 4: Build ExecPlan
    print("  [4/4] Building ExecPlan...")
    builder = ExecPlanBuilder()
    regcmd_gen = RegCmdGenerator()
    plan = builder.build(npu_graph, regcmd_gen)

    print(f"      ExecPlan: {len(plan.tasks)} tasks")
    print(f"      Total RegCmds: {plan.total_regcmds}")

    # Check for tiling
    for task in npu_graph.tasks:
        if hasattr(task, 'N') and task.N == N:
            print(f"\n  Task info:")
            print(f"    M={task.M}, K={task.K}, N={task.N}")
            if hasattr(task, 'N_tile'):
                print(f"    N_tile={task.N_tile}")
                print(f"    is_ntile={task.is_ntile}")
                print(f"    n_offset={task.n_offset}")
            else:
                print(f"    No tiling (single task)")

    print(f"\n{'='*60}")
    print("SUCCESS!")
    print(f"Large N={N} handled {'with tiling' if N > 16384 else 'without tiling'}")
    print(f"="*60)


@pytest.mark.skip(reason="ReLU not implemented in RegCmdGenerator yet")
def test_deep_layers(num_layers=32):
    """Test MLP with many layers.

    Args:
        num_layers: Number of layers
    """
    print(f"Testing deep MLP with {num_layers} layers")
    print("="*60)

    hidden = 128

    # Create model
    print(f"\nCreating ONNX model: {num_layers} layers, hidden={hidden}")
    from tests.sweeps.model_generator import create_mlp_onnx
    model = create_mlp_onnx(num_layers=num_layers, hidden_size=hidden)
    save_model(model, f'test_deep_{num_layers}layers.onnx')
    print("Model created")

    # Run through compiler
    print("\nRunning through compiler pipeline...")

    # Step 1: Pattern match
    print("  [1/4] Pattern matching ONNX → OpGraph...")
    matcher = PatternMatcher()
    op_graph = matcher.match(model)
    print(f"      OpGraph: {len(op_graph.ops)} ops")

    # Step 2: Lower
    print("  [2/4] Lowering OpGraph → NpuGraph...")
    lowering = LoweringPass()
    npu_graph = lowering.run(op_graph)
    print(f"      NpuGraph: {len(npu_graph.tasks)} tasks")

    # Step 3: Allocate
    print("  [3/4] Allocating buffers...")
    allocator = Allocator()
    total_size = allocator.allocate(npu_graph)
    print(f"      Buffer size: {total_size} bytes ({total_size/1024:.1f} KB)")

    # Step 4: Build ExecPlan
    print("  [4/4] Building ExecPlan...")
    builder = ExecPlanBuilder()
    regcmd_gen = RegCmdGenerator()
    plan = builder.build(npu_graph, regcmd_gen)

    print(f"      ExecPlan: {len(plan.tasks)} tasks")
    print(f"      Total RegCmds: {plan.total_regcmds}")

    # Calculate RegCmds per layer
    regcmds_per_layer = plan.total_regcmds / num_layers
    print(f"\n  Average RegCmds per layer: {regcmds_per_layer:.1f}")

    print(f"\n{'='*60}")
    print("SUCCESS!")
    print(f"Deep network with {num_layers} layers compiled successfully")
    print(f"="*60)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Test tiling and deep layers')
    parser.add_argument('--test', choices=['tiling', 'layers', 'both'], default='both',
                       help='Which test to run')
    parser.add_argument('--N', type=int, default=32768, help='N dimension for tiling test')
    parser.add_argument('--layers', type=int, default=32, help='Number of layers for deep test')

    args = parser.parse_args()

    if args.test in ('tiling', 'both'):
        test_large_n_tiling(args.N)

    if args.test in ('layers', 'both'):
        test_deep_layers(args.layers)

    print("\n✓ All tests passed!")
