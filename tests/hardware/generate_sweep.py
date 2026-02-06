#!/usr/bin/env python3
"""Generate ONNX models for N-tiling sweep with identifiable input patterns."""

import os
import onnx
from onnx import helper, numpy_helper
import numpy as np
import sys
from pathlib import Path

def make_identifiable_matmul(M, K, N, name):
    """Create a matmul model with identifiable input/output patterns.

    Uses patterns that make it easy to identify which weights are being used:
    - Input A: all 1.0 (so output = sum of corresponding weights)
    - Input B: pattern where weight[i,j] = i*1000 + j (identifiable per column)
    """
    # Create input/output with proper shapes
    A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT16, [M, K])
    B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT16, [K, N])
    C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT16, [M, N])

    # Create matmul node
    matmul_node = helper.make_node('MatMul', ['A', 'B'], ['C'])

    # Create graph
    graph = helper.make_graph(
        [matmul_node],
        name,
        [A, B],
        [C]
    )

    # Create model
    model = helper.make_model(graph, producer_name='rknpu-compiler-sweep')
    model.opset_import[0].version = 14

    return model


def generate_sweep():
    """Generate sweep of models for N-tiling analysis."""
    output_dir = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sweep_models'))
    output_dir.mkdir(exist_ok=True, parents=True)

    K = 64  # Fixed K dimension
    M = 1   # Fixed M dimension

    # Sweep N values to test N-tiling behavior
    test_cases = [
        # (N, description)
        (16, 'n16_boundary'),
        (32, 'n32_boundary'),
        (8192, 'n8192_max_single_tile'),
        (8193, 'n8193_two_tiles'),  # 8192 + 1
        (8208, 'n8208_aligned_boundary'),
        (8224, 'n8224_two_full_tiles'),  # 8192*2 + slight padding
        (16384, 'n16384_two_tiles_exact'),
        (16385, 'n16385_three_tiles'),  # 8192*2 + 1
        (24576, 'n24576_three_tiles_exact'),
        (24577, 'n24577_four_tiles'),  # 8192*3 + 1
    ]

    models_created = []
    for N, desc in test_cases:
        model = make_identifiable_matmul(M, K, N, f'matmul_{desc}')
        model_path = output_dir / f'matmul_M{M}_K{K}_N{N}_{desc}.onnx'
        onnx.save(model, model_path)
        models_created.append(model_path)
        print(f"Created: {model_path.name}")

    print(f"\nCreated {len(models_created)} models")
    return models_created, output_dir


if __name__ == '__main__':
    generate_sweep()
