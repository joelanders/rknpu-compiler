#!/usr/bin/env python3
"""ONNX model generator for testing tiling and deep layers."""

import numpy as np
import onnx
from onnx import helper, numpy_helper


def create_matmul_onnx(M=1, K=128, N=256, with_relu=False):
    """Create ONNX model with single MatMul operation.

    Args:
        M: Batch/sequence dimension
        K: Inner dimension
        N: Output/features dimension
        with_relu: Whether to add ReLU activation

    Returns:
        ONNX model
    """
    # Create inputs
    A = helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, [M, K])
    B = helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, [K, N])

    if with_relu:
        C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [M, N])
        D = helper.make_tensor_value_info('D', onnx.TensorProto.FLOAT, [M, N])

        matmul = helper.make_node('MatMul', ['A', 'B'], ['C'], name='matmul')
        relu = helper.make_node('Relu', ['C'], ['D'], name='relu')

        graph = helper.make_graph(
            [matmul, relu],
            f'matmul_relu_{M}x{K}x{N}',
            [A, B],
            [D],
        )
    else:
        C = helper.make_tensor_value_info('C', onnx.TensorProto.FLOAT, [M, N])
        matmul = helper.make_node('MatMul', ['A', 'B'], ['C'], name='matmul')

        graph = helper.make_graph(
            [matmul],
            f'matmul_{M}x{K}x{N}',
            [A, B],
            [C],
        )

    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    return model


def create_mlp_onnx(num_layers=2, hidden_size=128, input_size=128, output_size=64):
    """Create ONNX model for MLP with specified layers.

    Args:
        num_layers: Number of matmul layers
        hidden_size: Hidden dimension
        input_size: Input dimension
        output_size: Output dimension

    Returns:
        ONNX model
    """
    # Create input
    input_vi = helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [1, input_size])

    nodes = []
    input_names = ['input']
    output_names = []
    initializers = []

    # Create layers
    for i in range(num_layers):
        if i == num_layers - 1:
            # Last layer: input_size → output_size
            out_size = output_size
            has_relu = False
        else:
            # Hidden layer: input_size → hidden_size (with ReLU)
            out_size = hidden_size
            has_relu = True

        # Weight tensor
        W_value = np.random.randn(input_size, out_size).astype(np.float32)
        W = helper.make_tensor(f'W{i}', onnx.TensorProto.FLOAT, [input_size, out_size], W_value.flatten())
        initializers.append(W)

        # Current tensor name
        current = input_names[-1]
        next_name = f'hidden{i}' if i < num_layers - 1 else 'output'

        # MatMul
        matmul = helper.make_node('MatMul', [current, f'W{i}'], [next_name], name=f'layer{i}_matmul')
        nodes.append(matmul)

        # ReLU (except last layer)
        if has_relu:
            relu = helper.make_node('Relu', [next_name], [next_name], name=f'layer{i}_relu')
            nodes.append(relu)

        input_names = [next_name]

    output_vi = helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [1, output_size])
    output_names = [output_vi.name]

    graph = helper.make_graph(
        nodes,
        f'mlp_{num_layers}layers',
        [input_vi],
        [output_vi],
        initializers,
    )

    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    return model


def create_tiling_test_models(n_values=None):
    """Generate models for tiling sweep.

    Args:
        n_values: List of N dimensions to test (default: powers of 2 from 256 to 32768)

    Yields:
        Tuple of (model, M, K, N) for each configuration
    """
    if n_values is None:
        n_values = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    M = 1  # Single token/prompt
    K = 128  # Hidden size
    for N in n_values:
        model = create_matmul_onnx(M=M, K=K, N=N)
        yield model, M, K, N


def create_layer_sweep_models(layer_counts=None):
    """Generate models for layer count sweep.

    Args:
        layer_counts: List of layer counts (default: 1, 2, 4, 8, 16, 32, 64, 128)

    Yields:
        Tuple of (model, num_layers, hidden_size)
    """
    if layer_counts is None:
        layer_counts = [1, 2, 4, 8, 16, 32, 64, 128]

    hidden_size = 128
    for num_layers in layer_counts:
        model = create_mlp_onnx(
            num_layers=num_layers,
            hidden_size=hidden_size,
            input_size=hidden_size,
            output_size=hidden_size,
        )
        yield model, num_layers, hidden_size


def save_model(model, filename):
    """Save ONNX model to file.

    Args:
        model: ONNX model
        filename: Output file path
    """
    onnx.save(model, filename)


def load_model(filename):
    """Load ONNX model from file.

    Args:
        filename: Path to ONNX file

    Returns:
        ONNX model
    """
    return onnx.load(filename)


if __name__ == '__main__':
    import sys

    # Generate tiling test models
    print("Generating tiling test models...")
    for model, M, K, N in create_tiling_test_models():
        filename = f'test_matmul_{M}x{K}x{N}.onnx'
        save_model(model, filename)
        print(f'  Created {filename}')

    # Generate layer sweep models
    print("\nGenerating layer sweep models...")
    for model, num_layers, hidden_size in create_layer_sweep_models():
        filename = f'test_mlp_{num_layers}layers_{hidden_size}h.onnx'
        save_model(model, filename)
        print(f'  Created {filename}')

    print("\nDone!")
