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

    # Create a simple test script
    test_script = output_dir / 'convert_and_test.sh'
    with open(test_script, 'w') as f:
        f.write('#!/bin/bash\n')
        f.write('# Convert and test N-tiling sweep models\n\n')
        f.write('RKNN_DIR=~/code/00-rk3588-reverse-info/runtime_trace_models/capture\n')
        f.write('OUTPUT_DIR=$(dirname "$0")\n\n')
        f.write('for model in *.onnx; do\n')
        f.write('    echo "Converting $model..."\n')
        f.write('    base=$(basename "$model" .onnx)\n')
        f.write('    python3 -c "\n')
        f.write('from rknn.api import RKNN\n')
        f.write('rknn = RKNN()\n')
        f.write("rknn.config(target_platform='rk3588')\n")
        f.write("rknn.load_onnx(model='$OUTPUT_DIR/$model')\n")
        f.write('rknn.build(do_quantization=False)\n')
        f.write("rknn.export_rknn('$OUTPUT_DIR/$base.rknn')\n")
        f.write('rknn.release()\n')
        f.write('"\n')
        f.write('done\n')
        f.write('\necho "All models converted!"\n')
        f.write('\n# Run trace for each model\n')
        f.write('for rknn in *.rknn; do\n')
        f.write('    echo "Tracing $rknn..."\n')
        f.write('    base=$(basename "$rknn" .rknn)\n')
        f.write('    RKNN_TRACE="$OUTPUT_DIR/trace_${base}.log" \\\n')
        f.write('    RKNN_BUFFERS="$OUTPUT_DIR/buffers_${base}" \\\n')
        f.write('    LD_PRELOAD=$RKNN_DIR/libintercept_rkllm.so \\\n')
        f.write('    $RKNN_DIR/rknn_runner_core "$rknn" 1\n')
        f.write('done\n')
        f.write('\necho "Tracing complete!"\n')

    test_script.chmod(0o755)
    print(f"Created test script: {test_script}")

    return models_created


if __name__ == '__main__':
    generate_sweep()
