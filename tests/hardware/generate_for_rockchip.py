#!/usr/bin/env python3
"""
Generate a simple matmul ONNX model and provide instructions for
Rockchip conversion + runtime tracing.

This creates the minimal test case for exact RegCmd comparison.
"""

import sys
from pathlib import Path

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tests.sweeps.model_generator import create_matmul_onnx, save_model
import onnx


def generate_simple_matmul(M=1, K=128, N=256, output_dir='.'):
    """Generate a simple matmul ONNX model.

    Args:
        M: Batch/sequence dimension
        K: Inner dimension
        N: Output dimension
        output_dir: Output directory
    """
    output_path = Path(output_dir)

    # Create model
    model = create_matmul_onnx(M=M, K=K, N=N)
    onnx_file = output_path / f'simple_matmul_{M}x{K}x{N}.onnx'

    save_model(model, str(onnx_file))

    # Print model info
    print(f"Generated: {onnx_file}")
    print(f"  Input A: [{M}, {K}]")
    print(f"  Input B: [{K}, {N}]")
    print(f"  Output C: [{M}, {N}]")
    print(f"  File size: {onnx_file.stat().st_size} bytes")

    return onnx_file


def print_rockchip_conversion_instructions(onnx_file):
    """Print instructions for Rockchip conversion and tracing.

    Args:
        onnx_file: Path to ONNX file
    """
    model_name = onnx_file.stem
    rknn_file = onnx_file.with_suffix('.rknn')

    print("\n" + "=" * 70)
    print("ROCKCHIP CONVERSION + TRACING INSTRUCTIONS")
    print("=" * 70)
    print()
    print("Step 1: Convert ONNX to RKNN (if convert tool available)")
    print("-" * 70)
    print(f"  cd /path/to/rknn-toolkit2")
    print(f"  python convert.py {onnx_file.absolute()}")
    print(f"  # Output: {rknn_file}")
    print()

    print("Step 2: Build capture_tool interceptor")
    print("-" * 70)
    print(f"  cd ~/code/smolvlm_rk3588_full_npu_native/capture_tool")
    print(f"  make")
    print()

    print("Step 3: Run model with interceptor")
    print("-" * 70)
    print(f"  cd ~/code/smolvlm_rk3588_full_npu_native/capture_tool")
    print(f"  LD_PRELOAD=./libintercept.so \\")
    print(f"    ./capture_block {rknn_file.absolute()} 1 1")
    print(f"  # This will create a captures/ directory with:")
    print(f"  #   - manifest.json (ioctl trace)")
    print(f"  #   - buffers/ (DMA buffer dumps)")
    print(f"  #   - tasks.c (RegCmd binary data)")
    print()

    print("Step 4: Extract RegCmds from trace")
    print("-" * 70)
    print(f"  python tests/hardware/extract_rockchip_regcmds.py \\")
    print(f"    captures/capture_block/ 0")
    print()

    print("Step 5: Compare with our compiler")
    print("-" * 70)
    print(f"  python tests/hardware/compare_regcmds.py \\")
    print(f"    --rockchip captures/capture_block/regcmds_submit0.json \\")
    print(f"    --M {onnx_file.stem.split('_')[2].split('x')[0]} \\")
    print(f"    --K {onnx_file.stem.split('_')[2].split('x')[1]} \\")
    print(f"    --N {onnx_file.stem.split('_')[2].split('x')[2]}")
    print()

    print("Alternative: Use existing RKLLM models")
    print("-" * 70)
    print(f"If you have existing .rkllm files:")
    print(f"  1. Find a simple matmul-only model")
    print(f"  2. Run with RKLLM interceptor (from 00-rk3588-reverse-info/runtime_trace_models/capture/)")
    print(f"  3. Extract and compare")
    print()

    print("=" * 70)


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate simple matmul for Rockchip tracing')
    parser.add_argument('--M', type=int, default=1, help='M dimension')
    parser.add_argument('--K', type=int, default=128, help='K dimension')
    parser.add_argument('--N', type=int, default=256, help='N dimension')
    parser.add_argument('--output-dir', default='/tmp/rknpu_test', help='Output directory')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate model
    print("=" * 70)
    print("GENERATING SIMPLE MATMUL MODEL FOR ROCKCHIP TRACING")
    print("=" * 70)
    print()

    onnx_file = generate_simple_matmul(args.M, args.K, args.N, output_dir)

    # Print instructions
    print_rockchip_conversion_instructions(onnx_file)

    print(f"\nModel file: {onnx_file}")
    print(f"Output directory: {output_dir}")


if __name__ == '__main__':
    main()
