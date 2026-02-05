#!/usr/bin/env python3
"""Convert simple ONNX matmul to RKNN format using Rockchip's toolkit."""

import sys
import os
from pathlib import Path

# Try to import RKNN API
try:
    from rknn.api import RKNN
except ImportError:
    print("Error: RKNN API not available")
    print("Please install rknn-toolkit2 or activate the correct environment")
    sys.exit(1)


def convert_onnx_to_rknn(onnx_file: str, output_dir: str = '.'):
    """Convert ONNX model to RKNN format.

    Args:
        onnx_file: Path to ONNX model file
        output_dir: Output directory for RKNN file

    Returns:
        Path to generated RKNN file
    """
    onnx_path = Path(onnx_file)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_file}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    rknn_file = output_path / onnx_path.with_suffix('.rknn').name

    # Create RKNN object
    rknn = RKNN()

    print(f"Converting {onnx_path.name} to RKNN format...")
    print("-" * 70)

    # Config - use default settings for RK3588
    # target_platform='rk3588' is important for correct optimization
    print("Configuring for RK3588 platform...")
    rknn.config(
        target_platform='rk3588',
        quantized_dtype='w8a8',  # 8-bit weights, 8-bit activations
        optimization_level=3,  # Maximum optimization
    )

    # Load ONNX model
    print(f"Loading ONNX model: {onnx_path}")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        print(f"Error loading ONNX model: {ret}")
        return None

    # Build RKNN model
    print("Building RKNN model...")
    ret = rknn.build(
        do_quantization=False,  # No quantization for simpler testing
    )
    if ret != 0:
        print(f"Error building RKNN model: {ret}")
        return None

    # Export RKNN model
    print(f"Exporting RKNN model to: {rknn_file}")
    ret = rknn.export_rknn(str(rknn_file))
    if ret != 0:
        print(f"Error exporting RKNN model: {ret}")
        return None

    # Get model info
    try:
        print("-" * 70)
        print("Model info:")
        rknn.eval_perf()
    except:
        pass

    # Cleanup
    rknn.release()

    file_size = rknn_file.stat().st_size
    print(f"\n✓ Success! Generated: {rknn_file}")
    print(f"  File size: {file_size} bytes ({file_size/1024:.1f} KB)")

    return rknn_file


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Convert ONNX to RKNN')
    parser.add_argument('onnx_file', help='Path to ONNX model file')
    parser.add_argument('--output-dir', default='.', help='Output directory')

    args = parser.parse_args()

    try:
        rknn_file = convert_onnx_to_rknn(args.onnx_file, args.output_dir)

        if rknn_file:
            print("\n" + "=" * 70)
            print("NEXT STEPS:")
            print("=" * 70)
            print(f"1. Run with interceptor to capture traces:")
            print(f"   cd ~/code/smolvlm_rk3588_full_npu_native/capture_tool")
            print(f"   LD_PRELOAD=./libintercept.so \\")
            print(f"     ./capture_block {rknn_file.absolute()} 1 1")
            print()
            print(f"2. Extract RegCmds:")
            print(f"   python tests/hardware/extract_rockchip_regcmds.py \\")
            print(f"     captures/capture_block/ 0")
            print()
            print(f"3. Compare with our compiler:")
            print(f"   python tests/hardware/compare_regcmds.py \\")
            print(f"     --rockchip captures/capture_block/regcmds_submit0.json")
            print()
            return 0
        else:
            return 1

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
