#!/bin/bash
# Convert N-tiling sweep models to RKNN format

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWEEP_DIR="$SCRIPT_DIR/sweep_models"
cd "$SWEEP_DIR"

echo "=== Converting ONNX models to RKNN ==="
echo "Output directory: $SWEEP_DIR"
echo

for onnx in matmul_M1_K64_N*.onnx; do
    if [ ! -f "$onnx" ]; then
        continue
    fi

    echo "Converting $onnx..."
    base="${onnx%.onnx}"

    python3 << EOF
from rknn.api import RKNN

rknn = RKNN()
rknn.config(
    target_platform='rk3588',
    quantized_dtype='w8a8',
    optimization_level=3,
)
rknn.load_onnx(model='$onnx')
rknn.build(do_quantization=False)
rknn.export_rknn('$base.rknn')
rknn.release()
EOF

    if [ -f "${base}.rknn" ]; then
        echo "  ✓ Created ${base}.rknn"
    else
        echo "  ✗ Failed to create ${base}.rknn"
        exit 1
    fi
done

echo
echo "=== Conversion complete ==="
echo
echo "Next: Run trace_sweep.sh to trace model execution"
