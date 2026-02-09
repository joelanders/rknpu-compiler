#!/bin/bash
# Trace N-tiling sweep models with Rockchip runtime interceptor

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWEEP_DIR="$SCRIPT_DIR/sweep_models"
RKNN_TRACE_DIR="$HOME/code/00-rk3588-reverse-info/runtime_trace_models/capture"

cd "$SWEEP_DIR"

echo "=== Tracing N-tiling sweep models ==="
echo "Output directory: $SWEEP_DIR"
echo "Interceptor: $RKNN_TRACE_DIR"
echo

# Make sure interceptor is built
(cd "$RKNN_TRACE_DIR" && make > /dev/null 2>&1)

for rknn in matmul_M1_K64_N8*.rknn matmul_M1_K64_N16*.rknn matmul_M1_K64_N32*.rknn; do
    if [ ! -f "$rknn" ]; then
        continue
    fi

    echo "Tracing $rknn..."
    base="${rknn%.rknn}"

    # Run with interceptor
    RKNN_TRACE="trace_${base}.log" \
    RKNN_BUFFERS="buffers_${base}" \
    LD_PRELOAD="$RKNN_TRACE_DIR/libintercept_rkllm.so" \
    "$RKNN_TRACE_DIR/rknn_runner_core" "$rknn" 1 \
        > "output_${base}.log" 2>&1 || echo "  (exited with code $?)"

    # Check if trace was created
    if [ -f "trace_${base}.log" ]; then
        lines=$(wc -l < "trace_${base}.log")
        echo "  ✓ Trace created: $lines lines"
    else
        echo "  ✗ Failed to create trace"
    fi

    echo
done

echo "=== Tracing complete ==="
echo
echo "To analyze traces:"
echo "  cd $SWEEP_DIR"
echo "  # Extract RegCmd DMA addresses for each submit"
echo "  grep 'SUBMIT' trace_*.log"
echo
echo "  # Extract weight DMA addresses"
echo "  grep 'weights_buf.dma_addr' trace_*.log"
