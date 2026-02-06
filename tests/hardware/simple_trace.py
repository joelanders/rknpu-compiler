#!/usr/bin/env python3
"""Simple tracer to extract DMA addresses from RKNN execution."""

import subprocess
import os
import sys
import re

def trace_with_strace(model_path):
    """Trace RKNN model execution with strace to capture ioctl calls."""
    model_name = os.path.basename(model_path).replace('.rknn', '')

    print(f"Tracing {model_name}...")

    # Run with strace to capture ioctl calls
    result = subprocess.run([
        'strace', '-e', 'ioctl',
        '-s', '4096',  # Buffer size
        '-o', f'trace_{model_name}.strace',
        os.path.expanduser('~/code/00-rk3588-reverse-info/runtime_trace_models/capture/rknn_runner_core'),
        model_path, '1'
    ], capture_output=True, text=True, timeout=10)

    # Parse strace output for SUBMIT ioctls
    with open(f'trace_{model_name}.strace', 'r') as f:
        content = f.read()

    # Extract SUBMIT ioctl calls
    submit_pattern = r'ioctl\(\d+, (_RK|0x8030), .*?\)'
    submits = re.findall(submit_pattern, content)

    print(f"  Found {len(submits)} SUBMIT ioctls")

    # Extract task_struct and regcmd_addr from each submit
    for i, submit in enumerate(submits[:5]):  # First 5 submits
        # Look for regcmd_addr in the arguments
        addr_match = re.search(r'regcmd_addr.*?0x([0-9a-f]+)', submit)
        if addr_match:
            addr = addr_match.group(1)
            print(f"    Submit {i}: regcmd_addr=0x{addr}")

    # Also look for MEM_SYNC operations that might show buffer addresses
    mem_syncs = re.findall(r'RKNN_MEM_SYNC.*?DMA.*?0x([0-9a-f]+)', content)
    if mem_syncs:
        print(f"  Found {len(mem_syncs)} MEM_SYNC operations")

    return submits


if __name__ == '__main__':
    import sys
    from pathlib import Path

    # Test with N=8193 model
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sweep_models', 'matmul_M1_K64_N8193_n8193_two_tiles.rknn')

    if Path(model_path).exists():
        trace_with_strace(model_path)
    else:
        print(f"Model not found: {model_path}")
