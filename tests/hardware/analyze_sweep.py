#!/usr/bin/env python3
"""Trace N-tiling sweep and extract RegCmd DMA addresses."""

import subprocess
import os
import sys
import re
from pathlib import Path

def trace_model(model_path, output_dir):
    """Trace a single RKNN model and extract key information."""
    model_name = Path(model_path).stem

    # Setup environment
    os.environ['RKNN_TRACE'] = str(output_dir / f'trace_{model_name}.log')
    os.environ['RKNN_BUFFERS'] = str(output_dir / f'buffers_{model_name}')

    interceptor_lib = os.path.expanduser('~/code/00-rk3588-reverse-info/runtime_trace_models/capture/libintercept_rkllm.so')
    runner_binary = os.path.expanduser('~/code/00-rk3588-reverse-info/runtime_trace_models/capture/rknn_runner_core')

    print(f"Tracing {model_name}...")

    result = subprocess.run(
        [runner_binary, model_path, '1'],
        env={**os.environ, 'LD_PRELOAD': interceptor_lib},
        capture_output=True,
        text=True,
        timeout=10
    )

    # Check if trace was created
    trace_file = output_dir / f'trace_{model_name}.log'
    if trace_file.exists():
        with open(trace_file, 'r') as f:
            content = f.read()

        # Extract key information
        submits = re.findall(r'#\d+\s+======== SUBMIT #(\d+) ========', content)
        print(f"  ✓ Trace created: {len(content)} bytes, {len(submits)} SUBMITs")

        # Extract DMA addresses from MEM_SYNC operations
        dma_addrs = re.findall(r'dma=0x([0-9a-f]+)', content)

        # Extract MEM_CREATE operations
        mem_creates = re.findall(
            r'#\d+\s+MEM_CREATE -> handle=(\d+) obj=0x[0-9a-f]+ dma=0x([0-9a-f]+)',
            content
        )

        return {
            'name': model_name,
            'submits': len(submits),
            'dma_addrs': dma_addrs,
            'mem_creates': mem_creates,
            'trace_file': trace_file
        }
    else:
        print(f"  ✗ Trace file not created")
        return None


def extract_weight_info(model_path, trace_info):
    """Extract weight buffer DMA addresses from trace."""
    if not trace_info:
        return

    with open(trace_info['trace_file'], 'r') as f:
        content = f.read()

    # Find weight buffer operations
    # Look for MEM_CREATE followed by MEM_SYNC with large size (weights)
    lines = content.split('\n')

    print(f"\n  {trace_info['name']}:")
    print(f"    Submits: {trace_info['submits']}")

    # Extract MEM_CREATE entries
    mem_blocks = {}
    for line in lines:
        if 'MEM_CREATE ->' in line:
            match = re.search(r'handle=(\d+).*?dma=0x([0-9a-f]+).*?size=(\d+)', line)
            if match:
                handle, dma, size = match.groups()
                mem_blocks[int(handle)] = {'dma': dma, 'size': int(size)}

    print(f"    Memory blocks: {len(mem_blocks)}")
    for handle, info in sorted(mem_blocks.items()):
        size_kb = info['size'] / 1024
        print(f"      Handle {handle}: DMA=0x{info['dma']}, Size={info['size']} ({size_kb:.1f} KB)")

    # Look for RegCmd buffer operations
    regcmd_syncs = re.findall(
        r'memcpy to mmap: .*?\(handle=(\d+), dma=0x[0-9a-f]+.*?size=(\d+)',
        content
    )

    if regcmd_syncs:
        print(f"    RegCmd uploads: {len(regcmd_syncs)}")
        for i, match in enumerate(regcmd_syncs[:3]):  # First 3
            handle, size = match.groups()
            print(f"      Upload {i+1}: handle={handle}, size={size}")
            if int(size) == 1320:  # Likely task struct
                print(f"        → Task struct")
            elif int(size) > 1000 and int(size) < 2000:
                print(f"        → RegCmd buffer ({int(size)*8} bits = {int(size)//8} RegCmds)")

    return mem_blocks


def analyze_ntiling():
    """Analyze N-tiling behavior across the sweep."""
    sweep_dir = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sweep_models'))

    # Focus on N-tiling cases
    ntiling_models = [
        'matmul_M1_K64_N8192_n8192_max_single_tile.rknn',
        'matmul_M1_K64_N8193_n8193_two_tiles.rknn',
        'matmul_M1_K64_N16384_n16384_two_tiles_exact.rknn',
        'matmul_M1_K64_N16385_n16385_three_tiles.rknn',
    ]

    results = []
    for model_name in ntiling_models:
        model_path = sweep_dir / model_name
        if not model_path.exists():
            continue

        trace_info = trace_model(str(model_path), sweep_dir)
        if trace_info:
            info = extract_weight_info(model_path, trace_info)
            results.append(info)

    # Analysis
    print("\n" + "="*70)
    print("N-TILING ANALYSIS")
    print("="*70)

    for r in results:
        if r:
            n_match = re.search(r'N(\d+)', r['name'])
            if n_match:
                n = int(n_match.group(1))
                print(f"\nN={n}: {r['submits']} SUBMITs")

                # For N-tiling cases, check if submit count matches expected
                expected_submits = (n + 8191) // 8192
                if n > 8192:
                    print(f"  Expected: {expected_submits} tiles (N/8192 rounded up)")
                    print(f"  Actual: {r['submits']} SUBMITs")

                    if r['submits'] > 1:
                        print(f"  → Multi-tile execution confirmed!")
                    else:
                        print(f"  → Single submit (unexpected for N={n})")


if __name__ == '__main__':
    analyze_ntiling()
