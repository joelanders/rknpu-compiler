#!/usr/bin/env python3
"""Compare our compiler's RegCmds with Rockchip's exact RegCmds.

This script does byte-level comparison to find exact matches or discrepancies.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from npu.onnx import PatternMatcher
from npu.lowering import LoweringPass
from npu.backend import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from tests.sweeps.model_generator import create_matmul_onnx


def compile_simple_matmul(M=1, K=128, N=256):
    """Compile a simple matmul and extract RegCmds.

    Returns:
        List of (block_id, reg_offset, value) tuples
    """
    # Create model
    model = create_matmul_onnx(M=M, K=K, N=N)

    # Compile
    matcher = PatternMatcher()
    op_graph = matcher.match(model)

    lowering = LoweringPass()
    npu_graph = lowering.run(op_graph)

    allocator = Allocator()
    allocator.allocate(npu_graph)

    builder = ExecPlanBuilder()
    regcmd_gen = RegCmdGenerator()
    plan = builder.build(npu_graph, regcmd_gen)

    # Extract RegCmds as tuples for comparison
    our_regcmds = []
    for task in plan.tasks:
        for regcmd in task.regcmds:
            # RegCmd is a dataclass with block, value, offset fields
            # Convert to (block_id, reg_offset, value) tuple for comparison
            block_id = int(regcmd.block)
            reg_offset = regcmd.offset
            value = regcmd.value
            our_regcmds.append((block_id, reg_offset, value))

    return our_regcmds, plan


def load_rockchip_regcmds(json_file: str) -> List[Tuple[int, int, int]]:
    """Load Rockchip RegCmds from JSON export.

    Returns:
        List of (block_id, reg_offset, value) tuples
    """
    with open(json_file) as f:
        data = json.load(f)

    regcmds = []
    for item in data:
        regcmds.append((
            item['block_id'],
            item['reg_offset'],
            item['value'],
        ))

    return regcmds


def compare_regcmds(our_regcmds: List[Tuple], rockchip_regcmds: List[Tuple],
                    verbose=True) -> Dict:
    """Compare two RegCmd sequences.

    Returns:
        Dictionary with comparison statistics
    """
    # Convert to sets for easy comparison
    our_set = set(our_regcmds)
    rockchip_set = set(rockchip_regcmds)

    # Find differences
    only_ours = our_set - rockchip_set
    only_rockchip = rockchip_set - our_set
    common = our_set & rockchip_set

    stats = {
        'total_ours': len(our_regcmds),
        'total_rockchip': len(rockchip_regcmds),
        'common': len(common),
        'only_ours': len(only_ours),
        'only_rockchip': len(only_rockchip),
        'match_ratio': len(common) / max(len(rockchip_set), 1),
    }

    if verbose:
        print("=" * 70)
        print("REGCMD COMPARISON")
        print("=" * 70)
        print(f"Our compiler:     {stats['total_ours']} RegCmds")
        print(f"Rockchip:         {stats['total_rockchip']} RegCmds")
        print(f"Common:           {stats['common']} RegCmds")
        print(f"Only ours:        {stats['only_ours']} RegCmds")
        print(f"Only Rockchip:    {stats['only_rockchip']} RegCmds")
        print(f"Match ratio:      {stats['match_ratio']:.1%}")
        print("=" * 70)

        if stats['only_ours'] > 0 and stats['only_ours'] <= 20:
            print("\nRegCmds only in our compiler:")
            for i, regcmd in enumerate(sorted(list(only_ours))[:20]):
                print(f"  {i}: {regcmd}")

        if stats['only_rockchip'] > 0 and stats['only_rockchip'] <= 20:
            print("\nRegCmds only in Rockchip:")
            for i, regcmd in enumerate(sorted(list(only_rockchip))[:20]):
                print(f"  {i}: {regcmd}")

    return stats


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Compare RegCmds with Rockchip')
    parser.add_argument('--rockchip', type=str, help='Rockchip RegCmd JSON file')
    parser.add_argument('--M', type=int, default=1, help='M dimension')
    parser.add_argument('--K', type=int, default=128, help='K dimension')
    parser.add_argument('--N', type=int, default=256, help='N dimension')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')

    args = parser.parse_args()

    # Compile our model
    print(f"Compiling matmul M={args.M}, K={args.K}, N={args.N}...")
    our_regcmds, plan = compile_simple_matmul(args.M, args.K, args.N)

    # Load Rockchip RegCmds if provided
    if args.rockchip:
        rockchip_regcmds = load_rockchip_regcmds(args.rockchip)
        stats = compare_regcmds(our_regcmds, rockchip_regcmds, verbose=True)

        if stats['match_ratio'] >= 0.95:
            print("\n✓ Excellent match (>95%)")
        elif stats['match_ratio'] >= 0.80:
            print("\n⚠ Good match (>80%) but discrepancies exist")
        else:
            print("\n✗ Poor match (<80%) - significant differences")
    else:
        print(f"\nOur compiler generated {len(our_regcmds)} RegCmds")
        print("No Rockchip reference provided for comparison")
        print("\nFirst 20 RegCmds:")
        for i, regcmd in enumerate(our_regcmds[:20]):
            print(f"  {i}: {regcmd}")


if __name__ == '__main__':
    main()
