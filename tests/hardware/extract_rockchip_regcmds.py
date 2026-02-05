#!/usr/bin/env python3
"""Extract exact RegCmd sequences from Rockchip runtime traces.

This script:
1. Parses capture_tool trace data (manifest.json + tasks.c)
2. Extracts RegCmd sequences for specific operations
3. Outputs structured data for comparison with our compiler

Usage:
    python extract_rockchip_regcmds.py <capture_dir>
"""

import json
import struct
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


# Task format from NPU driver
TASK_FMT = '<8IQ'
TASK_SIZE = struct.calcsize(TASK_FMT)

# Block IDs (matching Rockchip's format)
BLOCKS = {
    0x0101: 'PC',
    0x0201: 'CNA',
    0x0801: 'CORE',
    0x1001: 'DPU',
    0x2001: 'DPU_RDMA',
    0x4001: 'PPU',
    0x8001: 'PPU_RDMA',
}


@dataclass
class Task:
    """NPU task structure."""
    idx: int
    flags: int
    op_idx: int
    enable_mask: int
    int_mask: int
    int_clear: int
    int_status: int
    regcfg_amount: int
    regcfg_offset: int
    regcmd_addr: int


@dataclass
class RegCmd:
    """Single register command."""
    block_id: int
    block_name: str
    reg_offset: int
    value: int

    def to_tuple(self) -> tuple:
        """Convert to tuple for comparison."""
        return (self.block_id, self.reg_offset, self.value)

    def __repr__(self) -> str:
        return f"RegCmd({self.block_name}: 0x{self.reg_offset:04x} = 0x{self.value:08x})"


@dataclass
class SubmitInfo:
    """Information about a SUBMIT operation."""
    submit_id: int
    task_start: int
    task_number: int
    flags: int
    core_mask: int
    tasks: List[Task] = field(default_factory=list)
    regcmds: List[RegCmd] = field(default_factory=list)


def parse_tasks(capture_dir: Path) -> List[Task]:
    """Parse task structures from capture buffer.

    Args:
        capture_dir: Path to capture directory

    Returns:
        List of Task objects
    """
    # Load manifest to find task buffer
    manifest_path = capture_dir / 'manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {capture_dir}")

    manifest = json.loads(manifest_path.read_text())

    # Find the task buffer (usually to_dev_000003.bin)
    buffer_dir = capture_dir / 'buffers'
    task_buffer = None
    for buf_file in buffer_dir.glob('to_dev_*.bin'):
        # Try to find one that looks like tasks (structured 8*I data)
        data = buf_file.read_bytes()
        if len(data) % TASK_SIZE == 0:
            # Check if it looks like task data
            n_tasks = len(data) // TASK_SIZE
            if n_tasks > 0 and n_tasks < 10000:  # Reasonable range
                task_buffer = buf_file
                break

    if task_buffer is None:
        raise FileNotFoundError("No valid task buffer found in buffers/")

    task_data = task_buffer.read_bytes()
    n_tasks = len(task_data) // TASK_SIZE

    tasks = []
    for ti in range(n_tasks):
        fields = struct.unpack_from(TASK_FMT, task_data, ti * TASK_SIZE)
        tasks.append(Task(
            idx=ti,
            flags=fields[0],
            op_idx=fields[1],
            enable_mask=fields[2],
            int_mask=fields[3],
            int_clear=fields[4],
            int_status=fields[5],
            regcfg_amount=fields[6],
            regcfg_offset=fields[7],
            regcmd_addr=fields[8] & 0xFFFFFFFF,
        ))

    return tasks


def parse_weight_data(capture_dir: Path) -> bytes:
    """Parse weight/RegCmd data from capture buffer.

    Args:
        capture_dir: Path to capture directory

    Returns:
        Weight data as bytes
    """
    buffer_dir = capture_dir / 'buffers'

    # Usually the largest buffer is the weight/RegCmd buffer
    weight_files = list(buffer_dir.glob('to_dev_*.bin'))
    if not weight_files:
        raise FileNotFoundError("No weight buffers found")

    # Sort by size and pick the largest
    weight_files.sort(key=lambda f: f.stat().st_size, reverse=True)
    return weight_files[0].read_bytes()


def decode_regcmds(task: Task, weight_data: bytes, dma_base: int) -> List[RegCmd]:
    """Decode RegCmds from a task.

    Args:
        task: Task object
        weight_data: Weight/RegCmd buffer data
        dma_base: Base DMA address for offset calculation

    Returns:
        List of RegCmd objects
    """
    regcmds = []

    # Calculate offset in weight buffer
    offset = (task.regcmd_addr - dma_base) & 0xFFFFFFFF

    # Decode each RegCmd
    for i in range(task.regcfg_amount):
        off = offset + i * 8
        if off + 8 > len(weight_data):
            break

        cmd = struct.unpack_from('<Q', weight_data, off)[0]

        # Decode RegCmd format: [block_id(16bit) | value(32bit) | reg_offset(16bit)]
        block_id = (cmd >> 48) & 0xFFFF
        reg_offset = cmd & 0xFFFF
        value = (cmd >> 16) & 0xFFFFFFFF

        block_name = BLOCKS.get(block_id, f'UNKNOWN_0x{block_id:04x}')

        regcmds.append(RegCmd(
            block_id=block_id,
            block_name=block_name,
            reg_offset=reg_offset,
            value=value,
        ))

    return regcmds


def analyze_submits(capture_dir: Path) -> List[SubmitInfo]:
    """Analyze submit structure from capture.

    Args:
        capture_dir: Path to capture directory

    Returns:
        List of SubmitInfo objects
    """
    manifest_path = capture_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())

    # Parse all tasks
    tasks = parse_tasks(capture_dir)

    # Parse weight data
    weight_data = parse_weight_data(capture_dir)

    # Get DMA base address
    dma_base = None
    for mem in manifest.get('memory', []):
        if mem.get('handle') == 2:  # Usually handle 2 is the main weight buffer
            dma_base = mem['dma_addr'] & 0xFFFFFFFF
            break

    if dma_base is None and manifest.get('memory'):
        dma_base = manifest['memory'][0]['dma_addr'] & 0xFFFFFFFF

    # Extract submits
    submit_ops = [op for op in manifest['ops'] if op['op'] == 'SUBMIT']

    submits = []
    for submit_op in submit_ops:
        submit_id = submit_op['submit_id']
        task_start = submit_op['task_start']
        task_number = submit_op['task_number']
        flags = submit_op['flags']
        core_mask = submit_op['core_mask']

        # Get tasks for this submit
        submit_tasks = tasks[task_start:task_start + task_number]

        # Decode RegCmds for all tasks in this submit
        all_regcmds = []
        for task in submit_tasks:
            try:
                regcmds = decode_regcmds(task, weight_data, dma_base)
                all_regcmds.extend(regcmds)
            except Exception as e:
                print(f"Warning: Failed to decode task {task.idx}: {e}")

        submits.append(SubmitInfo(
            submit_id=submit_id,
            task_start=task_start,
            task_number=task_number,
            flags=flags,
            core_mask=core_mask,
            tasks=submit_tasks,
            regcmds=all_regcmds,
        ))

    return submits


def print_summary(submits: List[SubmitInfo]):
    """Print summary of submit analysis.

    Args:
        submits: List of SubmitInfo objects
    """
    print("=" * 70)
    print("ROCKCHIP NPU TRACE ANALYSIS")
    print("=" * 70)

    for i, submit in enumerate(submits):
        print(f"\nSUBMIT #{submit.submit_id}")
        print(f"  Tasks: {submit.task_number} (indices {submit.task_start}-{submit.task_start + submit.task_number - 1})")
        print(f"  Flags: 0x{submit.flags:x}, Core mask: 0x{submit.core_mask:x}")
        print(f"  Total RegCmds: {len(submit.regcmds)}")

        # Count by block type
        block_counts = {}
        for regcmd in submit.regcmds:
            block_counts[regcmd.block_name] = block_counts.get(regcmd.block_name, 0) + 1

        print(f"  RegCmds by block:")
        for block, count in sorted(block_counts.items()):
            print(f"    {block}: {count}")

    print("\n" + "=" * 70)


def export_regcmds(submit: SubmitInfo, output_file: str):
    """Export RegCmds to JSON for comparison.

    Args:
        submit: SubmitInfo object
        output_file: Output JSON file path
    """
    regcmd_data = [{
        'block_id': r.block_id,
        'block_name': r.block_name,
        'reg_offset': r.reg_offset,
        'value': r.value,
    } for r in submit.regcmds]

    with open(output_file, 'w') as f:
        json.dump(regcmd_data, f, indent=2)

    print(f"Exported {len(regcmd_data)} RegCmds to {output_file}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_rockchip_regcmds.py <capture_dir> [submit_id]")
        print()
        print("Examples:")
        print("  python extract_rockchip_regcmds.py ~/code/smolvlm_rk3588_full_npu_native/capture_tool/captures/mlp_block")
        print("  python extract_rockchip_regcmds.py ~/code/smolvlm_rk3588_full_npu_native/capture_tool/captures/mlp_block 0")
        sys.exit(1)

    capture_dir = Path(sys.argv[1])

    if not capture_dir.exists():
        print(f"Error: {capture_dir} does not exist")
        sys.exit(1)

    # Analyze submits
    submits = analyze_submits(capture_dir)

    # Print summary
    print_summary(submits)

    # If submit_id specified, export detailed RegCmds
    if len(sys.argv) >= 3:
        submit_id = int(sys.argv[2])
        submit = next((s for s in submits if s.submit_id == submit_id), None)

        if submit is None:
            print(f"Error: Submit #{submit_id} not found")
            sys.exit(1)

        output_file = capture_dir / f'regcmds_submit{submit_id}.json'
        export_regcmds(submit, output_file)

        # Print first 50 RegCmds for inspection
        print(f"\nFirst 50 RegCmds from SUBMIT #{submit_id}:")
        for i, regcmd in enumerate(submit.regcmds[:50]):
            print(f"  {i:3d}: {regcmd}")


if __name__ == '__main__':
    main()
