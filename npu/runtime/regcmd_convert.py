# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert our RegCmd format to Rockchip's hardware register format.

Our format: (block_id << 48) | (value << 16) | offset
Hardware format: [(reg_addr << 16) | flags, value] (8 bytes, 2 x u32)

The key insight: offset IS the register address! We just need to unpack
our 64-bit format and repack it into the hardware's 2x32-bit format.
"""

import struct
from npu.hardware import BlockType


def convert_regcmd_to_hw_format(regcmds_bytes: bytes) -> bytes:
    """Convert our RegCmd format to hardware register format.

    Args:
        regcmds_bytes: Our packed RegCmds (64-bit each)

    Returns:
        Hardware-format register commands (8 bytes each: reg_flags + value)
    """
    hw_cmds = []

    for i in range(0, len(regcmds_bytes), 8):
        # Unpack our 64-bit format
        raw = struct.unpack('<Q', regcmds_bytes[i:i+8])[0]

        block_id = (raw >> 48) & 0xFFFF
        value = (raw >> 16) & 0xFFFFFFFF
        offset = raw & 0xFFFF

        # Convert to hardware format
        # The offset IS the register address!
        reg_addr = offset
        flags = 0x0000  # Default flags

        # Pack as 2 x u32: (reg_addr << 16) | flags, value
        reg_flags = (reg_addr << 16) | flags
        hw_cmd = struct.pack('<II', reg_flags, value)
        hw_cmds.append(hw_cmd)

    return b''.join(hw_cmds)


def convert_hw_to_our_format(hw_bytes: bytes) -> bytes:
    """Convert hardware format back to our RegCmd format.

    Args:
        hw_bytes: Hardware format register commands (8 bytes each)

    Returns:
        Our packed RegCmds (64-bit each)
    """
    our_cmds = []

    for i in range(0, len(hw_bytes), 8):
        # Unpack hardware format
        reg_flags, value = struct.unpack('<II', hw_bytes[i:i+8])

        reg_addr = (reg_flags >> 16) & 0xFFFF
        flags = reg_flags & 0xFFFF

        # Convert back to our format
        # We need to infer block_id from register address ranges
        block_id = _infer_block_from_addr(reg_addr)

        # Pack as 64-bit: (block_id << 48) | (value << 16) | offset
        raw = (block_id << 48) | (value << 16) | reg_addr
        our_cmd = struct.pack('<Q', raw)
        our_cmds.append(our_cmd)

    return b''.join(our_cmds)


def _infer_block_from_addr(reg_addr: int) -> int:
    """Infer block_id from register address.

    Register address ranges:
    - 0x0000-0x001F: PC      -> 0x0101
    - 0x1000-0x11FF: CNA     -> 0x0201
    - 0x3000-0x303F: CORE    -> 0x0801
    - 0x4000-0x410F: DPU     -> 0x1001
    - 0x5000-0x506F: DPU_RDMA -> 0x2001
    - 0x6000-0x608F: PPU     -> 0x4001
    - 0x7000-0x703F: PPU_RDMA -> 0x8001
    """
    if reg_addr < 0x1000:
        return int(BlockType.PC)
    elif reg_addr < 0x3000:
        return int(BlockType.CNA)
    elif reg_addr < 0x4000:
        return int(BlockType.CORE)
    elif reg_addr < 0x5000:
        return int(BlockType.DPU)
    elif reg_addr < 0x6000:
        return int(BlockType.DPU_RDMA)
    elif reg_addr < 0x7000:
        return int(BlockType.PPU)
    else:
        return int(BlockType.PPU_RDMA)


def debug_compare_formats(our_regcmds: bytes, hw_regcmds: bytes):
    """Debug print to compare our format vs hardware format."""
    print("=" * 80)
    print("RegCmd Format Comparison")
    print("=" * 80)

    print("\nOur format (first 10 RegCmds):")
    for i in range(0, min(80, len(our_regcmds)), 8):
        raw = struct.unpack('<Q', our_regcmds[i:i+8])[0]
        block_id = (raw >> 48) & 0xFFFF
        value = (raw >> 16) & 0xFFFFFFFF
        offset = raw & 0xFFFF

        block_name = {
            0x0101: "PC",
            0x0201: "CNA",
            0x0801: "CORE",
            0x1001: "DPU",
            0x2001: "DPU_RDMA",
            0x4001: "PPU",
            0x8001: "PPU_RDMA",
        }.get(block_id, f"BLK_{block_id:04x}")

        print(f"  [{i//8:3d}] {block_name:10s} value=0x{value:08x} offset=0x{offset:04x}")

    print("\nHardware format (first 10 RegCmds):")
    for i in range(0, min(80, len(hw_regcmds)), 8):
        reg_flags, value = struct.unpack('<II', hw_regcmds[i:i+8])
        reg_addr = (reg_flags >> 16) & 0xFFFF
        flags = reg_flags & 0xFFFF

        print(f"  [{i//8:3d}] reg=0x{reg_addr:04x} value=0x{value:08x} flags=0x{flags:04x}")

    print("=" * 80)
