#!/usr/bin/env python3
"""Unit tests for npu.hardware module."""

import pytest
import struct

from npu.hardware import (
    BlockType,
    RegCmd,
    Task,
    make_regcmd,
    pack_regcmds,
    REGCMD_COUNT,
    TASK_ENABLE_MASK,
    CNA_FEATURE_DATA_ADDR,
    DPU_DST_BASE_ADD,
    PC_BASE_ADDRESS,
    PC_REGISTER_AMOUNTS,
)


class TestRegCmd:
    """Tests for RegCmd class."""

    def test_regcmd_creation(self):
        """Test creating a basic register command."""
        cmd = RegCmd(BlockType.CNA, 0x12345678, CNA_FEATURE_DATA_ADDR)
        assert cmd.block == BlockType.CNA
        assert cmd.value == 0x12345678
        assert cmd.offset == CNA_FEATURE_DATA_ADDR

    def test_regcmd_value_validation(self):
        """Test that value must be 32-bit."""
        with pytest.raises(ValueError, match="32-bit"):
            RegCmd(BlockType.CNA, 0x1FFFFFFFFF, 0x1000)  # 34 bits

    def test_regcmd_offset_validation(self):
        """Test that offset must be 16-bit."""
        with pytest.raises(ValueError, match="16-bit"):
            RegCmd(BlockType.CNA, 0x1234, 0x10000)  # 17 bits

    def test_to_u64_encoding(self):
        """Test RegCmd.to_u64() encoding format."""
        # Format: [block:16][value:32][offset:16]
        cmd = RegCmd(BlockType.PC, 0x70, PC_REGISTER_AMOUNTS)
        encoded = cmd.to_u64()

        # Upper 16 bits: block ID
        assert (encoded >> 48) == 0x0101

        # Middle 32 bits: value
        assert ((encoded >> 16) & 0xFFFFFFFF) == 0x70

        # Lower 16 bits: offset
        assert (encoded & 0xFFFF) == 0x0014

    def test_to_u64_specific_values(self):
        """Test known encoding from traces."""
        # PC command: set register amount to 112
        cmd = make_regcmd(BlockType.PC, 112, PC_REGISTER_AMOUNTS)
        encoded = cmd.to_u64()

        # Should be: [PC:16][value=112:32][offset=0x0014:16]
        assert encoded == 0x0101000000700014

    def test_patch_value(self):
        """Test RegCmd.patch_value() creates new command with different value."""
        cmd = RegCmd(BlockType.CNA, 0x1000, CNA_FEATURE_DATA_ADDR)
        patched = cmd.patch_value(0x2000)

        assert patched.block == cmd.block
        assert patched.offset == cmd.offset
        assert patched.value == 0x2000

    def test_patch_value_immutability(self):
        """Test that patching creates new RegCmd (frozen dataclass)."""
        cmd = RegCmd(BlockType.CNA, 0x1000, CNA_FEATURE_DATA_ADDR)
        patched = cmd.patch_value(0x2000)

        # Original should be unchanged
        assert cmd.value == 0x1000
        assert patched.value == 0x2000


class TestMakeRegcmd:
    """Tests for make_regcmd() helper."""

    def test_make_regcmd_with_enum(self):
        """Test make_regcmd with BlockType enum."""
        cmd = make_regcmd(BlockType.DPU, 0xf000, DPU_DST_BASE_ADD)
        assert isinstance(cmd, RegCmd)
        assert cmd.block == BlockType.DPU

    def test_make_regcmd_with_int(self):
        """Test make_regcmd with raw int block ID."""
        cmd = make_regcmd(0x1001, 0xf000, DPU_DST_BASE_ADD)
        assert isinstance(cmd, RegCmd)
        # When using int, it's stored as int, not BlockType enum
        assert cmd.block == 0x1001
        assert int(BlockType.DPU) == 0x1001  # Verify DPU block ID


class TestPackRegcmds:
    """Tests for pack_regcmds() function."""

    def test_pack_empty_list(self):
        """Test packing empty list returns empty bytes."""
        result = pack_regcmds([])
        assert result == b''

    def test_pack_single_regcmd(self):
        """Test packing single RegCmd."""
        cmd = RegCmd(BlockType.PC, 112, PC_REGISTER_AMOUNTS)
        result = pack_regcmds([cmd])

        # Should be 8 bytes (64-bit)
        assert len(result) == 8

        # Decode and verify
        decoded = struct.unpack('<Q', result)[0]
        assert decoded == 0x0101000000700014

    def test_pack_multiple_regcmds(self):
        """Test packing list of RegCmds."""
        cmds = [
            RegCmd(BlockType.PC, 112, PC_REGISTER_AMOUNTS),
            RegCmd(BlockType.CNA, 0xf000, CNA_FEATURE_DATA_ADDR),
        ]
        result = pack_regcmds(cmds)

        # Should be 16 bytes (2 × 64-bit)
        assert len(result) == 16

        # Verify first regcmd
        first = struct.unpack('<Q', result[0:8])[0]
        assert first == 0x0101000000700014

        # Verify second regcmd
        second = struct.unpack('<Q', result[8:16])[0]
        assert (second >> 48) == 0x0201  # CNA block


class TestTask:
    """Tests for Task class."""

    def test_task_creation(self):
        """Test creating a basic task."""
        task = Task(
            regcmds=[],
            enable_mask=TASK_ENABLE_MASK,
            int_mask=0x0300,
            int_clear=0x1FFFF,
        )
        assert task.regcmds == []
        assert task.enable_mask == TASK_ENABLE_MASK
        assert task.int_mask == 0x0300

    def test_task_op_type_matmul(self):
        """Test op_type inference for matmul task."""
        task = Task(
            regcmds=[],
            enable_mask=0x000D,  # PC + CNA + DPU
            int_mask=0x0300,
            int_clear=0x1FFFF,
        )
        assert task.op_type == "matmul"

    def test_task_op_type_elementwise(self):
        """Test op_type inference for elementwise task."""
        task = Task(
            regcmds=[],
            enable_mask=0x0018,  # DPU + DPU_RDMA
            int_mask=0x0300,
            int_clear=0x1FFFF,
        )
        assert task.op_type == "elementwise"

    def test_task_op_type_postproc(self):
        """Test op_type inference for postproc task."""
        task = Task(
            regcmds=[],
            enable_mask=0x0060,  # PPU + PPU_RDMA
            int_mask=0x0C00,
            int_clear=0x1FFFF,
        )
        assert task.op_type == "postproc"

    def test_task_op_type_unknown(self):
        """Test op_type inference for unknown enable_mask."""
        task = Task(
            regcmds=[],
            enable_mask=0xFFFF,  # Invalid
            int_mask=0x0300,
            int_clear=0x1FFFF,
        )
        assert task.op_type.startswith("unknown")

    def test_task_regcmd_count(self):
        """Test regcmd_count property."""
        task = Task(
            regcmds=[make_regcmd(BlockType.PC, 0, 0) for _ in range(REGCMD_COUNT)],
            enable_mask=TASK_ENABLE_MASK,
            int_mask=0x0300,
            int_clear=0x1FFFF,
        )
        assert task.regcmd_count == REGCMD_COUNT


class TestBlockType:
    """Tests for BlockType enum."""

    def test_block_type_values(self):
        """Test BlockType enum values match driver definitions."""
        assert BlockType.PC.value == 0x0101
        assert BlockType.CNA.value == 0x0201
        assert BlockType.CORE.value == 0x0801
        assert BlockType.DPU.value == 0x1001
        assert BlockType.DPU_RDMA.value == 0x2001
        assert BlockType.PPU.value == 0x4001
        assert BlockType.PPU_RDMA.value == 0x8001

    def test_block_type_to_int(self):
        """Test converting BlockType to int."""
        assert int(BlockType.PC) == 0x0101
        assert int(BlockType.CNA) == 0x0201


class TestConstants:
    """Tests for hardware constants."""

    def test_regcmd_count(self):
        """Test REGCMD_COUNT matches expected value."""
        assert REGCMD_COUNT == 112

    def test_task_enable_mask(self):
        """Test TASK_ENABLE_MASK includes PC, CNA, DPU."""
        # PC (0x0001) + CNA (0x0004) + DPU (0x0008) = 0x000D
        assert TASK_ENABLE_MASK == 0x000D

    def test_cna_feature_data_addr(self):
        """Test CNA_FEATURE_DATA_ADDR matches driver offset."""
        assert CNA_FEATURE_DATA_ADDR == 0x1070

    def test_dpu_dst_base_add(self):
        """Test DPU_DST_BASE_ADD matches driver offset."""
        assert DPU_DST_BASE_ADD == 0x4020


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
