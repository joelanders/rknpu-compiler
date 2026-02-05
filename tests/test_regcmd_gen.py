#!/usr/bin/env python3
"""Unit tests for RegCmd generation."""

import pytest

from npu.npu import (
    AbstractMatmulTask,
    AbstractElementwiseTask,
    TensorHandle,
    RegCmdGenerator,
    BlockType,
)


class TestRegCmdGenerator:
    """Tests for RegCmdGenerator class."""

    def test_matmul_basic(self):
        """Test basic matmul RegCmd generation."""
        generator = RegCmdGenerator()

        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=128,
            N=256,
            precision="float16",
        )

        input_a = TensorHandle(name="A", shape=(1, 128), dtype="float16", size_bytes=256)
        input_b = TensorHandle(name="B", shape=(128, 256), dtype="float16", size_bytes=65536)
        output_c = TensorHandle(name="C", shape=(1, 256), dtype="float16", size_bytes=512)

        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Verify task structure
        assert len(hw_task.regcmds) == 112  # 32 CNA + 80 DPU
        assert hw_task.enable_mask == 0x0001_0001
        assert hw_task.int_mask == 0x0001_0001

        # Verify CNA RegCmds (first 32)
        cna_regcmds = hw_task.regcmds[:32]
        assert all(cmd.block == BlockType.CNA for cmd in cna_regcmds)

        # Verify DPU RegCmds (next 80)
        dpu_regcmds = hw_task.regcmds[32:]
        assert all(cmd.block == BlockType.DPU for cmd in dpu_regcmds)

    def test_matmul_addresses(self):
        """Test that DMA addresses are set correctly."""
        generator = RegCmdGenerator(base_addr=0x20000000)

        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=64,
            N=128,
        )

        input_a = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        input_b = TensorHandle(name="B", shape=(64, 128), dtype="float16", size_bytes=16384)
        output_c = TensorHandle(name="C", shape=(1, 128), dtype="float16", size_bytes=256)

        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Check input A address (CNA offset 0x08)
        a_addr_reg = hw_task.regcmds[0]
        assert a_addr_reg.offset == 0x08
        assert a_addr_reg.value == 0x20000000

        # Check input B address (CNA offset 0x0C)
        b_addr_reg = hw_task.regcmds[1]
        assert b_addr_reg.offset == 0x0C
        assert b_addr_reg.value == 0x20000000 + 128  # After A

        # Check output C address (CNA offset 0x10)
        c_addr_reg = hw_task.regcmds[2]
        assert c_addr_reg.offset == 0x10
        assert c_addr_reg.value == 0x20000000 + 128 + 16384  # After A and B

    def test_matmul_dimensions(self):
        """Test that dimensions are encoded in RegCmds."""
        generator = RegCmdGenerator()

        task = AbstractMatmulTask(
            op_name="matmul1",
            M=32,
            K=128,
            N=256,
        )

        input_a = TensorHandle(name="A", shape=(32, 128), dtype="float16", size_bytes=8192)
        input_b = TensorHandle(name="B", shape=(128, 256), dtype="float16", size_bytes=65536)
        output_c = TensorHandle(name="C", shape=(32, 256), dtype="float16", size_bytes=16384)

        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Check M dimension (CNA offset 0x14)
        m_reg = hw_task.regcmds[3]
        assert m_reg.offset == 0x14
        assert m_reg.value == 32

        # Check K dimension (CNA offset 0x18)
        k_reg = hw_task.regcmds[4]
        assert k_reg.offset == 0x18
        assert k_reg.value == 128

        # Check N dimension (CNA offset 0x1C)
        n_reg = hw_task.regcmds[5]
        assert n_reg.offset == 0x1C
        assert n_reg.value == 256

    def test_matmul_relu(self):
        """Test ReLU activation is encoded."""
        generator = RegCmdGenerator()

        task = AbstractMatmulTask(
            op_name="matmul_relu",
            M=1,
            K=64,
            N=128,
            relu=True,
        )

        input_a = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        input_b = TensorHandle(name="B", shape=(64, 128), dtype="float16", size_bytes=16384)
        output_c = TensorHandle(name="C", shape=(1, 128), dtype="float16", size_bytes=256)

        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Check ReLU flag (CNA offset 0x28)
        relu_reg = hw_task.regcmds[8]
        assert relu_reg.offset == 0x28
        assert relu_reg.value == 0x01  # ReLU enabled

    def test_matmul_no_relu(self):
        """Test matmul without ReLU."""
        generator = RegCmdGenerator()

        task = AbstractMatmulTask(
            op_name="matmul1",
            M=1,
            K=64,
            N=128,
            relu=False,
        )

        input_a = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        input_b = TensorHandle(name="B", shape=(64, 128), dtype="float16", size_bytes=16384)
        output_c = TensorHandle(name="C", shape=(1, 128), dtype="float16", size_bytes=256)

        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Check ReLU flag (CNA offset 0x28)
        relu_reg = hw_task.regcmds[8]
        assert relu_reg.offset == 0x28
        assert relu_reg.value == 0x00  # ReLU disabled

    def test_matmul_tiling(self):
        """Test N-tiling support for large matrices."""
        generator = RegCmdGenerator()

        task = AbstractMatmulTask(
            op_name="matmul_large",
            M=1,
            K=128,
            N=32768,  # Large N dimension
            N_tile=16384,
            is_ntile=True,
            n_offset=0,
        )

        input_a = TensorHandle(name="A", shape=(1, 128), dtype="float16", size_bytes=256)
        input_b = TensorHandle(name="B", shape=(128, 32768), dtype="float16", size_bytes=8388608)
        output_c = TensorHandle(name="C", shape=(1, 32768), dtype="float16", size_bytes=65536)

        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Check N-tile size (CNA offset 0x2C)
        # Find regcmd with offset 0x2C
        n_tile_reg = next(cmd for cmd in hw_task.regcmds if cmd.offset == 0x2C)
        assert n_tile_reg.value == 16384

        # Check N-offset (CNA offset 0x30)
        n_offset_reg = next(cmd for cmd in hw_task.regcmds if cmd.offset == 0x30)
        assert n_offset_reg.value == 0

    def test_elementwise_unary(self):
        """Test elementwise unary operation."""
        generator = RegCmdGenerator()

        task = AbstractElementwiseTask(
            op_name="sigmoid1",
            op_type="Sigmoid",
            n_inputs=1,
            shape=(1, 128),
        )

        input_a = TensorHandle(name="A", shape=(1, 128), dtype="float16", size_bytes=256)
        output = TensorHandle(name="B", shape=(1, 128), dtype="float16", size_bytes=256)

        hw_task = generator.generate_elementwise(task, input_a, input_a, output)

        # Verify task structure
        assert len(hw_task.regcmds) == 73  # PPU expects 73 RegCmds
        assert hw_task.enable_mask == 0x0080_0000  # PPU enable

        # Verify all RegCmds are PPU
        assert all(cmd.block == BlockType.PPU for cmd in hw_task.regcmds)

        # Check operation type (PPU offset 0x0C)
        # For unary ops, operation type is at index 2
        op_type_reg = hw_task.regcmds[2]
        assert op_type_reg.offset == 0x0C
        assert op_type_reg.value == 0x10  # Sigmoid

    def test_elementwise_binary(self):
        """Test elementwise binary operation."""
        generator = RegCmdGenerator()

        task = AbstractElementwiseTask(
            op_name="add1",
            op_type="Add",
            n_inputs=2,
            shape=(1, 128),
        )

        input_a = TensorHandle(name="A", shape=(1, 128), dtype="float16", size_bytes=256)
        input_b = TensorHandle(name="B", shape=(1, 128), dtype="float16", size_bytes=256)
        output = TensorHandle(name="C", shape=(1, 128), dtype="float16", size_bytes=256)

        hw_task = generator.generate_elementwise(task, input_a, input_b, output)

        # Verify task structure
        assert len(hw_task.regcmds) == 73

        # Check first input address (PPU offset 0x00)
        a_addr_reg = hw_task.regcmds[0]
        assert a_addr_reg.offset == 0x00

        # Check second input address (PPU offset 0x04)
        b_addr_reg = hw_task.regcmds[1]
        assert b_addr_reg.offset == 0x04

        # Check operation type (PPU offset 0x0C)
        op_type_reg = hw_task.regcmds[3]
        assert op_type_reg.offset == 0x0C
        assert op_type_reg.value == 0x01  # Add

        # Check number of inputs (PPU offset 0x10)
        n_inputs_reg = hw_task.regcmds[4]
        assert n_inputs_reg.offset == 0x10
        assert n_inputs_reg.value == 2

    def test_elementwise_relu(self):
        """Test ReLU elementwise operation."""
        generator = RegCmdGenerator()

        task = AbstractElementwiseTask(
            op_name="relu1",
            op_type="ReLU",
            n_inputs=1,
            shape=(1, 64),
        )

        input_a = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        output = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)

        hw_task = generator.generate_elementwise(task, input_a, input_a, output)

        # Check operation type (PPU offset 0x0C)
        # For unary ops, operation type is at index 2
        op_type_reg = hw_task.regcmds[2]
        assert op_type_reg.value == 0x12  # ReLU

    def test_elementwise_tanh(self):
        """Test Tanh elementwise operation."""
        generator = RegCmdGenerator()

        task = AbstractElementwiseTask(
            op_name="tanh1",
            op_type="Tanh",
            n_inputs=1,
            shape=(1, 64),
        )

        input_a = TensorHandle(name="A", shape=(1, 64), dtype="float16", size_bytes=128)
        output = TensorHandle(name="B", shape=(1, 64), dtype="float16", size_bytes=128)

        hw_task = generator.generate_elementwise(task, input_a, input_a, output)

        # Check operation type (PPU offset 0x0C)
        # For unary ops, operation type is at index 2
        op_type_reg = hw_task.regcmds[2]
        assert op_type_reg.value == 0x11  # Tanh


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
