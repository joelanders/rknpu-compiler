# SPDX-License-Identifier: GPL-3.0-or-later
"""RegCmd generation: convert AbstractTasks to concrete Tasks with RegCmds.

This module contains the logic to generate Rockchip NPU register commands
for different operation types (matmul, elementwise, etc.).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .abstract import AbstractMatmulTask, AbstractElementwiseTask
from ..hardware import RegCmd, Task, BlockType, make_regcmd, pack_regcmds

if TYPE_CHECKING:
    from .handles import TensorHandle


@dataclass
class RegCmdGenerator:
    """Generates RegCmds for AbstractTasks.

    Takes AbstractTasks (with dimensions, shapes, etc.) and generates
    the specific register commands needed to program the NPU hardware.

    Attributes:
        base_addr: Base DMA address for buffer allocation
    """
    base_addr: int = 0x10000000  # Default base address (256MB)

    def generate_matmul(
        self,
        task: AbstractMatmulTask,
        input_a: 'TensorHandle',
        input_b: 'TensorHandle',
        output_c: 'TensorHandle',
    ) -> Task:
        """Generate RegCmds for matrix multiplication.

        Creates CNA and DPU tasks for matmul operation. The CNA handles
        the convolution/accumulation while DPU handles post-processing.

        Args:
            task: AbstractMatmulTask with dimensions (M, K, N)
            input_a: Left operand tensor (shape: [M, K])
            input_b: Right operand tensor (shape: [K, N])
            output_c: Output tensor (shape: [M, N])

        Returns:
            Task with RegCmds programmed
        """
        # Allocate buffer addresses (simple linear allocation)
        # In real implementation, this would come from Allocator
        a_addr = self.base_addr
        b_addr = a_addr + input_a.size_bytes
        c_addr = b_addr + input_b.size_bytes

        # Generate CNA RegCmds (32 RegCmds for CNA block)
        cna_regcmds = self._generate_cna_regcmds(
            task, a_addr, b_addr, c_addr
        )

        # Generate DPU RegCmds (80 RegCmds for DPU block)
        dpu_regcmds = self._generate_dpu_regcmds(
            task, c_addr
        )

        # Combine all RegCmds
        all_regcmds = cna_regcmds + dpu_regcmds

        # Create Task
        hw_task = Task(
            regcmds=all_regcmds,
            enable_mask=0x0001_0001,  # Enable CNA + DPU
            int_mask=0x0001_0001,     # Interrupt on completion
            int_clear=0x0001_0001,
        )

        return hw_task

    def _generate_cna_regcmds(
        self,
        task: AbstractMatmulTask,
        a_addr: int,
        b_addr: int,
        c_addr: int,
    ) -> list[RegCmd]:
        """Generate CNA (Convolutional Network Accelerator) RegCmds.

        The CNA handles the matrix multiplication operation.

        Args:
            task: AbstractMatmulTask
            a_addr: DMA address of input A
            b_addr: DMA address of input B
            c_addr: DMA address of output C

        Returns:
            List of CNA RegCmds (32 total)
        """
        regcmds = []

        # Feature data address (input A) - offset 0x08
        regcmds.append(make_regcmd(
            BlockType.CNA,
            a_addr & 0xFFFFFFFF,
            0x08,
        ))

        # Weight base address (input B) - offset 0x0C
        regcmds.append(make_regcmd(
            BlockType.CNA,
            b_addr & 0xFFFFFFFF,
            0x0C,
        ))

        # Output destination address - offset 0x10
        regcmds.append(make_regcmd(
            BlockType.CNA,
            c_addr & 0xFFFFFFFF,
            0x10,
        ))

        # Input dimensions (M, K, N)
        # These offsets are based on reverse-engineered format
        # Actual values may need adjustment based on hardware testing

        # Batch/sequence dimension (M) - offset 0x14
        regcmds.append(make_regcmd(BlockType.CNA, task.M, 0x14))

        # Inner dimension (K) - offset 0x18
        regcmds.append(make_regcmd(BlockType.CNA, task.K, 0x18))

        # Output dimension (N) - offset 0x1C
        regcmds.append(make_regcmd(BlockType.CNA, task.N, 0x1C))

        # Precision and operation mode
        # Offset 0x20: operation mode (matmul = 0x01)
        regcmds.append(make_regcmd(BlockType.CNA, 0x01, 0x20))

        # Offset 0x24: precision (FP16 = 0x01, INT8 = 0x02)
        precision_val = 0x01 if task.precision == "float16" else 0x02
        regcmds.append(make_regcmd(BlockType.CNA, precision_val, 0x24))

        # ReLU activation - offset 0x28
        relu_val = 0x01 if task.relu else 0x00
        regcmds.append(make_regcmd(BlockType.CNA, relu_val, 0x28))

        # Tiling support (if N > 16384)
        if task.is_tiled and task.N_tile:
            # N-tile size - offset 0x2C
            regcmds.append(make_regcmd(BlockType.CNA, task.N_tile, 0x2C))
            # N-offset - offset 0x30
            regcmds.append(make_regcmd(BlockType.CNA, task.n_offset, 0x30))

        # Fill remaining RegCmds with zeros (CNA expects 32 RegCmds total)
        while len(regcmds) < 32:
            regcmds.append(make_regcmd(BlockType.CNA, len(regcmds) * 4, 0))

        return regcmds

    def _generate_dpu_regcmds(
        self,
        task: AbstractMatmulTask,
        c_addr: int,
    ) -> list[RegCmd]:
        """Generate DPU (Data Processing Unit) RegCmds.

        The DPU handles post-processing operations like activation,
        normalization, and output formatting.

        Args:
            task: AbstractMatmulTask
            c_addr: DMA address of output C

        Returns:
            List of DPU RegCmds (80 total)
        """
        regcmds = []

        # Destination base address - offset 0x40
        regcmds.append(make_regcmd(
            BlockType.DPU,
            c_addr & 0xFFFFFFFF,
            0x40,
        ))

        # Output dimensions
        regcmds.append(make_regcmd(BlockType.DPU, task.M, 0x44))
        regcmds.append(make_regcmd(BlockType.DPU, task.N, 0x48))

        # Operation mode - offset 0x4C
        regcmds.append(make_regcmd(BlockType.DPU, 0x01, 0x4C))

        # Fill remaining RegCmds with zeros (DPU expects 80 RegCmds total)
        while len(regcmds) < 80:
            regcmds.append(make_regcmd(BlockType.DPU, 0x40 + len(regcmds) * 4, 0))

        return regcmds

    def generate_elementwise(
        self,
        task: AbstractElementwiseTask,
        inputs: list['TensorHandle'],
        output: 'TensorHandle',
    ) -> Task:
        """Generate RegCmds for elementwise operation.

        Creates PPU (Post Processing Unit) task for elementwise ops.

        Args:
            task: AbstractElementwiseTask
            inputs: Input tensor handles
            output: Output tensor handle

        Returns:
            Task with RegCmds programmed
        """
        # Allocate buffer addresses
        current_addr = self.base_addr
        input_addrs = []
        for inp in inputs:
            input_addrs.append(current_addr)
            current_addr += inp.size_bytes

        output_addr = current_addr

        # Generate PPU RegCmds (73 RegCmds for elementwise ops)
        ppu_regcmds = self._generate_ppu_regcmds(
            task, input_addrs, output_addr
        )

        # Create Task
        hw_task = Task(
            regcmds=ppu_regcmds,
            enable_mask=0x0080_0000,  # Enable PPU
            int_mask=0x0080_0000,
            int_clear=0x0080_0000,
        )

        return hw_task

    def _generate_ppu_regcmds(
        self,
        task: AbstractElementwiseTask,
        input_addrs: list[int],
        output_addr: int,
    ) -> list[RegCmd]:
        """Generate PPU (Post Processing Unit) RegCmds.

        The PPU handles elementwise operations.

        Args:
            task: AbstractElementwiseTask
            input_addrs: List of input DMA addresses
            output_addr: Output DMA address

        Returns:
            List of PPU RegCmds (73 total)
        """
        regcmds = []

        # Input addresses (up to 2 for binary ops)
        if len(input_addrs) > 0:
            regcmds.append(make_regcmd(BlockType.PPU, input_addrs[0], 0x00))
        if len(input_addrs) > 1:
            regcmds.append(make_regcmd(BlockType.PPU, input_addrs[1], 0x04))

        # Output address
        regcmds.append(make_regcmd(BlockType.PPU, output_addr, 0x08))

        # Operation type
        op_type_map = {
            "Add": 0x01,
            "Mul": 0x02,
            "Sub": 0x03,
            "Div": 0x04,
            "Sigmoid": 0x10,
            "Tanh": 0x11,
            "ReLU": 0x12,
        }
        op_type_val = op_type_map.get(task.op_type, 0x01)
        regcmds.append(make_regcmd(BlockType.PPU, op_type_val, 0x0C))

        # Number of inputs
        regcmds.append(make_regcmd(BlockType.PPU, task.n_inputs, 0x10))

        # Shape (for multi-dimensional elementwise)
        if len(task.shape) > 0:
            regcmds.append(make_regcmd(BlockType.PPU, task.shape[0], 0x14))
        if len(task.shape) > 1:
            regcmds.append(make_regcmd(BlockType.PPU, task.shape[1], 0x18))

        # Fill remaining RegCmds with zeros (PPU expects 73 RegCmds total)
        while len(regcmds) < 73:
            regcmds.append(make_regcmd(BlockType.PPU, len(regcmds) * 4, 0))

        return regcmds
