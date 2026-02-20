#!/usr/bin/env python3
"""Tests for PC chaining and M/N tiling."""

import pytest
import numpy as np

from npu.backend import (
    AbstractMatmulTask,
    patch_pc_chain,
    compute_m_tile,
    compute_n_tile,
    TilingPass,
    TilingConfig,
    NpuGraph,
    TensorHandle,
    RegCmdGenerator,
)


class TestPCTiling:
    """Tests for PC chaining and tiling functionality."""

    def test_patch_pc_chain(self):
        """Test PC chaining primitive."""
        # Create a mock RegCmd array (112 commands for matmul)
        ops = np.zeros(112, dtype=np.uint64)

        # Apply PC chaining
        next_dma_addr = 0x10001000
        patch_pc_chain(ops, next_dma_addr)

        # Check ops[108] has the correct address
        val = int(ops[108])  # Convert numpy uint64 to Python int
        op = (val >> 48) & 0xFFFF
        value = (val >> 16) & 0xFFFFFFFF
        reg = val & 0xFFFF

        assert op == 0x0101  # OP_REG_PC
        assert reg == 0x0010  # PC_BASE_ADDRESS
        assert value == (next_dma_addr & 0xFFFFFFFF)

        # Check ops[109] has the correct amount
        val = int(ops[109])  # Convert numpy uint64 to Python int
        op = (val >> 48) & 0xFFFF
        value = (val >> 16) & 0xFFFFFFFF
        reg = val & 0xFFFF

        assert op == 0x0101  # OP_REG_PC
        assert reg == 0x0014  # PC_REGISTER_AMOUNTS
        assert value == 55  # (112 // 2 - 1) = 55

    def test_compute_m_tile(self):
        """Test M tile size computation."""
        # K=64 should give a reasonable tile size
        m_tile = compute_m_tile(64, None)
        assert m_tile > 0
        assert m_tile % 4 == 0  # Must be multiple of 4
        print(f"K=64 -> M_tile={m_tile}")

        # Larger K should give smaller tile
        m_tile_large = compute_m_tile(512, None)
        assert m_tile_large < m_tile
        print(f"K=512 -> M_tile={m_tile_large}")

    def test_compute_n_tile(self):
        """Test N tile size computation."""
        # N <= 8192 should return N
        assert compute_n_tile(1024) == 1024
        assert compute_n_tile(8192) == 8192

        # N > 8192 should return 8192
        assert compute_n_tile(8193) == 8192
        assert compute_n_tile(16384) == 8192
        assert compute_n_tile(32768) == 8192

    def test_abstract_matmul_needs_tiling(self):
        """Test tiling detection on AbstractMatmulTask."""
        # Small matmul doesn't need tiling
        task = AbstractMatmulTask('small', M=4, K=64, N=256)
        assert task.needs_m_tiling == False
        assert task.needs_n_tiling == False

        # Large N needs N-tiling
        task = AbstractMatmulTask('large_n', M=1, K=64, N=10000)
        assert task.needs_n_tiling == True

        # Large M might need M-tiling (depends on K)
        task = AbstractMatmulTask('large_m', M=10000, K=64, N=256)
        # This depends on CBUF constraints
        print(f"M=10000, K=64 needs_m_tiling={task.needs_m_tiling}")

    def test_tiling_pass_n_tiling(self):
        """Test N-tiling pass."""
        graph = NpuGraph()
        task = AbstractMatmulTask('large', M=1, K=64, N=16384)
        graph.tasks.append(task)

        tiling_pass = TilingPass()
        tiled_graph = tiling_pass.run(graph)

        # Should split into 2 tiles
        assert len(tiled_graph.tasks) == 2

        # Check first tile
        t0 = tiled_graph.tasks[0]
        assert t0.M == 1
        assert t0.N == 8192
        assert t0.is_ntile == True
        assert t0.N_tile == 8192
        assert t0.n_offset == 0

        # Check second tile
        t1 = tiled_graph.tasks[1]
        assert t1.M == 1
        assert t1.N == 8192
        assert t1.is_ntile == True
        assert t1.N_tile == 8192
        assert t1.n_offset == 8192

    def test_tiling_pass_combined_mn_tiling(self):
        """Test combined M+N tiling pass."""
        # M=8, K=32, N=48 with forced tile sizes
        # Should create 2x3=6 tiles
        graph = NpuGraph()
        task = AbstractMatmulTask('huge', M=8, K=32, N=48)
        graph.tasks.append(task)

        # Force small tile sizes for testing
        config = TilingConfig(force_m_tile=4, force_n_tile=16)
        tiling_pass = TilingPass(config)
        tiled_graph = tiling_pass.run(graph)

        # Should split into 2x3=6 tiles
        assert len(tiled_graph.tasks) == 6

        # Check tiles are ordered correctly (M-major, N-minor)
        tiles = tiled_graph.tasks
        assert tiles[0].M == 4 and tiles[0].N == 16 and tiles[0].m_offset == 0 and tiles[0].n_offset == 0
        assert tiles[1].M == 4 and tiles[1].N == 16 and tiles[1].m_offset == 0 and tiles[1].n_offset == 16
        assert tiles[2].M == 4 and tiles[2].N == 16 and tiles[2].m_offset == 0 and tiles[2].n_offset == 32
        assert tiles[3].M == 4 and tiles[3].N == 16 and tiles[3].m_offset == 4 and tiles[3].n_offset == 0
        assert tiles[4].M == 4 and tiles[4].N == 16 and tiles[4].m_offset == 4 and tiles[4].n_offset == 16
        assert tiles[5].M == 4 and tiles[5].N == 16 and tiles[5].m_offset == 4 and tiles[5].n_offset == 32

    def test_regcmd_gen_with_tiling(self):
        """Test RegCmd generation for tiled tasks."""
        generator = RegCmdGenerator()

        # Create a tiled task
        task = AbstractMatmulTask(
            op_name="matmul_tile",
            M=4,
            K=64,
            N=8192,
            is_ntile=True,
            N_tile=8192,
            n_offset=0,
        )

        # Create tensor handles
        input_a = TensorHandle(name="A", shape=(4, 64), dtype="float16", size_bytes=2048)
        input_b = TensorHandle(name="B", shape=(64, 8192), dtype="float16", size_bytes=1048576)
        output_c = TensorHandle(name="C", shape=(4, 8192), dtype="float16", size_bytes=131072)

        # Set DMA addresses
        input_a.dma_addr = 0x10000000
        input_b.dma_addr = 0x10001000
        output_c.dma_addr = 0x11001000

        # Generate RegCmds
        hw_task = generator.generate_matmul(task, input_a, input_b, output_c)

        # Verify structure
        assert len(hw_task.regcmds) == 112
        assert hw_task.enable_mask == 0x000D

        # Note: The actual N value used in RegCmds should be the tile size (8192)
        # not the original N (which could be larger for N-tiled tasks)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
