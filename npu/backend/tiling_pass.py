# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiling pass: split large matmuls into PC-chained tiles.

This pass analyzes AbstractMatmulTasks and splits them into multiple
tiled tasks when dimensions exceed hardware limits:
- N-tiling: N > 8192 (NPU_MAX_N_PER_SUBMIT)
- M-tiling: M > M_tile_size (CBUF capacity)

The tiled tasks are marked with is_mtile/is_ntile flags and will be
PC-chained during RegCmd generation.
"""

from dataclasses import dataclass
from typing import List

from .abstract import AbstractMatmulTask
from .graph import NpuGraph


@dataclass
class TilingConfig:
    """Configuration for tiling pass.

    Attributes:
        enable_m_tiling: Whether to enable M-tiling (batch/sequence dimension)
        enable_n_tiling: Whether to enable N-tiling (output channel dimension)
        force_m_tile: Force specific M tile size (for testing)
        force_n_tile: Force specific N tile size (for testing)
    """
    enable_m_tiling: bool = True
    enable_n_tiling: bool = True
    force_m_tile: int | None = None
    force_n_tile: int | None = None


class TilingPass:
    """Split large matmuls into PC-chained tiles.

    This pass transforms the NpuGraph by replacing large AbstractMatmulTasks
    with multiple smaller tiled tasks. The tasks are ordered such that they
    can be PC-chained during execution.

    Example:
        Original: M=12, K=64, N=48
        After M-tiling (M_tile=4): 3 tasks with M=4, K=64, N=48

        Original: M=4, K=64, N=16384
        After N-tiling (N_tile=8192): 2 tasks with M=4, K=64, N=8192
    """

    def __init__(self, config: TilingConfig | None = None):
        """Initialize tiling pass.

        Args:
            config: Tiling configuration (default: enable both M and N tiling)
        """
        self.config = config or TilingConfig()

    def run(self, graph: NpuGraph) -> NpuGraph:
        """Apply tiling pass to NpuGraph.

        Args:
            graph: Input NpuGraph

        Returns:
            NpuGraph with large matmuls split into tiled tasks
        """
        # Create new graph with tiled tasks
        tiled_graph = NpuGraph()
        tiled_graph.tensors = graph.tensors.copy()
        tiled_graph.inputs = graph.inputs.copy()
        tiled_graph.outputs = graph.outputs.copy()

        for task in graph.tasks:
            if isinstance(task, AbstractMatmulTask):
                # Check if task needs tiling
                if self._needs_tiling(task):
                    tiled_tasks = self._split_task(task)
                    tiled_graph.tasks.extend(tiled_tasks)
                else:
                    # No tiling needed, keep original task
                    tiled_graph.tasks.append(task)
            else:
                # Non-matmul tasks pass through unchanged
                tiled_graph.tasks.append(task)

        return tiled_graph

    def _needs_tiling(self, task: AbstractMatmulTask) -> bool:
        """Check if task needs tiling.

        Args:
            task: AbstractMatmulTask to check

        Returns:
            True if M or N dimension exceeds hardware limits or forced tile size
        """
        # Check M-tiling
        if self.config.enable_m_tiling:
            if self.config.force_m_tile:
                if task.M > self.config.force_m_tile:
                    return True
            elif task.needs_m_tiling:
                return True

        # Check N-tiling
        if self.config.enable_n_tiling:
            if self.config.force_n_tile:
                if task.N > self.config.force_n_tile:
                    return True
            elif task.needs_n_tiling:
                return True

        return False

    def _split_task(self, task: AbstractMatmulTask) -> List[AbstractMatmulTask]:
        """Split a matmul task into tiled tasks.

        Handles both M-tiling and N-tiling. For combined M+N tiling,
        generates a grid of tasks (m_tiles × n_tiles).

        Args:
            task: AbstractMatmulTask to split

        Returns:
            List of tiled AbstractMatmulTasks
        """
        # Determine tile sizes (forced tiles take priority)
        if self.config.force_m_tile:
            m_tile = self.config.force_m_tile
            # Forced tiles always trigger tiling
            needs_m_tiling = self.config.enable_m_tiling and task.M > m_tile
        else:
            m_tile = task.compute_m_tile_size()
            needs_m_tiling = self.config.enable_m_tiling and task.M > m_tile

        if self.config.force_n_tile:
            n_tile = self.config.force_n_tile
            # Forced tiles always trigger tiling
            needs_n_tiling = self.config.enable_n_tiling and task.N > n_tile
        else:
            from .regcmd_gen import compute_n_tile
            n_tile = compute_n_tile(task.N)
            needs_n_tiling = self.config.enable_n_tiling and task.N > n_tile

        # If no tiling needed, return original task
        if not needs_m_tiling and not needs_n_tiling:
            return [task]

        # Calculate number of tiles in each dimension
        m_tiles_needed = 1
        n_tiles_needed = 1

        if needs_m_tiling:
            m_tiles_needed = (task.M + m_tile - 1) // m_tile

        if needs_n_tiling:
            n_tiles_needed = (task.N + n_tile - 1) // n_tile

        # Generate tiled tasks
        tiled_tasks = []
        task_idx = 0

        for mt in range(m_tiles_needed):
            for nt in range(n_tiles_needed):
                # Calculate offsets
                m_offset = mt * m_tile
                n_offset = nt * n_tile

                # Calculate actual tile sizes (last tile may be smaller)
                m_actual = min(m_tile, task.M - m_offset)
                n_actual = min(n_tile, task.N - n_offset)

                # Create tiled task
                tiled_task = AbstractMatmulTask(
                    op_name=f"{task.op_name}_tile{task_idx}",
                    M=m_actual,
                    K=task.K,
                    N=n_actual,
                    precision=task.precision,
                    relu=task.relu,
                    M_tile=m_actual,
                    N_tile=n_actual,
                    is_mtile=(m_tiles_needed > 1),
                    is_ntile=(n_tiles_needed > 1),
                    m_offset=m_offset,
                    n_offset=n_offset,
                    allow_fuse=False,  # Tiled tasks cannot fuse
                    inputs=[],  # Will be connected by LoweringPass
                    outputs=[],
                )

                tiled_tasks.append(tiled_task)
                task_idx += 1

        return tiled_tasks
