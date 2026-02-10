# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering pass: converts OpGraph to NpuGraph."""

from dataclasses import dataclass

from .context import LoweringContext
from npu.ir.graph import OpGraph
from npu.npu.graph import NpuGraph


@dataclass
class LoweringPass:
    """Lowers OpGraph to NpuGraph by converting Ops to AbstractTasks.

    This pass traverses the OpGraph in topological order and lowers each
    Op to an AbstractTask using Op.to_task(). It also converts Tensors to
    TensorHandles and connects tasks with their input/output handles.

    Attributes:
        default_precision: Default data type precision (default: FP16)
    """
    default_precision: str = "float16"

    def run(self, op_graph: OpGraph, config: dict | None = None) -> NpuGraph:
        """Lower OpGraph to NpuGraph.

        Args:
            op_graph: Input OpGraph to lower
            config: Optional compiler configuration

        Returns:
            NpuGraph with AbstractTasks
        """
        from npu.ir.fusion import FusionPass

        if config is None:
            config = {}

        # Run fusion pass before lowering
        FusionPass().run(op_graph)

        # Create empty NPU graph
        npu_graph = NpuGraph()

        # Create lowering context
        ctx = LoweringContext(
            npu_graph=npu_graph,
            config={"precision": config.get("precision", self.default_precision)},
        )

        # Lower ops in topological order
        sorted_ops = op_graph.topological_sort()

        for op in sorted_ops:
            # Lower each op to AbstractTask(s)
            tasks = op.to_task(ctx)

            # Handle both single tasks and lists of tasks
            if not isinstance(tasks, list):
                tasks = [tasks]

            # Connect TensorHandles and add each task to graph
            for task in tasks:
                # Tasks with _ir_inputs/_ir_outputs use per-task tensor connections
                # (e.g., bias EW tasks need different tensors than the compute task)
                if hasattr(task, '_ir_inputs'):
                    self._connect_tensor_handles_explicit(
                        task, task._ir_inputs, task._ir_outputs, ctx,
                    )
                else:
                    self._connect_tensor_handles(op, task, ctx)

                # Add task to graph
                ctx.add_task(task)

        # Mark graph inputs and outputs
        self._mark_inputs_outputs(op_graph, npu_graph, ctx)

        return npu_graph

    def _connect_tensor_handles_explicit(
        self,
        task,
        ir_inputs: list,
        ir_outputs: list,
        ctx: LoweringContext,
    ) -> None:
        """Connect specific IR tensors to a task's handles.

        Used when a task carries its own tensor lists (e.g., bias EW tasks).
        """
        from npu.npu.abstract import AbstractElementwiseTask, AbstractMatmulTask, AbstractConv2DTask

        for tensor in ir_inputs:
            handle = ctx.get_or_create_handle(tensor)
            task.inputs.append(handle)
        for tensor in ir_outputs:
            handle = ctx.get_or_create_handle(tensor)
            task.outputs.append(handle)

        if isinstance(task, AbstractElementwiseTask):
            task.fix_tensor_sizes()
        elif isinstance(task, AbstractMatmulTask):
            task.fix_tensor_sizes()
        elif isinstance(task, AbstractConv2DTask):
            task.fix_tensor_sizes()

    def _connect_tensor_handles(
        self,
        op,
        task,
        ctx: LoweringContext,
    ) -> None:
        """Connect TensorHandles to task inputs/outputs.

        Args:
            op: IR Op being lowered
            task: AbstractTask being created
            ctx: Lowering context
        """
        # Connect input handles
        for input_tensor in op.inputs:
            handle = ctx.get_or_create_handle(input_tensor)
            task.inputs.append(handle)

        # Connect output handles
        for output_tensor in op.outputs:
            handle = ctx.get_or_create_handle(output_tensor)
            task.outputs.append(handle)

        # Fix tensor sizes for NPU layout alignment
        from npu.npu.abstract import AbstractElementwiseTask, AbstractMatmulTask, AbstractConv2DTask
        if isinstance(task, AbstractElementwiseTask):
            task.fix_tensor_sizes()
        elif isinstance(task, AbstractMatmulTask):
            task.fix_tensor_sizes()
        elif isinstance(task, AbstractConv2DTask):
            task.fix_tensor_sizes()

    def _mark_inputs_outputs(
        self,
        op_graph: OpGraph,
        npu_graph: NpuGraph,
        ctx: LoweringContext,
    ) -> None:
        """Mark graph inputs and outputs in NPU graph.

        Args:
            op_graph: Input OpGraph
            npu_graph: Output NpuGraph
            ctx: Lowering context
        """
        # Mark inputs (tensors with no producer in OpGraph)
        input_names = []
        for tensor_name in op_graph.inputs:
            if tensor_name in ctx.tensor_map:
                input_names.append(tensor_name)

        if input_names:
            npu_graph.set_inputs(input_names)

        # Mark outputs (tensors with no consumers in OpGraph)
        output_names = []
        for tensor_name in op_graph.outputs:
            if tensor_name in ctx.tensor_map:
                output_names.append(tensor_name)

        if output_names:
            npu_graph.set_outputs(output_names)
