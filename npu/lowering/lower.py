# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering pass: converts OpGraph to NpuGraph."""

from dataclasses import dataclass

from .context import LoweringContext
from .dispatch import lower_op
from npu.ir.graph import OpGraph
from npu.backend.graph import NpuGraph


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
        from npu.ir.ops import validate_precision
        from npu.ir.rope_decompose import RoPEDecompositionPass

        if config is None:
            config = {}

        # Reject an unencodable precision here rather than let it reach
        # regcmd_gen's `precision_map.get(..., PREC_FP16_CFG)` and be silently
        # reinterpreted as fp16.
        validate_precision(self.default_precision, "LoweringPass")
        if "precision" in config:
            validate_precision(config["precision"], "LoweringPass config")

        # Rewrite high-level RoPE op into primitive ops first.
        RoPEDecompositionPass().run(op_graph)

        # Run fusion pass before lowering
        FusionPass().run(op_graph)

        # Create empty NPU graph
        npu_graph = NpuGraph()

        # Create lowering context
        lowering_cfg = dict(config)
        lowering_cfg.setdefault("precision", self.default_precision)
        ctx = LoweringContext(
            npu_graph=npu_graph,
            config=lowering_cfg,
        )

        # Lower ops in topological order
        sorted_ops = op_graph.topological_sort()

        for op in sorted_ops:
            # Lower each op to AbstractTask(s)
            tasks = lower_op(op, ctx)

            # Handle both single tasks and lists of tasks
            if not isinstance(tasks, list):
                tasks = [tasks]

            # Zero-cost ops (e.g. ConcatOp) return empty task list.
            # We still need to create TensorHandles for connectivity.
            if len(tasks) == 0:
                self._handle_zero_cost_op(op, ctx)
                continue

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

        # Mark derived weight tensors as graph inputs so the allocator
        # protects them (their data is packed at compile time, not runtime).
        for name in npu_graph.derived_weights:
            if name in npu_graph.tensors:
                npu_graph.inputs.add(name)

        return npu_graph

    def _handle_zero_cost_op(self, op, ctx: LoweringContext) -> None:
        """Handle zero-cost ops like ConcatOp that generate no tasks.

        Creates TensorHandles for all tensors and sets up concat aliasing
        so that input tensors are aliases into the output buffer.
        """
        from npu.ir.ops import ConcatOp, TransposeOp, SliceOp, CastOp
        from npu.backend.alignment import align_up

        # Create handles for all tensors
        for tensor in op.inputs:
            ctx.get_or_create_handle(tensor)
        for tensor in op.outputs:
            ctx.get_or_create_handle(tensor)

        # For ConcatOp: set up DMA aliasing
        if isinstance(op, ConcatOp):
            output_handle = ctx.get_or_create_handle(op.output)

            # Compute total output size for proper allocation
            H, W = op.concat_inputs[0].shape[0], op.concat_inputs[0].shape[1]
            total_C = sum(t.shape[-1] for t in op.concat_inputs)
            C_al_total = align_up(total_C, 8)
            output_handle.size_bytes = C_al_total * H * W * 2

            # Set up aliasing: each input gets an offset into the output buffer
            channel_offset = 0
            for inp_tensor in op.concat_inputs:
                inp_handle = ctx.get_or_create_handle(inp_tensor)
                C_i = inp_tensor.shape[-1]
                C_i_al = align_up(C_i, 8)

                # Set alias: input_handle.dma_addr = output.dma_addr + channel_offset
                inp_handle.alias_parent = output_handle
                inp_handle.alias_offset = channel_offset
                # Update input handle size to match its slice of the output
                inp_handle.size_bytes = C_i_al * H * W * 2

                channel_offset += C_i_al * H * W * 2

        # For TransposeOp (NCHW→NHWC): output aliases input (same buffer)
        elif isinstance(op, TransposeOp):
            input_handle = ctx.get_or_create_handle(op.input)
            output_handle = ctx.get_or_create_handle(op.output)
            output_handle.alias_parent = input_handle
            output_handle.alias_offset = 0
            output_handle.size_bytes = input_handle.size_bytes

        # For CastOp (float -> float): output aliases input (same buffer).
        # lower_cast() only returns [] for casts between float types, which do
        # not change a single byte because every feature buffer is fp16 on the
        # wire regardless of the IR dtype label.
        elif isinstance(op, CastOp):
            input_handle = ctx.get_or_create_handle(op.input)
            output_handle = ctx.get_or_create_handle(op.output)
            output_handle.alias_parent = input_handle
            output_handle.alias_offset = 0
            output_handle.size_bytes = input_handle.size_bytes

        # For SliceOp (channel-axis): output aliases input at byte offset
        elif isinstance(op, SliceOp):
            input_handle = ctx.get_or_create_handle(op.input)
            output_handle = ctx.get_or_create_handle(op.output)

            H, W, C_in = op.input.shape
            start_c = op.starts[0]
            # Offset into [C/8, H, W, 8] tiled layout
            byte_offset = (start_c // 8) * H * W * 8 * 2
            C_out = op.output.shape[-1]

            output_handle.alias_parent = input_handle
            output_handle.alias_offset = byte_offset
            output_handle.size_bytes = align_up(C_out, 8) * H * W * 2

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
        for tensor in ir_inputs:
            handle = ctx.get_or_create_handle(tensor)
            task.inputs.append(handle)
        for tensor in ir_outputs:
            handle = ctx.get_or_create_handle(tensor)
            task.outputs.append(handle)

        if hasattr(task, 'fix_tensor_sizes'):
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
        if hasattr(task, 'fix_tensor_sizes'):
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
