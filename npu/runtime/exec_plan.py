# SPDX-License-Identifier: GPL-3.0-or-later
"""Execution plan: concrete Tasks with DMA addresses resolved."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from ..hardware import Task
    from ..backend.handles import TensorHandle


@dataclass
class TensorInfo:
    """Information about a tensor in the execution plan.

    Attributes:
        name: Tensor name
        shape: Tensor shape (e.g., [H, C] for elementwise)
        dtype: Data type ('float16', 'float32', etc.)
        dma_addr: DMA address (from allocator)
        size_bytes: Total size in bytes
        is_input: Whether this is an input tensor
        is_output: Whether this is an output tensor
    """
    name: str
    shape: tuple[int, ...]
    dtype: str
    dma_addr: int
    size_bytes: int
    is_input: bool = False
    is_output: bool = False


@dataclass
class ExecPlan:
    """Concrete execution plan with all DMA addresses resolved.

    An ExecPlan contains a list of hardware Tasks with RegCmds that have
    concrete DMA addresses patched in. It's ready to be executed by the
    NPU driver.

    Attributes:
        tasks: List of hardware Tasks in execution order
        regcmd_buffer: Packed RegCmd buffer for DMA upload
        total_regcmds: Total number of RegCmds across all tasks
        base_addr: Base DMA address for allocations
        metadata: Execution metadata (task names, dependencies, etc.)
        inputs: List of TensorInfo for input tensors
        outputs: List of TensorInfo for output tensors
        tensors: Dict mapping tensor name to TensorInfo
    """
    tasks: list['Task'] = field(default_factory=list)
    regcmd_buffer: bytes = b''
    total_regcmds: int = 0
    base_addr: int = 0xDEAD0000
    metadata: dict = field(default_factory=dict)
    inputs: list[TensorInfo] = field(default_factory=list)
    outputs: list[TensorInfo] = field(default_factory=list)
    tensors: dict[str, TensorInfo] = field(default_factory=dict)

    def add_task(self, task: 'Task', name: str = '', metadata: dict | None = None) -> None:
        """Add a task to the execution plan.

        Args:
            task: Hardware Task to add
            name: Optional task name for debugging
            metadata: Optional task metadata (e.g., tiling information)
        """
        self.tasks.append(task)
        self.total_regcmds += len(task.regcmds)

        task_idx = len(self.tasks) - 1
        if name:
            if metadata:
                # Merge name and metadata
                task_meta = {'name': name, **metadata}
                self.metadata[f'task_{task_idx}'] = task_meta
            else:
                self.metadata[f'task_{task_idx}'] = name
        elif metadata:
            self.metadata[f'task_{task_idx}'] = metadata

    def _add_tensor(self, tensor_handle, is_input=False, is_output=False) -> None:
        """Add tensor metadata to the execution plan.

        Args:
            tensor_handle: TensorHandle with allocation info
            is_input: Whether this is an input tensor
            is_output: Whether this is an output tensor
        """
        if tensor_handle.dma_addr is None:
            raise ValueError(f"Tensor {tensor_handle.name} not allocated (no DMA address)")

        info = TensorInfo(
            name=tensor_handle.name,
            shape=tensor_handle.shape,
            dtype=tensor_handle.dtype,
            dma_addr=tensor_handle.dma_addr,
            size_bytes=tensor_handle.size_bytes,
            is_input=is_input,
            is_output=is_output,
        )

        self.tensors[tensor_handle.name] = info

        if is_input:
            self.inputs.append(info)
        if is_output:
            self.outputs.append(info)

    def pack_regcmds(self) -> None:
        """Pack all RegCmds into a buffer for DMA upload.

        Creates a flat buffer of 64-bit RegCmd values that can be
        directly uploaded to the NPU's register command DMA buffer.
        """
        from ..hardware import pack_regcmds

        all_regcmds = []
        for task in self.tasks:
            all_regcmds.extend(task.regcmds)

        self.regcmd_buffer = pack_regcmds(all_regcmds)

    def get_task_info(self, index: int) -> dict:
        """Get metadata for a task by index.

        Args:
            index: Task index

        Returns:
            Dictionary with task metadata
        """
        if index < 0 or index >= len(self.tasks):
            raise IndexError(f"Task index {index} out of range [0, {len(self.tasks)})")

        info = {
            'index': index,
            'num_regcmds': len(self.tasks[index].regcmds),
            'enable_mask': self.tasks[index].enable_mask,
            'int_mask': self.tasks[index].int_mask,
        }

        # Add name if available
        task_key = f'task_{index}'
        if task_key in self.metadata:
            info['name'] = self.metadata[task_key]

        return info

    def __repr__(self) -> str:
        """String representation."""
        return (f"ExecPlan(tasks={len(self.tasks)}, "
                f"regcmds={self.total_regcmds}, "
                f"buffer_size={len(self.regcmd_buffer)}B)")


def apply_pc_chaining(plan: ExecPlan, regcmd_array, regcmd_buf_dma: int) -> None:
    """Patch PC tails to chain consecutive tasks in a multi-task plan.

    For each consecutive pair of tasks, patches the current task's PC tail
    so the NPU automatically fetches the next task's regcmds.

    Parameters
    ----------
    plan : ExecPlan
        Execution plan with tasks and metadata (regcmd_offset per task).
    regcmd_array : numpy uint64 array
        Mutable regcmd buffer (already DMA-patched).
    regcmd_buf_dma : int
        DMA base address of the regcmd buffer.
    """
    from ..backend.pc_chaining import (patch_pc_chain, patch_pc_chain_mode6,
                                      patch_pc_chain_task1, patch_pc_chain_ppu,
                                      patch_pc_chain_ew)
    from ..backend.regcmd_gen import _REGCMD_COUNT_TASK1
    from ..hardware import (TASK_ENABLE_MASK_MODE6, TASK_PPU_ENABLE_MASK,
                            TASK_EW_ENABLE_MASK)

    num_tasks = len(plan.tasks)
    for i in range(num_tasks - 1):
        meta_i = plan.metadata.get(f'task_{i}', {})
        meta_next = plan.metadata.get(f'task_{i+1}', {})
        offset_i = meta_i.get('regcmd_offset', 0) if isinstance(meta_i, dict) else 0
        offset_next = meta_next.get('regcmd_offset', 0) if isinstance(meta_next, dict) else 0

        n_cmds_i = len(plan.tasks[i].regcmds)
        task_ops = regcmd_array[offset_i:offset_i + n_cmds_i]

        next_dma = regcmd_buf_dma + offset_next * 8
        next_n_cmds = len(plan.tasks[i + 1].regcmds)

        task = plan.tasks[i]
        if task.enable_mask == TASK_PPU_ENABLE_MASK:
            patch_pc_chain_ppu(task_ops, next_dma, next_n_cmds)
        elif task.enable_mask == TASK_EW_ENABLE_MASK:
            patch_pc_chain_ew(task_ops, next_dma, next_n_cmds)
        elif task.enable_mask == TASK_ENABLE_MASK_MODE6:
            if n_cmds_i == _REGCMD_COUNT_TASK1:
                patch_pc_chain_task1(task_ops, next_dma, next_n_cmds)
            else:
                patch_pc_chain_mode6(task_ops, next_dma, next_n_cmds)
        else:
            patch_pc_chain(task_ops, next_dma, next_n_cmds)


@dataclass
class ExecPlanBuilder:
    """Builds an ExecPlan from an NpuGraph with allocated TensorHandles.

    The ExecPlanBuilder takes an NpuGraph with AbstractTasks and TensorHandles
    (which have DMA addresses assigned by the Allocator) and generates a
    concrete ExecPlan with hardware Tasks.

    Attributes:
        base_addr: Base DMA address (should match Allocator's base_addr)
    """
    base_addr: int = 0xDEAD0000

    def build(self, npu_graph, regcmd_generator) -> ExecPlan:
        """Build an ExecPlan from an NpuGraph.

        Args:
            npu_graph: NpuGraph with allocated TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            ExecPlan ready for execution
        """
        from ..backend.abstract import (AbstractMatmulTask, AbstractElementwiseTask,
                                     AbstractConv2DTask, AbstractMaxPoolTask,
                                     AbstractSigmoidTask, AbstractRsqrtTask,
                                     AbstractCpuTask, AbstractSoftmaxTask)

        plan = ExecPlan(base_addr=self.base_addr)

        # All matmul outputs are FP16 (output_fp16=True is the default).
        # Collect weight tensor names.
        weight_tensors = set()
        conv2d_tasks = set()  # track which task indices are conv2d
        for task_idx, abstract_task in enumerate(npu_graph.tasks):
            if isinstance(abstract_task, AbstractMatmulTask):
                # Second input is always the weight tensor
                if len(abstract_task.inputs) >= 2:
                    weight_tensors.add(abstract_task.inputs[1].name)
            elif isinstance(abstract_task, AbstractConv2DTask):
                # Conv2d weight tensor is the second input
                if len(abstract_task.inputs) >= 2:
                    weight_tensors.add(abstract_task.inputs[1].name)
                # Bias tensor is also a weight (pre-packed, not runtime input)
                if abstract_task.has_bias and len(abstract_task.inputs) >= 3:
                    weight_tensors.add(abstract_task.inputs[2].name)
                conv2d_tasks.add(task_idx)
        plan.metadata['weight_tensors'] = weight_tensors

        # Build matmul weight precision map: weight_name → precision string
        matmul_weight_precision = {}
        for task in npu_graph.tasks:
            if isinstance(task, AbstractMatmulTask) and len(task.inputs) >= 2:
                matmul_weight_precision[task.inputs[1].name] = task.precision
        plan.metadata['matmul_weight_precision'] = matmul_weight_precision

        # Store conv2d metadata for scatter/gather
        conv2d_meta = {}
        conv2d_weight_meta = {}  # weight_name → (C, kH, kW, N, mode, is_depthwise)
        conv2d_input_meta = {}   # input_name → (C, H, W, C_aligned)
        conv2d_output_meta = {}  # output_name → (N, H_out, W_out, N_aligned, M_padded, mode)
        conv2d_bias_meta = {}    # bias_name → (N, N_aligned)
        for task_idx, abstract_task in enumerate(npu_graph.tasks):
            if isinstance(abstract_task, AbstractConv2DTask):
                t = abstract_task
                if len(t.inputs) >= 2:
                    conv2d_weight_meta[t.inputs[1].name] = (t.C, t.kH, t.kW, t.N, t.mode, t.is_depthwise, t.conv_mode)
                if len(t.inputs) >= 1:
                    conv2d_input_meta[t.inputs[0].name] = (t.C, t.H, t.W, t.C_aligned)
                if t.outputs:
                    conv2d_output_meta[t.outputs[0].name] = (
                        t.N, t.H_out, t.W_out, t.N_aligned, t.M_padded, t.mode)
                if t.has_bias and len(t.inputs) >= 3:
                    conv2d_bias_meta[t.inputs[2].name] = (t.N, t.N_aligned)
        plan.metadata['conv2d_weight_meta'] = conv2d_weight_meta
        plan.metadata['conv2d_input_meta'] = conv2d_input_meta
        plan.metadata['conv2d_output_meta'] = conv2d_output_meta
        plan.metadata['conv2d_bias_meta'] = conv2d_bias_meta

        # MaxPool metadata for scatter/gather
        pool_input_meta = {}   # input_name → (C, H, W, C_aligned)
        pool_output_meta = {}  # output_name → (C, H_out, W_out, C_aligned)
        for task_idx, abstract_task in enumerate(npu_graph.tasks):
            if isinstance(abstract_task, AbstractMaxPoolTask):
                t = abstract_task
                if len(t.inputs) >= 1:
                    pool_input_meta[t.inputs[0].name] = (t.C, t.H, t.W, t.C_aligned)
                if t.outputs:
                    pool_output_meta[t.outputs[0].name] = (
                        t.C, t.H_out, t.W_out, t.C_aligned)
        plan.metadata['pool_input_meta'] = pool_input_meta
        plan.metadata['pool_output_meta'] = pool_output_meta

        # Sigmoid output metadata for scatter/gather
        sigmoid_output_meta = {}  # output_name → (C, H, W, C_aligned, M_padded)
        for task_idx, abstract_task in enumerate(npu_graph.tasks):
            if isinstance(abstract_task, AbstractSigmoidTask):
                t = abstract_task
                if t.outputs:
                    sigmoid_output_meta[t.outputs[0].name] = (
                        t.C, t.H, t.W, t.C_aligned, t.M_padded)
        plan.metadata['sigmoid_output_meta'] = sigmoid_output_meta

        # Rsqrt output metadata for scatter/gather (same layout as sigmoid)
        rsqrt_output_meta = {}  # output_name → (C, H, W, C_aligned, M_padded)
        for task_idx, abstract_task in enumerate(npu_graph.tasks):
            if isinstance(abstract_task, AbstractRsqrtTask):
                t = abstract_task
                if t.outputs:
                    rsqrt_output_meta[t.outputs[0].name] = (
                        t.C, t.H, t.W, t.C_aligned, t.M_padded)
        plan.metadata['rsqrt_output_meta'] = rsqrt_output_meta

        # Residual metadata: same spatial FP16 layout as conv output.
        conv2d_residual_meta = {}  # residual_name → (N, H_out, W_out, N_aligned, M_padded)
        software_residual_map = {}  # output_name → residual_input_name (for graph-level inputs)
        for task_idx, abstract_task in enumerate(npu_graph.tasks):
            res_meta = getattr(abstract_task, 'conv_residual_meta', None)
            if res_meta is not None:
                res_name = abstract_task.inputs[1].name
                conv2d_residual_meta[res_name] = res_meta
                software_residual_map[abstract_task.outputs[0].name] = res_name
            elif isinstance(abstract_task, AbstractConv2DTask) and abstract_task.has_residual:
                t = abstract_task
                residual_idx = 3 if t.has_bias else 2
                if len(t.inputs) > residual_idx:
                    res_name = t.inputs[residual_idx].name
                    out_name = t.outputs[0].name
                    conv2d_residual_meta[res_name] = (
                        t.N, t.H_out, t.W_out, t.N_aligned, t.M_padded)
                    software_residual_map[out_name] = res_name
        plan.metadata['conv2d_residual_meta'] = conv2d_residual_meta
        plan.metadata['software_residual_map'] = software_residual_map

        # Register tensor metadata from graph inputs/outputs
        registered = set()
        for tensor_name in npu_graph.inputs:
            tensor_handle = npu_graph.tensors[tensor_name]
            plan._add_tensor(tensor_handle, is_input=True)
            registered.add(tensor_name)

        for tensor_name in npu_graph.outputs:
            tensor_handle = npu_graph.tensors[tensor_name]
            plan._add_tensor(tensor_handle, is_output=True)
            registered.add(tensor_name)

        # Register intermediate tensors (used by tasks but not graph I/O)
        for abstract_task in npu_graph.tasks:
            for handle in list(abstract_task.inputs) + list(abstract_task.outputs):
                if handle.name not in registered and handle.dma_addr is not None:
                    plan._add_tensor(handle, is_input=False, is_output=False)
                    registered.add(handle.name)

        # Track which output tensors come from matmul (FP32) vs elementwise (FP16)
        matmul_outputs = set()
        for abstract_task in npu_graph.tasks:
            if isinstance(abstract_task, AbstractMatmulTask):
                for out_handle in abstract_task.outputs:
                    matmul_outputs.add(out_handle.name)
        plan.metadata['matmul_outputs'] = matmul_outputs
        plan.metadata['conv2d_tasks'] = conv2d_tasks

        # Track CPU tasks for segmented execution
        cpu_tasks = {}  # task_index → AbstractCpuTask
        cpu_task_positions = {}  # task_index → HW task count at that point

        # Generate hardware tasks for each abstract task
        for task_index, abstract_task in enumerate(npu_graph.tasks):
            # CPU tasks skip HW regcmd generation
            if isinstance(abstract_task, AbstractCpuTask):
                cpu_tasks[task_index] = abstract_task
                cpu_task_positions[task_index] = len(plan.tasks)  # HW count so far
                continue

            hw_result = self._build_hw_task(abstract_task, npu_graph, regcmd_generator)

            # _build_hw_task may return a single Task or a list of Tasks
            # (e.g., 3-task split for Mode 6 conv)
            if isinstance(hw_result, list):
                hw_tasks = hw_result
            else:
                hw_tasks = [hw_result]

            # Get task name from metadata or use generic name
            task_name = getattr(abstract_task, 'op_name', f'task_{task_index}')

            for sub_idx, hw_task in enumerate(hw_tasks):
                # Extract tile metadata from AbstractTask
                task_metadata = {}
                if hasattr(abstract_task, 'is_ntile'):
                    task_metadata['is_ntile'] = abstract_task.is_ntile
                    task_metadata['n_offset'] = abstract_task.n_offset
                    task_metadata['n_tile'] = abstract_task.N_tile if abstract_task.N_tile else abstract_task.N
                if hasattr(abstract_task, 'is_mtile'):
                    task_metadata['is_mtile'] = abstract_task.is_mtile
                    task_metadata['m_offset'] = abstract_task.m_offset
                    task_metadata['m_tile'] = abstract_task.M_tile if abstract_task.M_tile else abstract_task.M

                # Track RegCmd offset for this task
                task_metadata['regcmd_offset'] = plan.total_regcmds

                # Name sub-tasks: task0, task0_pong, task0_ppu
                if len(hw_tasks) == 1:
                    name = task_name
                elif sub_idx == 0:
                    name = task_name
                elif sub_idx == 1:
                    name = f'{task_name}_pong'
                else:
                    name = f'{task_name}_ppu'

                plan.add_task(hw_task, name, task_metadata)

        # Store CPU task metadata for segmented execution
        plan.metadata['cpu_tasks'] = cpu_tasks
        plan.metadata['cpu_task_positions'] = cpu_task_positions

        # Pack RegCmds into buffer
        plan.pack_regcmds()

        return plan

    def _build_hw_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build a hardware Task from an AbstractTask.

        Args:
            abstract_task: AbstractTask to lower
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task
        """
        from ..backend.abstract import (AbstractMatmulTask, AbstractElementwiseTask,
                                     AbstractConv2DTask, AbstractMaxPoolTask,
                                     AbstractLutUploadTask, AbstractSigmoidTask,
                                     AbstractRsqrtTask, AbstractSoftmaxTask)

        if isinstance(abstract_task, AbstractMatmulTask):
            result = self._build_matmul_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractConv2DTask):
            result = self._build_conv2d_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractMaxPoolTask):
            result = self._build_maxpool_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractElementwiseTask):
            result = self._build_elementwise_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractLutUploadTask):
            result = self._build_lut_upload_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractSigmoidTask):
            result = self._build_sigmoid_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractRsqrtTask):
            result = self._build_rsqrt_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractSoftmaxTask):
            result = self._build_softmax_task(abstract_task, npu_graph, regcmd_generator)
        else:
            raise ValueError(f"Unsupported task type: {type(abstract_task)}")

        # Set core_mask on all returned tasks
        if isinstance(result, list):
            for t in result:
                t.core_mask = abstract_task.core_mask
        else:
            result.core_mask = abstract_task.core_mask
        return result

    def _build_matmul_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for matmul.

        Args:
            abstract_task: AbstractMatmulTask
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task for matmul
        """
        # Get input/output handles
        input_a = abstract_task.inputs[0]
        input_b = abstract_task.inputs[1]
        output_c = abstract_task.outputs[0]

        # Generate hardware task with RegCmds
        hw_task = regcmd_generator.generate_matmul(
            abstract_task,
            input_a,
            input_b,
            output_c,
        )

        return hw_task

    def _build_conv2d_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Tasks for conv2d (Mode 0 or Mode 6).

        For Mode 6 (130-regcmd) tasks, generates 3 tasks matching Rockchip's
        ping-pong pattern: Task 0 (full), Task 1 (delta/pong), PPU.
        For 112-regcmd tasks (no bias/residual), returns a single task.

        Args:
            abstract_task: AbstractConv2DTask
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task or list of 3 Tasks for conv2d
        """
        input_handle = abstract_task.inputs[0]
        weight_handle = abstract_task.inputs[1]
        output_handle = abstract_task.outputs[0]

        if abstract_task.mode == 0:
            # Mode 0: im2col + MAC (112-regcmd template, same as matmul)
            bias_handle = None
            if abstract_task.has_bias and len(abstract_task.inputs) >= 3:
                bias_handle = abstract_task.inputs[2]

            residual_handle = None
            residual_idx = 3 if abstract_task.has_bias else 2
            if abstract_task.has_residual and len(abstract_task.inputs) > residual_idx:
                residual_handle = abstract_task.inputs[residual_idx]

            task0 = regcmd_generator.generate_conv_mode0(
                abstract_task,
                input_handle,
                weight_handle,
                output_handle,
                bias_handle=bias_handle,
                residual_handle=residual_handle,
            )

            # 3-task ping-pong pipeline disabled: the N-split Task 1
            # leaves the DPU_RDMA surface counter in a non-zero state
            # which corrupts subsequent EW residual reads.  Single-task
            # mode processes all N channels in one pass — no surface
            # counter carry-over.

            has_res = abstract_task.has_residual and residual_handle is not None

            # Residual ops: append a PPU no-op after the single task to
            # drain the DPU EW pipeline state before the next task.
            if has_res:
                from ..backend.regcmd_gen import generate_ppu_task
                scratch_dma = weight_handle.dma_addr
                ppu_task = generate_ppu_task(scratch_dma)
                return [task0, ppu_task]

            return task0
        else:
            # Mode 6: legacy direct spatial (130-regcmd template)
            hw_task = regcmd_generator.generate_conv2d(
                abstract_task,
                input_handle,
                weight_handle,
                output_handle,
            )
            return hw_task

    def _build_elementwise_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for elementwise operation.

        Args:
            abstract_task: AbstractElementwiseTask
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task for elementwise
        """
        # Get input/output handles
        inputs = abstract_task.inputs
        output = abstract_task.outputs[0]

        # Generate hardware task with RegCmds
        # Elementwise has 2 inputs for binary ops
        if len(inputs) == 2:
            input_a, input_b = inputs[0], inputs[1]
        else:
            # Unary op - duplicate input for now (will be fixed by proper lowering)
            input_a = input_b = inputs[0]

        hw_task = regcmd_generator.generate_elementwise(
            abstract_task,
            input_a,
            input_b,
            output,
        )

        return hw_task

    def _build_maxpool_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for max pooling via PPU.

        Args:
            abstract_task: AbstractMaxPoolTask
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task for max pooling
        """
        input_handle = abstract_task.inputs[0]
        output_handle = abstract_task.outputs[0]

        hw_task = regcmd_generator.generate_maxpool(
            abstract_task,
            input_handle,
            output_handle,
        )

        return hw_task

    def _build_lut_upload_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for LUT upload."""
        # Use any allocated tensor as the dummy DMA address
        dummy_handle = None
        for h in npu_graph.tensors.values():
            if h.dma_addr is not None:
                dummy_handle = h
                break
        return regcmd_generator.generate_lut_upload(abstract_task, dummy_handle)

    def _build_sigmoid_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for sigmoid (LUT execute)."""
        input_handle = abstract_task.inputs[0]
        output_handle = abstract_task.outputs[0]
        return regcmd_generator.generate_sigmoid(
            abstract_task, input_handle, output_handle)

    def _build_rsqrt_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for rsqrt (LUT execute)."""
        input_handle = abstract_task.inputs[0]
        output_handle = abstract_task.outputs[0]
        return regcmd_generator.generate_rsqrt(
            abstract_task, input_handle, output_handle)

    def _build_softmax_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for softmax (prototype path)."""
        input_handle = abstract_task.inputs[0]
        output_handle = abstract_task.outputs[0]
        return regcmd_generator.generate_softmax_prototype(
            abstract_task, input_handle, output_handle)
