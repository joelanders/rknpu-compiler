#!/usr/bin/env python3
"""Profile CPU overhead breakdown for SmolVLM MLP benchmark."""
import os, sys, time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

CODEBOOK = os.path.expanduser('~/code/smolvlm_rk3588_full_npu_native/00-codebook/blocks')
ONNX_PATH = os.path.join(CODEBOOK, 'mlp_block/model.onnx')

from npu.runtime.compiled import CompiledModel

# Load and compile (same as bench_smolvlm.py)
print("Loading and compiling...")
import onnx
from npu.onnx import PatternMatcher
model_onnx = onnx.load(ONNX_PATH)
matcher = PatternMatcher()
graph = matcher.match(model_onnx)
all_constants = {}
for tname in graph.tensors:
    tinfo = matcher.tensor_info.get(tname)
    if tinfo is not None and tinfo.is_constant and tinfo.value is not None:
        all_constants[tname] = tinfo.value
model = CompiledModel(graph, weights=all_constants, trace=False)
print(f"  {model._num_tasks} HW tasks, {len(model._submit_groups)} submit groups")

np.random.seed(42)
test_input = np.random.randn(1024, 768).astype(np.float16)

# Warmup
for _ in range(5):
    model(input=test_input) if 'input' in model._activation_names else model(**{'in': test_input})

# Get the correct input name
input_name = list(model._activation_names)[0]
print(f"Input name: {input_name}")

# Now profile each phase manually
N = 20
scatter_times = []
sync_in_times = []
submit_times = []
sync_out_times = []
gather_times = []
seg_cpu_times = []
total_times = []

for _ in range(N):
    t_total_start = time.perf_counter()

    # Phase 1: Scatter input
    t0 = time.perf_counter()
    data_fp16 = test_input
    meta = model._scatter_meta.get(input_name)
    if meta and meta[0] == 'matmul':
        _, M, K, K_al, Mp = meta
        from npu.runtime.npu_transpose import scatter_feature_neon
        G = K_al // 8
        result = scatter_feature_neon(data_fp16, M, K, G, Mp)
        buf_view = model._tensor_np(input_name, np.float16)
        np.copyto(buf_view[:result.size], result)
    t1 = time.perf_counter()
    scatter_times.append((t1 - t0) * 1000)

    # Phase 2: Sync input to device
    t0 = time.perf_counter()
    for off, sz in model._input_sync_regions:
        model.device.sync_to_device(model.mem, offset=off, size=sz)
    t1 = time.perf_counter()
    sync_in_times.append((t1 - t0) * 1000)

    # Phase 3: Submit and execute
    t0 = time.perf_counter()
    from npu.runtime.cpu_ops import CPU_OPS
    outputs = {}
    total_hw_ns = 0

    if not model._has_cpu_tasks:
        for g_start, g_count in model._submit_groups:
            model.device.sync_to_device(model.task_buf)
            hw_ns = model.device.submit(model.task_buf, core_mask=model.core_mask,
                                         num_tasks=g_count, task_start=g_start)
            total_hw_ns += hw_ns or 0
    else:
        t_cpu_total = 0
        for seg in model._exec_segments:
            if seg[0] == 'npu':
                _, groups, sync_from = seg
                for g_start, g_count in groups:
                    model.device.sync_to_device(model.task_buf)
                    hw_ns = model.device.submit(model.task_buf, core_mask=model.core_mask,
                                                 num_tasks=g_count, task_start=g_start)
                    total_hw_ns += hw_ns or 0
                for off, sz in sync_from:
                    model.device.sync_from_device(model.mem, offset=off, size=sz)
            elif seg[0] == 'cpu':
                _, cpu_task, inp_names, out_names, sync_to = seg
                tc0 = time.perf_counter()
                cpu_inputs = model._gather_cpu_inputs(cpu_task, inp_names, outputs)
                cpu_results = CPU_OPS[cpu_task.cpu_op](cpu_inputs, cpu_task.op_params)
                model._scatter_cpu_outputs(cpu_task, out_names, cpu_results, outputs)
                tc1 = time.perf_counter()
                t_cpu_total += (tc1 - tc0) * 1000
                for off, sz in sync_to:
                    model.device.sync_to_device(model.mem, offset=off, size=sz)
        seg_cpu_times.append(t_cpu_total)

    t1 = time.perf_counter()
    submit_times.append((t1 - t0) * 1000)

    # Phase 4: Sync output from device
    t0 = time.perf_counter()
    for off, sz in model._output_sync_regions:
        model.device.sync_from_device(model.mem, offset=off, size=sz)
    t1 = time.perf_counter()
    sync_out_times.append((t1 - t0) * 1000)

    # Phase 5: Gather output
    t0 = time.perf_counter()
    model._gather_outputs(outputs)
    t1 = time.perf_counter()
    gather_times.append((t1 - t0) * 1000)

    t_total_end = time.perf_counter()
    total_times.append((t_total_end - t_total_start) * 1000)

print(f"\n{'='*60}")
print(f"CPU OVERHEAD BREAKDOWN ({N} iterations)")
print(f"{'='*60}")
print(f"  Scatter input:    {np.mean(scatter_times):7.2f} ms  (transpose flat→NPU layout)")
print(f"  Sync input→dev:   {np.mean(sync_in_times):7.2f} ms  (ioctl cache flush)")
print(f"  Submit+execute:   {np.mean(submit_times):7.2f} ms  (NPU + inter-seg sync)")
if seg_cpu_times:
    print(f"    CPU segments:   {np.mean(seg_cpu_times):7.2f} ms  (rsqrt + gather/scatter)")
print(f"  Sync dev→output:  {np.mean(sync_out_times):7.2f} ms  (ioctl cache invalidate)")
print(f"  Gather output:    {np.mean(gather_times):7.2f} ms  (transpose NPU layout→flat)")
print(f"  ---")
print(f"  Total wall:       {np.mean(total_times):7.2f} ms")
print(f"  HW elapsed:       {total_hw_ns/1e6:.2f} ms (last iteration)")
non_submit = np.mean(scatter_times) + np.mean(sync_in_times) + np.mean(sync_out_times) + np.mean(gather_times)
print(f"  Pure CPU overhead: {non_submit:.2f} ms")
print(f"  Input sync regions: {len(model._input_sync_regions)} totaling {sum(sz for _, sz in model._input_sync_regions)/1024:.1f} KB")
print(f"  Output sync regions: {len(model._output_sync_regions)} totaling {sum(sz for _, sz in model._output_sync_regions)/1024:.1f} KB")
print(f"  Submit groups: {len(model._submit_groups)}")
print(f"  Exec segments: {len(model._exec_segments) if model._has_cpu_tasks else 'N/A (fast path)'}")
print(f"  HW tasks: {model._num_tasks}")

model.close()
