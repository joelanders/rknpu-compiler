# Rockchip N-Tiling Implementation Analysis

## Test Case
- Model: Simple matmul with M=1, K=64, **N=8193**
- Created with: `create_simple_ntiling.py` → `simple_ntiling_n8193.onnx` → `simple_ntiling_n8193.rknn`
- Traced with: `LD_PRELOAD=./libintercept_rkllm.so ./rknn_runner_core simple_ntiling_n8193.rknn 1`

## Key Findings

### 1. Multiple Separate SUBMITs (No PC Chaining!)

Rockchip does **NOT** use PC chaining for N-tiling. Instead:
- **5 separate SUBMIT calls** (each ~2-3ms, total ~12ms for all 5)
- Each SUBMIT has `task_number=33` (33 tasks total)
- 33 tasks / 3 active subcores = 11 tasks per subcore
- Each SUBMIT is independent - no PC chaining between them

### 2. Output Pattern

After each SUBMIT, output is read back:
```
[91.010] #40 SUBMIT #0 done
[91.053] #54 MEM_SYNC: FROM_DEV obj=... offset=384 size=16416  # Read output
```

Output size: **16386 bytes** = 8193 FP16 values (correct for N=8193)

### 3. Multiple SUBMITs Explanation

Why 5 SUBMITs for a simple matmul?

Looking at the pattern:
```
SUBMIT #0: task_number=33, subcore_task[0]={task_start=0, task_number=11}
SUBMIT #1: task_number=33, subcore_task[0]={task_start=0, task_number=11}
SUBMIT #2: task_number=33, subcore_task[0]={task_start=0, task_number=11}
SUBMIT #3: task_number=33, subcore_task[0]={task_start=0, task_number=11}
SUBMIT #4: task_number=33, subcore_task[0]={task_start=0, task_number=11}
```

Hypothesis: Each SUBMIT handles one "pass" of the computation:
- **SUBMIT #0**: Load weights / prepare input
- **SUBMIT #1-3**: Compute N-tiles (possibly split into multiple chunks)
- **SUBMIT #4**: Finalize / post-processing

### 4. How N-Tiling Works

Based on the trace pattern and comparing to rknpu-py:

```python
# Rockchip's approach (pseudocode):
output_buffer = allocate(M * N_aligned * 4)
result = np.zeros((M, N), dtype=np.float32)

for tile_i in range(num_tiles):
    n_offset = tile_i * 8192
    n_size = min(8192, N - n_offset)
    n_aligned = align_up(n_size, 16)

    # Generate RegCmds for this tile
    ops = generate_regcmds(M, K_aligned, n_aligned, ...)

    # Submit this tile
    submit(ops, core_mask=0x1)

    # Read back output for this tile
    tile_output = read_output(Mp * n_aligned * 4)

    # Extract actual values (excluding padding)
    result[:, n_offset:n_offset+n_size] = gather_from_feature(
        tile_output, M, n_size, n_aligned, Mp, C2_out
    )
```

## Comparison with rknpu-py

From `~/code/rknpu-py/rknpu/compute.py` line 374-406:

```python
for seg in segments:
    n_aligned = align_up(seg.n_size, 16)

    # Generate register commands
    ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
    gen_matmul_fp16(
        ops, M, K_aligned, n_aligned,
        input_buf.dma_addr,
        weights_buf.dma_addr + weight_offset,  # ← Note: weight offset!
        output_buf.dma_addr,
        relu=relu,
    )

    # Submit THIS segment
    dev.submit(task_buf, 1 << seg.core)

    # Read back THIS segment's output
    dev.sync_from_device(output_buf)
    out = output_buf.as_np(np.float32, count=Mp * n_aligned)
    tile_out = _gather_from_feature(out, M, seg.n_size, n_aligned, Mp, C2_out)
    C[:, seg.n_offset:seg.n_offset + seg.n_size] = tile_out  # ← Accumulate!
```

**Key similarities:**
1. ✅ Each tile submitted separately
2. ✅ Output read back after each submission
3. ✅ Results accumulated into final array
4. ✅ No PC chaining for N-tiled operations

## What Our Compiler Does Wrong

### Current Implementation (Broken)
```python
# We pack all tiles into ONE buffer and submit ONCE
regcmd_buf = pack_all_tiles([tile0, tile1, ...])
submit(regcmd_buf, num_tasks=2)  # PC-chained submission
output = read_output()  # Only get last tile's output!
```

**Problem**:
- Tiles overwrite each other's output
- Only last tile's output is captured
- No accumulation of results

### Why This Happens
1. **Executor submits all tasks at once** (line 278 in executor.py)
2. **Single readback at the end** (line 289-294 in executor.py)
3. **No per-tile output accumulation**

## Fix Required

We need to refactor the executor to handle N-tiling like Rockchip/rknpu-py:

### Option 1: Separate Submissions (Simple, Matches Rockchip)
```python
for tile in tiles:
    # Submit this tile
    submit(tile.regcmd_buf, core_mask, num_tasks=1)

    # Read back this tile's output
    sync_from_device(output_buf)
    tile_output = gather_from_feature(...)

    # Accumulate into final result
    result[:, tile.n_offset:tile.n_offset+tile.n_size] = tile_output
```

**Pros:**
- Matches Rockchip's approach exactly
- Simpler to implement
- No complex offset math

**Cons:**
- More IOCTL overhead (multiple SUBMITs)
- Slower than PC chaining (but this is what Rockchip does!)

### Option 2: PC Chaining with Proper Offsets (Complex, Experimental)
```python
# Calculate output buffer offsets in NPU feature layout
for tile in tiles:
    tile.output_dma = base_output_dma + calculate_npulayout_offset(
        tile.n_offset, Mp, N_aligned
    )

# Submit all tiles PC-chained
submit(all_tiles, num_tasks=len(tiles))

# Read back once
output = read_full_output()
```

**Pros:**
- Single SUBMIT (faster)
- Matches PC chaining design

**Cons:**
- Complex NPU layout offset calculation
- Untested (Rockchip doesn't do this!)
- High risk of bugs

## Recommendation

**Implement Option 1** (separate submissions) because:
1. ✅ Matches Rockchip's proven approach
2. ✅ Simpler and less error-prone
3. ✅ Same as rknpu-py (which works correctly)
4. ✅ Performance is acceptable (Rockchip uses it)

## Implementation Plan

1. **Detect N-tiled tasks** in executor
   - Check if `task.is_ntile == True`
   - Group tasks by output buffer

2. **Submit N-tiled tasks separately**
   - For each N-tiled task:
     - Submit alone (not PC-chained)
     - Read back output
     - Accumulate into result array

3. **Keep PC chaining for non-tiled matmuls**
   - Only apply separate submission to N-tiled tasks
   - Regular matmuls still use PC chaining

## Files to Modify

1. `npu/runtime/executor.py`:
   - Modify `_execute_sync()` to detect N-tiled tasks
   - Add separate submission path for N-tiled tasks
   - Implement output accumulation

2. `tests/test_unified_sweep.py`:
   - Unskip N-tiling tests after fix

## Test Cases

After fix, verify:
- ✅ N=8193 (2 tiles: 8192 + 1)
- ✅ N=16384 (2 tiles: 8192 + 8192)
- ✅ N=20000 (3 tiles: 8192 + 8192 + 3616)

All should produce correct outputs matching numpy reference.
