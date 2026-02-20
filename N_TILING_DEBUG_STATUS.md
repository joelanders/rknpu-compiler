# N-Tiling Implementation Status

## Current Status

**N=8193**: Tile 0 works, Tile 1 times out
**N=16384**: Both tiles complete, but Tile 1 produces wrong output

## What We've Implemented

1. **TilingPass**: Splits N > 8192 into multiple tiles (max 8192 per tile)
2. **Separate Submissions**: Each tile is submitted separately (matching Rockchip's approach)
3. **Weight Offset**: Tile 1+ use offset DMA address to read correct slice of weight matrix
4. **Output Offset**: Tile 1+ write to offset in output buffer (but this may be incorrect)

## Weight Offset Calculation

For tile with `n_offset` (e.g., 8192 for second tile):
```python
weight_offset_idx = weight_index_fp16(K_aligned, n_offset + 1, 1)
weights_dma += weight_offset_idx * 2  # Convert to bytes
```

This is mathematically correct and verified against rknpu-py's weight_index_fp16.

## Output Offset Calculation

Current implementation:
```python
output_offset = n_offset * M * dtype_size  # e.g., 8192 * 1 * 2 = 16384 bytes
output_dma += output_offset
```

**ISSUE**: This may not be correct with NPU's feature layout format.

## Debug Output

### N=8193 (TIMEOUT on Tile 1)
```
[DEBUG] Tile matmul_ntil_N8193_2tiles_tile0:
  M_actual=1, K_aligned=64, N_aligned=8192
  CNA: weight_kernels=8192, weight_bytes=1048576

[DEBUG] Tile matmul_ntil_N8193_2tiles_tile1:
  M_actual=1, K_aligned=64, N_aligned=16
  CNA: weight_kernels=16, weight_bytes=2048
  decompress_addr=0x10100080 (offset by 1048576 bytes)
```

Tile 1 completes in <1ms but NPU timeout occurs during submission.

### N=16384 (WRONG OUTPUT on Tile 1)
```
[Executor] N-Tile 0: completed in Nonems
[Executor] N-Tile 1: completed in Nonems
```

Both tiles complete, but columns 8192-16383 have wrong values.

## Possible Issues

1. **Output offset**: The NPU uses feature layout, not row-major. Simple byte offset may not work.
2. **Small N_aligned**: Tile 1 of N=8193 has N_aligned=16, which might cause NPU issues.
3. **Weight packing**: The padded region (columns 8193-8208) might not contain correct values.
4. **Descriptor fields**: Some CNA/CORE/DPU descriptor field might need adjustment for partial tiles.

## Rockchip's Approach (from traces)

- Allocates output buffer with size M*N (not M*N_aligned): 16386 bytes for M=1, N=8193
- Uses 5 SUBMITs (all with same task structure)
- Reads back output after each SUBMIT
- Does NOT use output DMA offset (reads from same address each time)

**Hypothesis**: Rockchip might be using PC chaining within each SUBMIT to handle multiple tiles, with the runtime concatenating results on the host side.

## Next Steps

1. **Investigate output offset**: The NPU's feature layout means simple byte offsets don't map to N offsets directly.
2. **Check weight buffer**: Verify that weights at offset position are actually correct.
3. **Compare descriptors**: Use rknpu-py to generate descriptors for N-tiling and compare.
4. **Alternative approach**: Instead of single weight buffer with offset, pack each tile's weights separately.

## Files Modified

- `npu/backend/abstract.py`: Added N-tiling support (is_ntile, n_offset, N_tile fields)
- `npu/backend/tiling_pass.py`: New file - splits large matmuls into tiles
- `npu/backend/regcmd_gen.py`: Added weight offset calculation for N-tiled tasks
- `npu/runtime/executor.py`: Added separate submission path for N-tiling with output offset
- `npu/runtime/exec_plan.py`: Track tile metadata in ExecPlan

## Test Results

- N not divisible by 16 (N=15, 17, etc.): ✅ PASSING (9 tests)
- N-tiling boundary (N=8192, 8193, 16384, 16385): ❌ FAILING (4 tests)
  - N=8192: Needs testing
  - N=8193: Tile 1 timeout
  - N=16384: Tile 1 wrong output
  - N=16385: Needs testing
