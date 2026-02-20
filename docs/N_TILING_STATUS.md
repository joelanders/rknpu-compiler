# N-Tiling Implementation Status

## What Works ✅

### 1. K and N Alignment Fix
Fixed `generate_matmul()` to use aligned K and N values like rknpu-py does:
- K_aligned = align_up(K, 32)
- N_aligned = align_up(N, 16)

**Result**: All N not divisible by 16 tests now pass!
- N=15, 17, 31, 33, 47, 49 ✅

### 2. N-Tiling Infrastructure
Implemented the foundation for separate submissions (like Rockchip):
- `_execute_ntiling_separately()` - submits each tile independently
- Metadata tracking for tile information (n_offset, n_tile, is_ntile)
- Output accumulation across tiles

### 3. Test Results
```
Before: 191 passed, 19 skipped
After:  199 passed, 11 skipped (+8 tests)
```

## Remaining Issue ⚠️

### Weight Offset Calculation for N-Tiled Tiles

**Problem**: When N > 8192, each tile needs to read from a different slice of the weight matrix.

**Current Status**:
- Infrastructure is in place (separate submissions work)
- Tile 0 (N=0..8191) produces correct output ✅
- Tile 1 (N=8192..) produces wrong output ❌

**Root Cause**: The weight offset into the packed weight buffer is incorrect.

## Weight Buffer Layout

Weights are packed in NPU tiled format:
```
Original: [K, N] matrix
Packed:   [K/16, N/32, 16, 32] tiles
```

For K=64, N=8193:
```
K_aligned = 64
N_aligned = 8208 (align_up(8193, 16))

Packed as: [64/16=4, 8208/32=256, 16, 32]
         = [4, 256, 16, 32] tiles
```

## The Offset Calculation

From rknpu-py's compute.py line 379:
```python
weight_offset = int(weight_index_fp16(K_aligned, seg.n_offset + 1, 1)) * 2
```

Where `weight_index_fp16(C, k, c)`:
- C = K_aligned (total "channels" for the weight matrix)
- k = n_offset + 1 (1-based column index)
- c = 1 (1-based row index, starting from k=0)

**Current Code** (in regcmd_gen.py):
```python
weight_offset_idx = weight_index_fp16(K_aligned, task.n_offset + 1, 1)
weights_dma = weights_dma + weight_offset_idx * 2
```

This gives offset = 1048576 bytes for n_offset=8192, K_aligned=64.

**But**: The output is still wrong, suggesting either:
1. The weight_index_fp16 parameters are wrong
2. The packing format is different than expected
3. There's an issue with how weights are being packed

## Debugging Steps

1. **Verify weight packing**:
   - Check if pack_weights_fp16 is using the same layout
   - Verify the actual packed buffer layout

2. **Test with known values**:
   - Create simple test case with K=16, N=33
   - Manually verify where each weight ends up in packed buffer
   - Test offset calculation

3. **Compare with rknpu-py**:
   - Run identical test with rknpu-py
   - Compare RegCmd DMA addresses
   - Verify they match

4. **Alternative approach**:
   - Instead of using weight offsets, create separate weight tensors for each tile
   - Each tile gets exactly the weights it needs (no offsetting)
   - Simpler but uses more memory

## Code Locations

### Main Files
- `npu/runtime/executor.py`: N-tiling execution logic
- `npu/runtime/exec_plan.py`: Metadata tracking
- `npu/backend/regcmd_gen.py`: Weight offset calculation (line 1030-1040)

### Test Files
- `tests/test_unified_sweep.py`: N-tiling tests (line 270-283)

## Next Steps

### Option 1: Fix Weight Offset (Preferred)
1. Debug weight_index_fp16 calculation
2. Verify pack_weights_fp16 layout matches expectation
3. Test with small examples first (K=16, N=33)

### Option 2: Separate Weight Buffers (Simpler)
1. Modify TilingPass to create separate input B tensors for each tile
2. Each tile gets only the weights it needs
3. No offset calculation needed
4. Trade-off: Uses more memory but simpler

### Option 3: Match Rockchip Exactly
1. Trace Rockchip's actual weight DMA addresses for N-tiling
2. Compare with our generated addresses
3. Match exactly what they do

## Recommendation

Given the time invested, recommend **Option 2** (separate weight buffers):
- Simpler to implement correctly
- Less error-prone
- Memory overhead is minimal (only for large N)
- Matches the conceptual model: each tile is independent

## Example for Option 2

```python
# In TilingPass._split_task():
for tile_idx, n_offset in enumerate(n_tiles):
    # Create separate input B tensor for this tile
    B_tile = Tensor(
        name=f"B_tile{tile_idx}",
        shape=(K, N_tile),  # Only the columns this tile needs
        dtype=dtype
    )
    # Add to graph so lowering creates separate buffer
```

This way each tile has its own weight buffer with exactly the weights it needs, no offsetting required.
