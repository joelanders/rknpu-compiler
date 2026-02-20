# RegCmd Generation: rknpu-py vs rknpu-compiler

## Critical Finding: ALL 112 uint64 words differ

### Test Results

For M=4, K=32, N=16:
- **rknpu-py**: Correct RegCmds (reverse-engineered from hardware)
- **rknpu-compiler**: Wrong RegCmds (placeholder implementation)
- **426 out of 896 bytes differ** (~48%)
- **ALL 112 uint64 words differ**

### Example Differences

| Word Offset | rknpu-py                     | rknpu-compiler               | Issue                           |
|-------------|------------------------------|------------------------------|---------------------------------|
| [0]         | 0x0201000000b11040          | 0x0201100000000008          | Wrong value, wrong register     |
| [25]        | 0x0201fffef0001070 (input)  | 0x0201fffee0001070          | Wrong address                   |
| [61]        | 0x1001fffee0004020 (output) | 0x1001fffee0004020          | **MATCH** (but earlier don't)   |

## Root Cause

### rknpu-compiler's `npu/backend/regcmd_gen.py`

This file contains **placeholder code**, not the actual register generation logic:

```python
def _generate_cna_regcmds(self, task, a_addr, b_addr, c_addr):
    """Generate CNA RegCmds (32 total)"""
    regcmds = []

    # Feature data address (input A) - offset 0x08
    regcmds.append(make_regcmd(BlockType.CNA, a_addr & 0xFFFFFFFF, 0x08))
    # ^^^ WRONG: Wrong offset (0x08 instead of 0x1070)
    #     Wrong value encoding (just raw address vs. computed descriptor)

    # Weight base address (input B) - offset 0x0C
    regcmds.append(make_regcmd(BlockType.CNA, b_addr & 0xFFFFFFFF, 0x0C))
    # ^^^ WRONG: Wrong offset (0x0C instead of 0x1110)

    # ... etc, all wrong
```

### rknpu-py's Actual Implementation

The rknpu-py uses complex descriptors and carefully computed values:

```python
def fill_matmul_descriptors(M, K, N, input_dma, weights_dma, output_dma, relu, pc):
    """Compute CNA/CORE/DPU descriptors for a matmul task."""
    cna = CnaDesc()
    cna.conv_mode = DIRECT_CONV
    cna.in_precision = pc.cna_precision
    cna.feature_grains = Mp + 1  # Complex encoding
    cna.data_bank = fd_banks  # CBUF allocation
    cna.weight_bank = weight_banks
    cna.kernel_groups = num_groups - 1
    cna.data_entries = (K + pc.c2_divisor - 1) // pc.c2_divisor
    # ... 30+ fields

    core = CoreDesc()
    core.proc_precision = pc.cna_precision
    # ... 5+ fields

    dpu = DpuDesc()
    dpu.burst_len = 0xF
    dpu.dst_surf_stride = Mp * 1
    # ... 30+ fields

    return cna, core, dpu
```

Then `gen_cna_dpu_regcmds()` converts these to actual register commands:

```python
# Example: ops[5] - CNA_CONV_CON1
v = ((cna.proc_precision & 0x7) << 7) | ((cna.in_precision & 0x7) << 4) | (cna.conv_mode & 0xF)
ops[5] = npuop(OP_REG_CNA, v, CNA_CONV_CON1)

# Example: ops[25] - CNA_FEATURE_DATA_ADDR (input)
ops[25] = npuop(OP_REG_CNA, cna.feature_base_addr & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)
```

## What's Missing in rknpu-compiler

### 1. Descriptor Classes (~200 lines)

rknpu-py has:
- `CnaDesc` - 30+ fields for CNA configuration
- `CoreDesc` - 5+ fields for CORE configuration
- `DpuDesc` - 30+ fields for DPU configuration

### 2. Helper Constants

rknpu-py has:
- `PREC_FP16_CFG`, `PREC_I8_CFG`, `PREC_BF16_CFG` - Precision configs
- `DIRECT_CONV`, `DEPTHWISE_CONV` - Convolution modes
- `PREC_FLOAT16`, `PREC_INT8`, etc. - Precision values
- `NPU_CBUF_BANK_SIZE`, `NPU_CBUF_BANKS` - Hardware limits

### 3. Helper Functions

rknpu-py has:
- `pad_m(M)` - Pad M to multiple of 4
- `fill_matmul_descriptors()` - Compute all descriptor fields
- `gen_cna_dpu_regcmds()` - Convert descriptors to register commands
- `npuop(op, value, reg)` - Encode uint64 register command

### 4. Complex Logic Examples

**CBUF Bank Allocation:**
```python
fd_bytes = Mp * K * pc.elem_size
fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
weight_banks = NPU_CBUF_BANKS - fd_banks

# Multi-pass weight handling
weight_capacity = weight_banks * NPU_CBUF_BANK_SIZE
kernels_per_group = weight_capacity // cna.weight_bytes_per_kernel
num_groups = (N + kernels_per_group - 1) // kernels_per_group
cna.kernel_groups = num_groups - 1
```

**Surface Stride Calculation:**
```python
cna.line_stride = 1 * 4  # datain_width * 4
surf = cna.line_stride * (Mp // 4 - 1)
if surf < 0:
    surf += 1
cna.surf_stride = surf
```

## Impact

### Current State
- rknpu-compiler **CANNOT** generate correct RegCmds
- Running rknpu-compiler output on real hardware **WILL CRASH** the driver
- All 4 tested sizes (N=16, 256, 1024, 8192) fail

### What Needs to Happen

1. **Port register generation logic** from rknpu-py to rknpu-compiler
   - Copy descriptor classes
   - Copy helper functions
   - Copy constants

2. **Rewrite `regcmd_gen.py`** to use the ported logic
   - Replace placeholder `make_regcmd()` calls
   - Use proper descriptor-based generation
   - Match rknpu-py's 112-register sequence exactly

3. **Verify** with exhaustive comparison
   - All 112 words must match
   - Byte-for-byte identical output
   - Only then safe for hardware testing

## Files Involved

### rknpu-py (reference implementation)
- `~/code/rknpu-py/rknpu/regcmd.py` - ~2000 lines
  - Descriptor classes (lines ~1-400)
  - Helper functions (lines ~400-470)
  - Register generation (lines ~470-700)
  - Public API (lines ~700-1200)

### rknpu-compiler (needs fixing)
- `npu/hardware.py` - Register offsets (already correct)
- `npu/backend/regcmd_gen.py` - **NEEDS COMPLETE REWRITE**
- `npu/backend/abstract.py` - Abstract task definitions

## Estimated Work

- **Copy descriptor classes**: ~200 lines
- **Copy helper functions**: ~100 lines
- **Rewrite _generate_cna_regcmds()**: ~50 lines
- **Rewrite _generate_dpu_regcmds()**: ~50 lines
- **Add tests**: ~50 lines

Total: ~450 lines of code to port/adapt

## Next Steps

1. Create new file `npu/backend/regcmd_gen_real.py` with ported logic
2. Add tests that compare byte-for-byte with rknpu-py
3. Once matching, replace placeholder `regcmd_gen.py`
4. Run exhaustive comparison again
5. Only then consider hardware execution
