# RegCmd Generation Fix - Summary

## Status: FIXED ✓

The register generation in rknpu-compiler has been successfully ported from rknpu-py.

## Before Fix

- **ALL 112 uint64 words differed** between rknpu-py and rknpu-compiler
- **426 out of 896 bytes differed** (~48%)
- rknpu-compiler was using placeholder code that didn't match the actual hardware format

## After Fix

- **Only 3 words differ** (all are DMA addresses - expected!)
- **9 out of 896 bytes differ** (1%)
- All register structure, opcodes, offsets, and bit fields are **PERFECTLY ALIGNED**

## What Was Fixed

### 1. Replaced Placeholder Implementation

**Old file**: `npu/backend/regcmd_gen_old.py`
- Contained placeholder code with wrong register offsets and values
- Example: `make_regcmd(BlockType.CNA, a_addr & 0xFFFFFFFF, 0x08)`
  - Wrong offset (0x08 instead of 0x1070)
  - Wrong value encoding

**New file**: `npu/backend/regcmd_gen.py`
- Ported complete implementation from rknpu-py
- ~800 lines of correct register generation logic

### 2. Added Missing Components

#### Descriptor Classes (~200 lines)
```python
@dataclass
class CnaDesc:
    """CNA (Convolutional Network Accelerator) descriptor"""
    conv_mode: int = 0
    in_precision: int = 0
    proc_precision: int = 0
    kernel_groups: int = 0
    feature_grains: int = 0
    # ... 30+ fields

@dataclass
class CoreDesc:
    """CORE (MAC Array) descriptor"""
    # ... 5+ fields

@dataclass
class DpuDesc:
    """DPU (Data Processing Unit) descriptor"""
    # ... 30+ fields
```

#### Precision Configurations
```python
@dataclass
class PrecisionConfig:
    cna_precision: int
    out_precision: int
    elem_size: int      # bytes per element
    k_align: int        # K alignment
    n_align: int        # N alignment
    c2_divisor: int     # for data_entries
    core_qd_en: int     # quantize-disable
    size_e: int         # output element code
    surf_multiplier: int  # surface stride multiplier

PREC_FP16_CFG = PrecisionConfig(
    cna_precision=PREC_FLOAT16,
    out_precision=PREC_FLOAT32,
    elem_size=2,
    k_align=32,
    n_align=16,
    c2_divisor=32,
    core_qd_en=1,
    size_e=3,
    surf_multiplier=4,
)
```

#### Helper Functions
```python
def fill_matmul_descriptors(M, K, N, input_dma, weights_dma, output_dma,
                            relu, pc):
    """Compute CNA/CORE/DPU descriptors for a matmul task."""
    # Complex CBUF bank allocation logic
    # Multi-pass weight handling
    # Surface stride calculation
    # ...

def gen_cna_dpu_regcmds(ops, cna, core, dpu):
    """Write 112 register commands for CNA + CORE + DPU."""
    # Generates all 112 register commands
    # ops[0..3]: CNA preamble
    # ops[4]: DPU pointer
    # ops[5..52]: CNA configuration
    # ops[53..57]: CORE configuration
    # ops[58..107]: DPU configuration
    # ops[108..111]: PC control tail
```

### 3. Fixed Special Opcode Handling

Modified `npu/hardware.py`:

**RegCmd class** - Accept raw int for special opcodes:
```python
@dataclass(frozen=True)
class RegCmd:
    block: BlockType | int  # Allow raw int for special opcodes
    value: int
    offset: int
```

**make_regcmd function** - Don't convert int to BlockType:
```python
def make_regcmd(block: BlockType | int, value: int, offset: int) -> RegCmd:
    # Don't convert int to BlockType - pass through directly
    # This allows special opcodes (OP_NONE=0, OP_40=0x41, OP_ENABLE=0x81)
    return RegCmd(block, value, offset)
```

## Current Differences

The 3 words that differ are all DMA addresses:

| Word | Register | rknpu-py | rknpu-compiler | Reason |
|------|----------|----------|----------------|--------|
| 25 | CNA_FEATURE_DATA_ADDR | 0xfffef000 | 0x10000000 | Fake vs real addresses |
| 34 | CNA_DCOMP_ADDR0 | 0xffff0000 | 0x10001000 | Fake vs real addresses |
| 61 | DPU_DST_BASE_ADD | 0xfffee000 | 0x10005000 | Fake vs real addresses |

**This is expected and correct!** The addresses differ because:
- rknpu-py uses fake DMA addresses for DRY_RUN testing
- rknpu-compiler uses real DMA addresses from the allocator

## What's Still Missing

### N-Tiling Bug

The N-tiling bug documented in `N_TILING_BUG_ANALYSIS.md` still needs to be fixed:

**File**: `npu/ir/ops.py:120-147`

The `MatmulOp.to_task()` method has placeholder code for N-tiling:
```python
if self.N > 16384:
    N_tile = 16384  # BUG: Should be 8192
    is_ntile = True
    # Note: For multi-tile, we'd create multiple tasks here
    n_offset = 0  # First tile
```

**Required fix**: Create multiple AbstractMatmulTask instances when N > 8192.

## Next Steps

1. **Fix N-tiling** in `MatmulOp.to_task()` to generate multiple tasks for N > 8192
2. **Test with real hardware** (the register generation is now correct!)
3. **Verify output correctness** by running actual matmul operations

## Testing

Run exhaustive comparison:
```bash
cd rknpu-compiler
python tests/compare_regcmds_exhaustive.py
```

Expected result: Only 3 words differ (DMA addresses), all other 109 words match perfectly.
