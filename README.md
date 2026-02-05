# RK3588 NPU Compiler

Clean, extensible ONNX→NPU compiler for Rockchip RK3588.

## Status: 🚧 Under Construction

Currently implementing Task #1 of 11 (see IMPLEMENTATION_PLAN in design docs).

## What's Implemented

- ✅ Task #1: Hardware definitions (RegCmd, Task, BlockType)
- ✅ 24 unit tests passing
- ⏳ Task #2: Op/AbstractTask types (next)
- ⏳ Tasks #3-#11: Remaining pipeline

## Project Structure

```
rknpu-compiler/
├── npu/
│   ├── hardware.py       # ✅ Rockchip hardware definitions
│   ├── ir/               # ⏳ Intermediate Representation (Ops, OpGraph)
│   └── npu/              # ⏳ NPU-specific IR (AbstractTasks, NpuGraph)
├── tests/
│   └── test_hardware.py  # ✅ Hardware unit tests
└── README.md
```

## Quick Start (Current State)

```python
from npu.hardware import BlockType, RegCmd, make_regcmd, pack_regcmds

# Create a register command
cmd = make_regcmd(BlockType.PC, 112, PC_REGISTER_AMOUNTS)

# Encode to 64-bit integer
encoded = cmd.to_u64()
print(f"RegCmd: 0x{encoded:016x}")

# Pack for DMA transfer
cmds = [cmd, ...]
packed = pack_regcmds(cmds)
```

## Design Documents

See `rknpu-compiler-design/` for:
- `ARCHITECTURE.md` - Full type system and API
- `DATA_FLOW.md` - Visual diagrams and examples
- `IMPLEMENTATION_PLAN.md` - Detailed 11-task roadmap
- `EXAMPLE_COMPILATION.py` - Code examples

## Running Tests

```bash
cd rknpu-compiler
python -m pytest tests/ -v
```

## Next Steps

Working on **Task #2**: Build Op and AbstractTask types

## References

- Rockchip driver: `~/code/00-rk3588-reverse-info/rockchip-linux-kernel-drivers-rknpu-6.1`
- rknpu-py: `~/code/rknpu-py`
- Design docs: `rknpu-compiler-design/`

## License

GPL-3.0-or-later (see LICENSE and NOTICE)
