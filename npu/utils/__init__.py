"""Shared utilities for safetensors loading and RoPE."""

from npu.utils.safetensors import load_safetensors_tensor, build_weight_index
from npu.utils.rope import build_rope_cache, apply_rope
