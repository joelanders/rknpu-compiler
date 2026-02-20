# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering pass: OpGraph → NpuGraph."""

from .context import LoweringContext
from .dispatch import lower_op
from .lower import LoweringPass

__all__ = [
    'LoweringContext',
    'LoweringPass',
    'lower_op',
]
