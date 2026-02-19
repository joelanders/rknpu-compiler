# SPDX-License-Identifier: GPL-3.0-or-later
"""Rsqrt LUT tables for DPU piecewise-linear lookup.

PRESCALE = 256.0 maps input domain [0, ~64] to LUT index range [0, 16384].
OUT_SCALE = 4.0 keeps table values in Q0.15 range; compensated downstream
by folding OUT_SCALE into the W_tile broadcast matrix (0.25 instead of 1/16).
"""

import numpy as np

PRESCALE = 256.0
OUT_SCALE = 4.0
EPS = 1e-7

# LO table (positive domain, 513 entries): rsqrt(x) for x in [0, 64]
RSQRT_LO_TABLE = []
for _i in range(513):
    _x = _i / 512.0 * 16384.0 / PRESCALE
    _val = 1.0 / np.sqrt(_x + EPS) / OUT_SCALE * 32768.0
    RSQRT_LO_TABLE.append(min(int(round(_val)), 0x7FFF))

# LE table (negative domain): saturate high (rsqrt undefined for x<0)
RSQRT_LE_TABLE = [0x7FFF] * 513
