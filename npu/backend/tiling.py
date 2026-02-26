# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiling computation for NPU M and N dimensions.

Pure functions for computing tile sizes based on hardware constraints
(CBUF bank layout, max N per submit).
"""

from ..hardware import NPU_MAX_N_PER_SUBMIT, NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS


def compute_m_tile(K_aligned: int, Mp: int | None = None, elem_size: int = 2,
                   N: int | None = None) -> int:
    """Compute maximum M_tile that fits in CBUF for given K_aligned.

    This uses the hardware-specific formula from the reverse-engineered driver.
    M-tiling is needed when the batch/sequence dimension (M) is too large to
    fit in the NPU's Coefficient Buffer (CBUF) simultaneously.

    Parameters
    ----------
    K_aligned : int
        K dimension aligned to precision-specific alignment (32 for FP16, 64 for INT8).
    Mp : int, optional
        Padded M dimension (M if M<=1, else next multiple of 4).
        If None, returned tile_size is not capped.
    elem_size : int
        Bytes per element (2 for FP16, 1 for INT8).
    N : int, optional
        Output dimension (number of kernels). When provided, accounts for
        weight multipass requiring ≥3 weight banks.

    Returns
    -------
    int
        Maximum tile size for M dimension (multiple of 4).

    Formula
    -------
    The CBUF has 12 banks of 32KB each. Feature data (input) needs:
        fd_bytes = Mp * K_aligned * elem_size
        fd_banks = ceil(fd_bytes / 32768)

    We reserve weight banks based on the larger of:
    - min_wb: minimum banks for double-buffering (based on K)
    - 3 banks: if weight multipass is needed (N weights don't fit in remaining banks)

    Then: max_fd_banks = NPU_CBUF_BANKS - actual_wb
    """
    MIN_WEIGHT_BANKS_MULTIPASS = 3

    # Minimum weight banks for double-buffering (32 * K_aligned is the weight read stride)
    min_wb = ((32 * K_aligned + NPU_CBUF_BANK_SIZE // 2)
              + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if min_wb < 1:
        min_wb = 1

    # Max feature data banks (initial estimate)
    max_fd_banks = NPU_CBUF_BANKS - min_wb
    if max_fd_banks > NPU_CBUF_BANKS - 1:
        max_fd_banks = NPU_CBUF_BANKS - 1
    if max_fd_banks < 1:
        max_fd_banks = 1

    # If N is provided, check whether weight multipass is needed.
    # When all N kernels don't fit in the weight banks, the hardware
    # requires ≥3 weight banks for double-buffered weight streaming.
    if N is not None:
        wbpk = K_aligned * elem_size
        weight_banks = NPU_CBUF_BANKS - max_fd_banks
        weight_capacity = weight_banks * NPU_CBUF_BANK_SIZE
        if N * wbpk > weight_capacity and weight_banks < MIN_WEIGHT_BANKS_MULTIPASS:
            # Need more weight banks — reduce feature data banks
            max_fd_banks = NPU_CBUF_BANKS - MIN_WEIGHT_BANKS_MULTIPASS
            if max_fd_banks < 1:
                max_fd_banks = 1

    # Max padded M that fits in available banks
    max_pad_m = (max_fd_banks * NPU_CBUF_BANK_SIZE) // (K_aligned * elem_size)

    # Round down to multiple of 4
    m_tile = (max_pad_m // 4) * 4
    if m_tile < 4:
        m_tile = 4

    # Cap at Mp if provided
    if Mp is not None and m_tile > Mp:
        m_tile = Mp

    return m_tile


def compute_n_tile(N: int) -> int:
    """Compute N tile size for output channel dimension.

    N-tiling is needed when N > NPU_MAX_N_PER_SUBMIT (8192).
    Each tile can have at most 8192 output channels.

    Parameters
    ----------
    N : int
        Total N dimension (output channels).

    Returns
    -------
    int
        Tile size for N dimension (min(N, 8192)).
    """
    return min(N, NPU_MAX_N_PER_SUBMIT)
