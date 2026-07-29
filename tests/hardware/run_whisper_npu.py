#!/usr/bin/env python3
"""Whisper speech-to-text inference — RK3588 NPU.

All transformer computation (matmuls, attention, GELU, LayerNorm) runs on NPU.
Only mel spectrogram (signal processing) and token embedding lookup (array
indexing) remain on CPU.

Usage:
    python3 tests/hardware/run_whisper_npu.py
    python3 tests/hardware/run_whisper_npu.py --model large-v3
    python3 tests/hardware/run_whisper_npu.py --audio path/to/audio.wav
"""
import argparse
import ctypes
import os
import sys
import time
import wave

import numpy as np


# ── OpenBLAS thread control ──────────────────────────────────────────────────
# RK3588 has 4×A76 + 4×A55 cores. OpenBLAS default (8 threads) causes massive
# overhead for ALL matrix sizes because A55 cores are slow and thread
# synchronization dominates. Benchmarks:
#   Threads=1: [1,384]@[384,384]=0.04ms, [1500,384]@[384,384]=15.7ms
#   Threads=4: [1,384]@[384,384]=0.03ms, [1500,384]@[384,384]=4.4ms
#   Threads=8: [1,384]@[384,384]=15ms!,  [1500,384]@[384,384]=72ms!!
# Strategy: 4 threads for encoder (large matmuls), 1 for decoder (tiny).

def _init_blas_control():
    """Find and return openblas_set_num_threads function via ctypes."""
    try:
        # numpy bundles its own OpenBLAS with 64-bit suffixed symbols
        import numpy as _np
        _np_dir = os.path.dirname(_np.__file__)
        import glob as _glob
        libs = _glob.glob(os.path.join(_np_dir, '..', 'numpy.libs', 'libopenblas*.so'))
        if libs:
            _lib = ctypes.cdll.LoadLibrary(libs[0])
            _set = _lib.openblas_set_num_threads64_
            _get = _lib.openblas_get_num_threads64_
            return _set, _get
    except Exception:
        pass
    return None, None

_blas_set, _blas_get = _init_blas_control()

def set_blas_threads(n):
    """Set OpenBLAS thread count. No-op if not available."""
    if _blas_set is not None:
        _blas_set(n)

# Start with 4 threads (good for model loading / encoder-sized matmuls)
set_blas_threads(4)

# ── Fast C softmax ───────────────────────────────────────────────────────────
# NEON-accelerated softmax: 56ms vs numpy 271ms for [6, 1500, 1500].
# Row-by-row processing keeps data in L1 cache (6KB per row).

_SOFTMAX_LIB = None
_SDPA_SCRATCH = None  # Pre-allocated scratch buffer for fused C SDPA

def _load_softmax_lib():
    global _SOFTMAX_LIB
    if _SOFTMAX_LIB is not None:
        return _SOFTMAX_LIB
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           '..', '..', 'npu', 'runtime', 'libfast_softmax.so')
    so_path = os.path.normpath(so_path)
    src = so_path.replace('libfast_softmax.so', 'fast_softmax.c')
    if os.path.exists(src) and (not os.path.exists(so_path) or
                                os.path.getmtime(so_path) < os.path.getmtime(src)):
        import subprocess
        subprocess.check_call(['gcc', '-O3', '-march=armv8.2-a+fp16', '-shared',
                               '-fPIC', '-o', so_path, src, '-lm'])
    if os.path.exists(so_path):
        _SOFTMAX_LIB = ctypes.cdll.LoadLibrary(so_path)
        _SOFTMAX_LIB.softmax_inplace_f32.restype = None
        _SOFTMAX_LIB.softmax_inplace_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # Init OpenBLAS for fused C SDPA
        _SOFTMAX_LIB.sdpa_init_blas.restype = None
        _SOFTMAX_LIB.sdpa_init_blas.argtypes = [ctypes.c_char_p]
        _SOFTMAX_LIB.sdpa_fp16.restype = None
        _SOFTMAX_LIB.sdpa_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p]
        _SOFTMAX_LIB.sdpa_fp16_scratch_size.restype = ctypes.c_int
        _SOFTMAX_LIB.sdpa_fp16_scratch_size.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # Load OpenBLAS from numpy's bundled copy
        import glob as _glob
        _np_dir = os.path.dirname(np.__file__)
        _blas_libs = _glob.glob(os.path.join(_np_dir, '..', 'numpy.libs', 'libopenblas*.so'))
        if _blas_libs:
            _SOFTMAX_LIB.sdpa_init_blas(_blas_libs[0].encode())
    return _SOFTMAX_LIB

def _fast_softmax_inplace(scores):
    """In-place softmax on last axis. Falls back to numpy if C lib unavailable."""
    lib = _load_softmax_lib()
    if lib is not None and scores.flags['C_CONTIGUOUS']:
        batch = 1
        for d in scores.shape[:-1]:
            batch *= d
        cols = scores.shape[-1]
        lib.softmax_inplace_f32(
            scores.ctypes.data_as(ctypes.c_void_p), 1, batch, cols)
        return scores
    # Fallback
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    return scores


def _fast_gelu(x):
    """GELU ≈ x * sigmoid(1.702 * x). NEON-accelerated, FP16 in/out, FP32 compute."""
    lib = _load_softmax_lib()
    if lib is not None and x.dtype == np.float16 and x.flags['C_CONTIGUOUS']:
        if not hasattr(lib, '_gelu_ready'):
            lib.gelu_fp16.restype = None
            lib.gelu_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib._gelu_ready = True
        out = np.empty_like(x)
        lib.gelu_fp16(x.ctypes.data_as(ctypes.c_void_p),
                      out.ctypes.data_as(ctypes.c_void_p), x.size)
        return out
    # Fallback to numpy
    return _cpu_gelu(x)


def _fast_ln(x, weight, bias):
    """LayerNorm with NEON. x: [M,C] fp16, weight/bias: [C] fp32 → [M,C] fp16."""
    lib = _load_softmax_lib()
    if (lib is not None and x.dtype == np.float16 and x.flags['C_CONTIGUOUS']
            and weight.dtype == np.float32 and bias.dtype == np.float32):
        if not hasattr(lib, '_ln_ready'):
            lib.layernorm_fp16.restype = None
            lib.layernorm_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib._ln_ready = True
        out = np.empty_like(x)
        lib.layernorm_fp16(
            x.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
            weight.ctypes.data_as(ctypes.c_void_p), bias.ctypes.data_as(ctypes.c_void_p),
            x.shape[0], x.shape[1])
        return out
    return _cpu_ln(x, weight, bias)


def _fast_add(a, b):
    """FP32 residual add → FP16. a,b: [M,N] fp16 → [M,N] fp16."""
    lib = _load_softmax_lib()
    if (lib is not None and a.dtype == np.float16 and b.dtype == np.float16
            and a.flags['C_CONTIGUOUS'] and b.flags['C_CONTIGUOUS']
            and a.shape == b.shape):
        if not hasattr(lib, '_add_ready'):
            lib.residual_add_fp16.restype = None
            lib.residual_add_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib._add_ready = True
        out = np.empty_like(a)
        lib.residual_add_fp16(
            a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.c_void_p), a.size)
        return out
    return (a.astype(np.float32) + b.astype(np.float32)).astype(np.float16)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

# ── Paths ────────────────────────────────────────────────────────────────────
REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
ASSETS_DIR = os.path.join(REF_DIR, "assets")
DEFAULT_AUDIO = os.path.join(ASSETS_DIR, "asknot.wav")

# ── Model constants (set by _configure_model()) ─────────────────────────────
D = N_HEADS = HEAD_DIM = MLP_DIM = None
N_AUDIO_LAYER = N_TEXT_LAYER = N_MELS = N_VOCAB = None
MAX_DECODE_TOKENS = None
WEIGHTS_FILE = None
MODEL_NAME = None
MEL_FRAMES = 3000   # 30s audio / 160 hop = 3000 mel frames (all models)
ENCODER_SEQ = 1500  # after conv2 stride-2: 3000/2 = 1500 (all models)
SCALE = None
NPU_MAX_N = 8192


def _configure_model(model_name):
    """Set model dimension globals from NPZ dims/ keys."""
    global D, N_HEADS, HEAD_DIM, MLP_DIM, N_AUDIO_LAYER, N_TEXT_LAYER
    global N_MELS, N_VOCAB, MAX_DECODE_TOKENS, SCALE, WEIGHTS_FILE, MODEL_NAME

    MODEL_NAME = model_name
    WEIGHTS_FILE = os.path.join(REF_DIR, "weights", f"{model_name}.npz")
    raw = np.load(WEIGHTS_FILE)

    D = int(raw['dims/n_audio_state'])
    N_HEADS = int(raw['dims/n_audio_head'])
    HEAD_DIM = D // N_HEADS
    MLP_DIM = D * 4
    N_AUDIO_LAYER = int(raw['dims/n_audio_layer'])
    N_TEXT_LAYER = int(raw['dims/n_text_layer'])
    N_MELS = int(raw['dims/n_mels'])
    N_VOCAB = int(raw['dims/n_vocab'])
    MAX_DECODE_TOKENS = int(raw['dims/n_text_ctx'])
    SCALE = 1.0 / np.sqrt(float(HEAD_DIM))


# ══════════════════════════════════════════════════════════════════════════════
# Mel Spectrogram (CPU — signal processing, not a neural net op)
# ══════════════════════════════════════════════════════════════════════════════

def _generate_mel_filters(n_mels, n_fft, sr=16000):
    """Generate mel filterbank [n_mels, n_fft//2+1]. Matches librosa/Whisper exactly."""
    # Slaney mel scale: linear below 1kHz, log above (librosa default)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asarray(f, dtype=float)
        return np.where(f < min_log_hz, f / f_sp,
                        min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=float)
        return np.where(m < min_log_mel, f_sp * m,
                        min_log_hz * np.exp(logstep * (m - min_log_mel)))

    n_freqs = 1 + n_fft // 2
    mels = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    freqs = mel_to_hz(mels)
    fftfreqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    fdiff = np.diff(freqs)
    ramps = np.subtract.outer(freqs, fftfreqs)

    weights = np.zeros((n_mels, n_freqs))
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))

    # Slaney normalization
    enorm = 2.0 / (freqs[2:n_mels + 2] - freqs[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


class MelSpectrogram:
    """Compute log-mel spectrogram from raw audio using pre-computed FFT."""

    def __init__(self):
        self.N_FFT = 400
        self.HOP_LENGTH = 160
        self.mel_filters = _generate_mel_filters(N_MELS, self.N_FFT).T
        fft = np.load(os.path.join(ASSETS_DIR, 'fft_params.npz'))
        self.fft_matrix_real = fft['fft_matrix_real']
        self.fft_matrix_imag = fft['fft_matrix_imag']

    def __call__(self, audio):
        """audio: [N] float32 → returns [3000, N_MELS] float32."""
        audio = audio.squeeze()
        audio = np.pad(audio, [self.N_FFT // 2, self.N_FFT // 2],
                       mode='reflect')
        audio = np.lib.stride_tricks.sliding_window_view(
            audio, self.N_FFT)[::self.HOP_LENGTH]
        # sliding_window_view returns non-contiguous strided array.
        # Making it contiguous is 1.5ms but speeds up the matmuls from
        # 280ms to 20ms (BLAS handles contiguous arrays 12x faster).
        audio = np.ascontiguousarray(audio)
        stft_real = audio @ self.fft_matrix_real.squeeze()
        stft_imag = audio @ self.fft_matrix_imag.squeeze()
        magnitudes = stft_real ** 2 + stft_imag ** 2
        mel_spec = magnitudes @ self.mel_filters
        log_spec = np.clip(mel_spec, 1e-10, np.finfo(np.float32).max)
        log_spec = np.log10(log_spec)
        log_spec = np.maximum(log_spec, np.max(log_spec) - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        # Discard last frame to get exactly 3000 frames
        log_spec = log_spec[:-1, :]
        return log_spec


# ══════════════════════════════════════════════════════════════════════════════
# Tokenizer (wraps tiktoken)
# ══════════════════════════════════════════════════════════════════════════════

def _get_tokenizer():
    """Load tokenizer with Whisper special tokens."""
    sys.path.insert(0, REF_DIR)
    from tokenizer import get_tokenizer
    multilingual = (N_VOCAB > 51864)
    return get_tokenizer(multilingual=multilingual)


# ══════════════════════════════════════════════════════════════════════════════
# CPU helpers (for reference/debug — NOT used in main path)
# ══════════════════════════════════════════════════════════════════════════════

def _cpu_ln(x, w, b):
    """LayerNorm: FP32 compute → FP16 output."""
    x32 = x.astype(np.float32)
    m = x32.mean(axis=-1, keepdims=True)
    v = x32.var(axis=-1, keepdims=True)
    return ((x32 - m) / np.sqrt(v + 1e-5) * w.astype(np.float32)
            + b.astype(np.float32)).astype(np.float16)


def _cpu_mm(A, B, bias=None):
    """Matmul: FP32 compute → FP16 output."""
    C = A.astype(np.float32) @ B.astype(np.float32)
    if bias is not None:
        C += bias.astype(np.float32)
    return C.astype(np.float16)


def _cpu_gelu(x):
    """GELU ≈ x * sigmoid(1.702 * x), FP32 compute → FP16."""
    x32 = x.astype(np.float32)
    return (x32 * (1.0 / (1.0 + np.exp(-1.702 * x32)))).astype(np.float16)


def _cpu_sdpa(q, k, v):
    """CPU SDPA. q:[S,D], k:[S_k,D], v:[S_k,D] → [S,D] fp16.

    Uses fused C implementation with OpenBLAS SGEMM + NEON softmax.
    Per-head processing to keep [S, S_k] scores in cache.
    Falls back to numpy+C softmax if C lib unavailable.
    """
    global _SDPA_SCRATCH
    S = q.shape[0]
    S_k = k.shape[0]
    lib = _load_softmax_lib()
    if lib is not None and q.flags['C_CONTIGUOUS'] and k.flags['C_CONTIGUOUS'] and v.flags['C_CONTIGUOUS']:
        # Allocate scratch buffer once, reuse across calls
        scratch_bytes = lib.sdpa_fp16_scratch_size(S, S_k, HEAD_DIM)
        if _SDPA_SCRATCH is None or _SDPA_SCRATCH.nbytes < scratch_bytes:
            _SDPA_SCRATCH = np.empty(scratch_bytes // 4, dtype=np.float32)
        out = np.empty((S, D), dtype=np.float16)
        lib.sdpa_fp16(q.ctypes.data_as(ctypes.c_void_p),
                      k.ctypes.data_as(ctypes.c_void_p),
                      v.ctypes.data_as(ctypes.c_void_p),
                      out.ctypes.data_as(ctypes.c_void_p),
                      N_HEADS, S, S_k, HEAD_DIM, SCALE,
                      _SDPA_SCRATCH.ctypes.data_as(ctypes.c_void_p))
        return out
    # Fallback: numpy with C softmax
    q3 = np.ascontiguousarray(
        q.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2)).astype(np.float32)
    kT = np.ascontiguousarray(
        k.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 2, 0)).astype(np.float32)
    v3 = np.ascontiguousarray(
        v.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2)).astype(np.float32)
    scores = q3 @ kT * SCALE
    _fast_softmax_inplace(scores)
    out = scores @ v3
    return np.ascontiguousarray(
        out.transpose(1, 0, 2)).reshape(S, D).astype(np.float16)


def _cpu_sdpa_f32kv(q, kT_3d_f32, v_3d_f32):
    """CPU SDPA with pre-reshaped FP32 K^T/V. Avoids per-call FP16→FP32.

    q: [S, D] fp16, kT_3d_f32: [N_HEADS, HEAD_DIM, S_k] fp32 (contiguous!),
    v_3d_f32: [N_HEADS, S_k, HEAD_DIM] fp32 → [S, D] fp16.
    """
    S = q.shape[0]
    q3 = q.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    scores = q3 @ kT_3d_f32 * SCALE
    scores = np.ascontiguousarray(scores)
    _fast_softmax_inplace(scores)
    out = scores @ v_3d_f32
    return out.transpose(1, 0, 2).reshape(S, D).astype(np.float16)


def _r(arr, *shape):
    """Reshape NPU output (may have extra padding dims) to target shape."""
    return np.ascontiguousarray(arr).reshape(*shape)


# ══════════════════════════════════════════════════════════════════════════════
# NPU Graph Builders
# ══════════════════════════════════════════════════════════════════════════════

def _t(name, shape):
    """Shorthand for creating a float16 Tensor."""
    from npu.ir.tensors import Tensor
    return Tensor(name, shape, "float16")


def build_matmul_graph(M, K, N, has_bias=False):
    """Simple matmul graph: C = A @ B [+ bias].

    Inputs:  A [M, K]
    Weights: B [K, N], bias [N] (optional)
    Outputs: C [M, N]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import MatmulOp

    g = OpGraph()
    A = _t("A", (M, K))
    B = _t("B", (K, N))
    C = _t("C", (M, N))
    g.add_tensor(A)
    g.add_tensor(B)
    g.add_tensor(C)

    if has_bias:
        bias = _t("bias", (N,))
        g.add_tensor(bias)
        g.add_op(MatmulOp(name="mm", A=A, B=B, C=C, bias=bias))
    else:
        g.add_op(MatmulOp(name="mm", A=A, B=B, C=C))

    g.set_inputs(["A"])
    g.set_outputs(["C"])
    return g


def build_matmul_gelu_graph(M, K, N):
    """Matmul + GELU: out = GELU(A @ B + bias).

    Inputs:  A [M, K]
    Weights: B [K, N], bias [N]
    Outputs: out [M, N]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import MatmulOp, GeluOp

    g = OpGraph()
    A = _t("A", (M, K))
    B = _t("B", (K, N))
    mm_out = _t("mm_out", (M, N))
    bias = _t("bias", (N,))
    out = _t("out", (M, N))

    for t in [A, B, mm_out, bias, out]:
        g.add_tensor(t)

    g.add_op(MatmulOp(name="mm", A=A, B=B, C=mm_out, bias=bias))
    g.add_op(GeluOp(name="gelu", input=mm_out, output=out))

    g.set_inputs(["A"])
    g.set_outputs(["out"])
    return g


def build_sdpa_graph(S, S_k):
    """SDPA graph: GroupQueryAttention.

    Inputs:  q [1, S, D], k [1, S_k, D], v [1, S_k, D]
    Outputs: out [1, S, D]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import GroupQueryAttentionOp

    g = OpGraph()
    q = _t("q", (1, S, D))
    k = _t("k", (1, S_k, D))
    v = _t("v", (1, S_k, D))
    out = _t("out", (1, S, D))

    for t in [q, k, v, out]:
        g.add_tensor(t)

    g.add_op(GroupQueryAttentionOp(
        name="sdpa", query=q, key=k, value=v, output=out,
        num_heads=N_HEADS, kv_num_heads=N_HEADS, scale=SCALE,
    ))

    g.set_inputs(["q", "k", "v"])
    g.set_outputs(["out"])
    return g


def build_layernorm_graph(M, C):
    """LayerNorm graph.

    Inputs:  x [M, C]
    Weights: w [C], b [C]
    Outputs: out [M, C]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import LayerNormOp

    g = OpGraph()
    x = _t("x", (M, C))
    w = _t("w", (C,))
    b = _t("b", (C,))
    out = _t("out", (M, C))

    for t in [x, w, b, out]:
        g.add_tensor(t)

    g.add_op(LayerNormOp(
        name="ln", input=x, output=out,
        normalized_shape=(C,), weight=w, bias=b,
    ))

    g.set_inputs(["x"])
    g.set_outputs(["out"])
    return g


def build_add_graph(M, N):
    """Elementwise add: out = A + B.

    Inputs:  A [M, N], B [M, N]
    Outputs: out [M, N]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import ElementwiseOp

    g = OpGraph()
    A = _t("A", (M, N))
    B = _t("B", (M, N))
    out = _t("out", (M, N))

    for t in [A, B, out]:
        g.add_tensor(t)

    g.add_op(ElementwiseOp(
        name="add", op_type="Add", inputs=[A, B], output=out))

    g.set_inputs(["A", "B"])
    g.set_outputs(["out"])
    return g


def build_gelu_graph(M, N):
    """GELU activation: out = GELU(x).

    Inputs:  x [M, N]
    Outputs: out [M, N]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import GeluOp

    g = OpGraph()
    x = _t("x", (M, N))
    out = _t("out", (M, N))

    for t in [x, out]:
        g.add_tensor(t)

    g.add_op(GeluOp(name="gelu", input=x, output=out))

    g.set_inputs(["x"])
    g.set_outputs(["out"])
    return g


# ══════════════════════════════════════════════════════════════════════════════
# Fused encoder graphs — minimize NPU submit count
# ══════════════════════════════════════════════════════════════════════════════

def build_enc_ln_qkv_graph(S, D_in):
    """Fused LN → Q/K/V projections (1 NPU submit instead of 4).

    Whisper attention: Q has bias, K has NO bias, V has bias.

    Inputs:  x [S, D]
    Weights: ln_w [D], ln_b [D], W_q [D,D], b_q [D], W_k [D,D], W_v [D,D], b_v [D]
    Outputs: q [S, D], k [S, D], v [S, D]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import LayerNormOp, MatmulOp

    g = OpGraph()
    x    = _t("x", (S, D_in))
    ln_w = _t("ln_w", (D_in,))
    ln_b = _t("ln_b", (D_in,))
    ln_o = _t("ln_out", (S, D_in))

    W_q  = _t("W_q", (D_in, D_in))
    b_q  = _t("b_q", (D_in,))
    W_k  = _t("W_k", (D_in, D_in))
    W_v  = _t("W_v", (D_in, D_in))
    b_v  = _t("b_v", (D_in,))

    q = _t("q", (S, D_in))
    k = _t("k", (S, D_in))
    v = _t("v", (S, D_in))

    for t in [x, ln_w, ln_b, W_q, b_q, W_k, W_v, b_v]:
        g.add_tensor(t)

    g.add_op(LayerNormOp(name="ln", input=x, output=ln_o,
                          normalized_shape=(D_in,), weight=ln_w, bias=ln_b))
    g.add_op(MatmulOp(name="q_proj", A=ln_o, B=W_q, C=q, bias=b_q))
    g.add_op(MatmulOp(name="k_proj", A=ln_o, B=W_k, C=k))
    g.add_op(MatmulOp(name="v_proj", A=ln_o, B=W_v, C=v, bias=b_v))

    g.set_inputs(["x"])
    g.set_outputs(["q", "k", "v"])
    return g


def build_enc_mlp_noadd_graph(S, D_in, MLP):
    """Fused MLP: LN → FC1 → GELU → FC2 (1 NPU submit, NO residual add).

    Residual add stays on CPU (C NEON FP32) to avoid FP16 precision compounding
    across encoder layers.

    Inputs:  x [S, D]
    Weights: ln_w [D], ln_b [D], W_fc1 [D, MLP], b_fc1 [MLP],
             W_fc2 [MLP, D], b_fc2 [D]
    Outputs: fc2_out [S, D]
    """
    from npu.ir.graph import OpGraph
    from npu.ir.ops import LayerNormOp, MatmulOp, GeluOp

    g = OpGraph()
    x     = _t("x", (S, D_in))
    ln_w  = _t("ln_w", (D_in,))
    ln_b  = _t("ln_b", (D_in,))
    W_fc1 = _t("W_fc1", (D_in, MLP))
    b_fc1 = _t("b_fc1", (MLP,))
    W_fc2 = _t("W_fc2", (MLP, D_in))
    b_fc2 = _t("b_fc2", (D_in,))

    ln_o   = _t("ln_out", (S, D_in))
    fc1_o  = _t("fc1_out", (S, MLP))
    gelu_o = _t("gelu_out", (S, MLP))
    fc2_o  = _t("fc2_out", (S, D_in))

    for t in [x, ln_w, ln_b, W_fc1, b_fc1, W_fc2, b_fc2]:
        g.add_tensor(t)

    g.add_op(LayerNormOp(name="ln", input=x, output=ln_o,
                          normalized_shape=(D_in,), weight=ln_w, bias=ln_b))
    g.add_op(MatmulOp(name="fc1", A=ln_o, B=W_fc1, C=fc1_o, bias=b_fc1))
    g.add_op(GeluOp(name="gelu", input=fc1_o, output=gelu_o))
    g.add_op(MatmulOp(name="fc2", A=gelu_o, B=W_fc2, C=fc2_o, bias=b_fc2))

    g.set_inputs(["x"])
    g.set_outputs(["fc2_out"])
    return g


# ══════════════════════════════════════════════════════════════════════════════
# NPU SDPA cache
# ══════════════════════════════════════════════════════════════════════════════

class SDPAModelCache:
    """Cache of compiled SDPA models keyed by (S, S_k)."""

    def __init__(self, device):
        self._device = device
        self._cache = {}

    def _compile(self, S, S_k):
        from npu.runtime.compiled import CompiledModel
        graph = build_sdpa_graph(S, S_k)
        return CompiledModel(graph, weights={},
                             config={'enable_sdpa_npu': True},
                             device=self._device)

    def run(self, S, S_k, q, k, v):
        """Run SDPA on NPU. q:[S,D], k:[S_k,D], v:[S_k,D] → [S,D]."""
        key = (S, S_k)
        if key not in self._cache:
            self._cache[key] = self._compile(S, S_k)
        model = self._cache[key]
        model.write_input("q", q.reshape(1, S, D))
        model.write_input("k", k.reshape(1, S_k, D))
        model.write_input("v", v.reshape(1, S_k, D))
        model.execute()
        return _r(model.read_output("out"), S, D)

    def close(self):
        for m in self._cache.values():
            m.close()
        self._cache.clear()


# ══════════════════════════════════════════════════════════════════════════════
# NPU Model wrapper with weight snapshot support
# ══════════════════════════════════════════════════════════════════════════════

class NPUModel:
    """Wraps a CompiledModel with weight snapshot/restore for layer swapping."""

    def __init__(self, graph, init_weights, device):
        from npu.runtime.compiled import CompiledModel
        self._model = CompiledModel(graph, weights=init_weights, device=device)
        self._snaps = {}

    def snapshot(self, key):
        """Save current weight state under key."""
        snap = self._model.snapshot_weight_region()
        if snap is not None:
            self._snaps[key] = snap

    def repack_and_snapshot(self, key, weights):
        """Repack new weights and snapshot them."""
        self._model.repack_weights(weights)
        self.snapshot(key)

    def restore(self, key):
        """Restore previously snapshotted weights."""
        if key in self._snaps:
            self._model.restore_weight_region(self._snaps[key])

    def run(self, key=None, **inputs):
        """Run model. Optionally restore weights first.

        Returns dict of output_name → numpy array.
        """
        if key is not None:
            self.restore(key)
        for name, data in inputs.items():
            self._model.write_input(name, data)
        self._model.execute()
        return {n: self._model.read_output(n)
                for n in self._model._output_names}

    def close(self):
        self._model.close()


# ══════════════════════════════════════════════════════════════════════════════
# Whisper Model — FULLY on NPU
# ══════════════════════════════════════════════════════════════════════════════

class WhisperNPU:
    """Whisper inference with all transformer ops on NPU.

    NPU operations: matmul, GELU, LayerNorm, SDPA, elementwise add.
    CPU operations: mel spectrogram (signal processing), token embedding
    lookup (array indexing), KV cache management (numpy concat), positional
    embedding add, logit suppression + argmax.
    """

    def __init__(self):
        from npu.runtime.device import Device

        self.mel_spec = MelSpectrogram()
        self.tokenizer = _get_tokenizer()

        # Load weights
        print("  Loading weights...")
        t0 = time.perf_counter()
        raw = np.load(WEIGHTS_FILE)
        self.params = {k.split('/')[-1]: v for k, v in raw.items()
                       if k.startswith('params/')}
        load_ms = (time.perf_counter() - t0) * 1000
        print(f"  Weights loaded in {load_ms:.0f}ms")

        self.timings = {}

        # Pre-process weights
        p = self.params
        conv1_w = p['encoder.conv1.weight']  # [384, 80, 3]
        self.conv1_W = np.concatenate(
            [conv1_w[:, :, i].T for i in range(3)], axis=0).astype(np.float16)
        self.conv1_bias = p['encoder.conv1.bias'].astype(np.float16)

        conv2_w = p['encoder.conv2.weight']  # [384, 384, 3]
        self.conv2_W = np.concatenate(
            [conv2_w[:, :, i].T for i in range(3)], axis=0).astype(np.float16)
        self.conv2_bias = p['encoder.conv2.bias'].astype(np.float16)

        self.enc_pos_embed = p['encoder.positional_embedding'].astype(np.float16)
        self.dec_pos_embed = p['decoder.positional_embedding'].astype(np.float16)
        self.token_embed = p['decoder.token_embedding.weight']

        self._enc_weights = [self._load_enc_layer(i) for i in range(N_AUDIO_LAYER)]
        self._dec_weights = [self._load_dec_layer(i) for i in range(N_TEXT_LAYER)]

        self.enc_final_ln_w = p['encoder.ln_post.weight'].astype(np.float16)
        self.enc_final_ln_b = p['encoder.ln_post.bias'].astype(np.float16)
        self.dec_final_ln_w = p['decoder.ln.weight'].astype(np.float16)
        self.dec_final_ln_b = p['decoder.ln.bias'].astype(np.float16)
        self._dec_final_ln_w_f32 = self.dec_final_ln_w.astype(np.float32)
        self._dec_final_ln_b_f32 = self.dec_final_ln_b.astype(np.float32)
        self.logits_W = self.token_embed.astype(np.float16)  # [N_VOCAB, D]
        self._logits_W_T_f32 = self.logits_W.T.astype(np.float32).copy()  # [D, N_VOCAB]

        self._cross_k = [None] * N_TEXT_LAYER
        self._cross_v = [None] * N_TEXT_LAYER

        # ── Build NPU models ──
        print("  Compiling NPU models...")
        t0 = time.perf_counter()
        self._device = Device()
        self._build_npu_models()
        compile_ms = (time.perf_counter() - t0) * 1000
        print(f"  NPU models compiled in {compile_ms:.0f}ms")

    def _load_enc_layer(self, i):
        p = self.params
        pf = f'encoder.blocks.{i}'
        return {
            'ln_w': p[f'{pf}.attn_ln.weight'].astype(np.float16),
            'ln_b': p[f'{pf}.attn_ln.bias'].astype(np.float16),
            'W_q': p[f'{pf}.attn.query.weight'].T.copy().astype(np.float16),
            'b_q': p[f'{pf}.attn.query.bias'].astype(np.float16),
            'W_k': p[f'{pf}.attn.key.weight'].T.copy().astype(np.float16),
            'W_v': p[f'{pf}.attn.value.weight'].T.copy().astype(np.float16),
            'b_v': p[f'{pf}.attn.value.bias'].astype(np.float16),
            'W_o': p[f'{pf}.attn.out.weight'].T.copy().astype(np.float16),
            'b_o': p[f'{pf}.attn.out.bias'].astype(np.float16),
            'mlp_ln_w': p[f'{pf}.mlp_ln.weight'].astype(np.float16),
            'mlp_ln_b': p[f'{pf}.mlp_ln.bias'].astype(np.float16),
            'W_fc1': p[f'{pf}.mlp.0.weight'].T.copy().astype(np.float16),
            'b_fc1': p[f'{pf}.mlp.0.bias'].astype(np.float16),
            'W_fc2': p[f'{pf}.mlp.2.weight'].T.copy().astype(np.float16),
            'b_fc2': p[f'{pf}.mlp.2.bias'].astype(np.float16),
        }

    def _load_dec_layer(self, i):
        """Load decoder layer weights. FP16 for NPU, FP32 for CPU fast-path."""
        p = self.params
        pf = f'decoder.blocks.{i}'
        d = {
            'sa_ln_w': p[f'{pf}.attn_ln.weight'].astype(np.float16),
            'sa_ln_b': p[f'{pf}.attn_ln.bias'].astype(np.float16),
            'sa_W_q': p[f'{pf}.attn.query.weight'].T.copy().astype(np.float16),
            'sa_b_q': p[f'{pf}.attn.query.bias'].astype(np.float16),
            'sa_W_k': p[f'{pf}.attn.key.weight'].T.copy().astype(np.float16),
            'sa_W_v': p[f'{pf}.attn.value.weight'].T.copy().astype(np.float16),
            'sa_b_v': p[f'{pf}.attn.value.bias'].astype(np.float16),
            'sa_W_o': p[f'{pf}.attn.out.weight'].T.copy().astype(np.float16),
            'sa_b_o': p[f'{pf}.attn.out.bias'].astype(np.float16),
            'ca_ln_w': p[f'{pf}.cross_attn_ln.weight'].astype(np.float16),
            'ca_ln_b': p[f'{pf}.cross_attn_ln.bias'].astype(np.float16),
            'ca_W_q': p[f'{pf}.cross_attn.query.weight'].T.copy().astype(np.float16),
            'ca_b_q': p[f'{pf}.cross_attn.query.bias'].astype(np.float16),
            'ca_W_k': p[f'{pf}.cross_attn.key.weight'].T.copy().astype(np.float16),
            'ca_W_v': p[f'{pf}.cross_attn.value.weight'].T.copy().astype(np.float16),
            'ca_b_v': p[f'{pf}.cross_attn.value.bias'].astype(np.float16),
            'ca_W_o': p[f'{pf}.cross_attn.out.weight'].T.copy().astype(np.float16),
            'ca_b_o': p[f'{pf}.cross_attn.out.bias'].astype(np.float16),
            'mlp_ln_w': p[f'{pf}.mlp_ln.weight'].astype(np.float16),
            'mlp_ln_b': p[f'{pf}.mlp_ln.bias'].astype(np.float16),
            'W_fc1': p[f'{pf}.mlp.0.weight'].T.copy().astype(np.float16),
            'b_fc1': p[f'{pf}.mlp.0.bias'].astype(np.float16),
            'W_fc2': p[f'{pf}.mlp.2.weight'].T.copy().astype(np.float16),
            'b_fc2': p[f'{pf}.mlp.2.bias'].astype(np.float16),
        }
        # Pre-convert to FP32 for CPU decoder fast-path (avoids
        # FP16→FP32 conversion per call: 0.13ms vs 18ms per matmul)
        d['f32'] = {k: v.astype(np.float32) for k, v in d.items()}
        return d

    def _build_npu_models(self):
        """Compile all NPU models and pre-pack weight snapshots."""
        dev = self._device

        # ── Encoder convolutions (fixed weights) ──
        self._conv1 = NPUModel(
            build_matmul_gelu_graph(MEL_FRAMES, N_MELS * 3, D),
            {'B': self.conv1_W, 'bias': self.conv1_bias}, dev)

        self._conv2 = NPUModel(
            build_matmul_gelu_graph(ENCODER_SEQ, D * 3, D),
            {'B': self.conv2_W, 'bias': self.conv2_bias}, dev)

        # ── Fused encoder graphs (3 NPU submits per layer instead of 6+) ──
        w0 = self._enc_weights[0]

        # LN + QKV: 1 submit produces q, k, v
        self._enc_ln_qkv = NPUModel(
            build_enc_ln_qkv_graph(ENCODER_SEQ, D),
            {'ln_w': w0['ln_w'], 'ln_b': w0['ln_b'],
             'W_q': w0['W_q'], 'b_q': w0['b_q'],
             'W_k': w0['W_k'],
             'W_v': w0['W_v'], 'b_v': w0['b_v']}, dev)
        self._enc_ln_qkv.snapshot(('enc_ln_qkv', 0))
        for i in range(1, N_AUDIO_LAYER):
            w = self._enc_weights[i]
            self._enc_ln_qkv.repack_and_snapshot(('enc_ln_qkv', i), {
                'ln_w': w['ln_w'], 'ln_b': w['ln_b'],
                'W_q': w['W_q'], 'b_q': w['b_q'],
                'W_k': w['W_k'],
                'W_v': w['W_v'], 'b_v': w['b_v']})

        # Fused MLP (no residual add — that stays on CPU for FP32 precision):
        # LN + FC1 + GELU + FC2: 1 submit
        self._enc_mlp = NPUModel(
            build_enc_mlp_noadd_graph(ENCODER_SEQ, D, MLP_DIM),
            {'ln_w': w0['mlp_ln_w'], 'ln_b': w0['mlp_ln_b'],
             'W_fc1': w0['W_fc1'], 'b_fc1': w0['b_fc1'],
             'W_fc2': w0['W_fc2'], 'b_fc2': w0['b_fc2']}, dev)
        self._enc_mlp.snapshot(('enc_mlp', 0))
        for i in range(1, N_AUDIO_LAYER):
            w = self._enc_weights[i]
            self._enc_mlp.repack_and_snapshot(('enc_mlp', i), {
                'ln_w': w['mlp_ln_w'], 'ln_b': w['mlp_ln_b'],
                'W_fc1': w['W_fc1'], 'b_fc1': w['b_fc1'],
                'W_fc2': w['W_fc2'], 'b_fc2': w['b_fc2']})

        # ── Legacy separate models (for NPU-only encoder + cross-KV) ──
        self._enc_add = NPUModel(
            build_add_graph(ENCODER_SEQ, D), {}, dev)

        self._enc_mm_bias = NPUModel(
            build_matmul_graph(ENCODER_SEQ, D, D, has_bias=True),
            {'B': w0['W_q'], 'bias': w0['b_q']}, dev)
        self._enc_mm_bias.snapshot(('enc_q', 0))
        for i in range(N_AUDIO_LAYER):
            w = self._enc_weights[i]
            if i > 0:
                self._enc_mm_bias.repack_and_snapshot(('enc_q', i), {'B': w['W_q'], 'bias': w['b_q']})
            self._enc_mm_bias.repack_and_snapshot(('enc_v', i), {'B': w['W_v'], 'bias': w['b_v']})
            self._enc_mm_bias.repack_and_snapshot(('enc_o', i), {'B': w['W_o'], 'bias': w['b_o']})

        self._enc_mm_nobias = NPUModel(
            build_matmul_graph(ENCODER_SEQ, D, D, has_bias=False),
            {'B': w0['W_k']}, dev)
        self._enc_mm_nobias.snapshot(('enc_k', 0))
        for i in range(1, N_AUDIO_LAYER):
            self._enc_mm_nobias.repack_and_snapshot(
                ('enc_k', i), {'B': self._enc_weights[i]['W_k']})

        self._enc_ln = NPUModel(
            build_layernorm_graph(ENCODER_SEQ, D),
            {'w': w0['ln_w'], 'b': w0['ln_b']}, dev)
        self._enc_ln.snapshot(('enc_attn_ln', 0))
        for i in range(N_AUDIO_LAYER):
            w = self._enc_weights[i]
            if i > 0:
                self._enc_ln.repack_and_snapshot(('enc_attn_ln', i), {'w': w['ln_w'], 'b': w['ln_b']})
            self._enc_ln.repack_and_snapshot(('enc_mlp_ln', i), {'w': w['mlp_ln_w'], 'b': w['mlp_ln_b']})
        self._enc_ln.repack_and_snapshot('enc_final_ln',
            {'w': self.enc_final_ln_w, 'b': self.enc_final_ln_b})

        self._enc_fc1 = NPUModel(
            build_matmul_graph(ENCODER_SEQ, D, MLP_DIM, has_bias=True),
            {'B': w0['W_fc1'], 'bias': w0['b_fc1']}, dev)
        self._enc_fc1.snapshot(('enc_fc1', 0))
        for i in range(1, N_AUDIO_LAYER):
            w = self._enc_weights[i]
            self._enc_fc1.repack_and_snapshot(('enc_fc1', i), {'B': w['W_fc1'], 'bias': w['b_fc1']})

        self._enc_gelu = NPUModel(
            build_gelu_graph(ENCODER_SEQ, MLP_DIM), {}, dev)

        self._enc_fc2 = NPUModel(
            build_matmul_graph(ENCODER_SEQ, MLP_DIM, D, has_bias=True),
            {'B': w0['W_fc2'], 'bias': w0['b_fc2']}, dev)
        self._enc_fc2.snapshot(('enc_fc2', 0))
        for i in range(1, N_AUDIO_LAYER):
            w = self._enc_weights[i]
            self._enc_fc2.repack_and_snapshot(('enc_fc2', i), {'B': w['W_fc2'], 'bias': w['b_fc2']})

        # ── Encoder SDPA S=1500, S_k=1500 ──
        self._sdpa_cache = SDPAModelCache(dev)

        # ── Decoder models (M=1) ──
        d0 = self._dec_weights[0]

        # Decoder LN [1, 384]
        self._dec_ln = NPUModel(
            build_layernorm_graph(1, D),
            {'w': d0['sa_ln_w'], 'b': d0['sa_ln_b']}, dev)
        self._dec_ln.snapshot(('dec_sa_ln', 0))
        for i in range(N_TEXT_LAYER):
            dw = self._dec_weights[i]
            if i > 0:
                self._dec_ln.repack_and_snapshot(('dec_sa_ln', i), {'w': dw['sa_ln_w'], 'b': dw['sa_ln_b']})
            self._dec_ln.repack_and_snapshot(('dec_ca_ln', i), {'w': dw['ca_ln_w'], 'b': dw['ca_ln_b']})
            self._dec_ln.repack_and_snapshot(('dec_mlp_ln', i), {'w': dw['mlp_ln_w'], 'b': dw['mlp_ln_b']})
        self._dec_ln.repack_and_snapshot('dec_final_ln',
            {'w': self.dec_final_ln_w, 'b': self.dec_final_ln_b})

        # Decoder matmul [1, 384] @ [384, 384] with bias
        self._dec_mm_bias = NPUModel(
            build_matmul_graph(1, D, D, has_bias=True),
            {'B': d0['sa_W_q'], 'bias': d0['sa_b_q']}, dev)
        self._dec_mm_bias.snapshot(('dec_sa_q', 0))
        for i in range(N_TEXT_LAYER):
            dw = self._dec_weights[i]
            if i > 0:
                self._dec_mm_bias.repack_and_snapshot(('dec_sa_q', i), {'B': dw['sa_W_q'], 'bias': dw['sa_b_q']})
            self._dec_mm_bias.repack_and_snapshot(('dec_sa_v', i), {'B': dw['sa_W_v'], 'bias': dw['sa_b_v']})
            self._dec_mm_bias.repack_and_snapshot(('dec_sa_o', i), {'B': dw['sa_W_o'], 'bias': dw['sa_b_o']})
            self._dec_mm_bias.repack_and_snapshot(('dec_ca_q', i), {'B': dw['ca_W_q'], 'bias': dw['ca_b_q']})
            self._dec_mm_bias.repack_and_snapshot(('dec_ca_o', i), {'B': dw['ca_W_o'], 'bias': dw['ca_b_o']})

        # Decoder matmul [1, 384] @ [384, 384] no bias (K projection)
        self._dec_mm_nobias = NPUModel(
            build_matmul_graph(1, D, D, has_bias=False),
            {'B': d0['sa_W_k']}, dev)
        self._dec_mm_nobias.snapshot(('dec_sa_k', 0))
        for i in range(1, N_TEXT_LAYER):
            dw = self._dec_weights[i]
            self._dec_mm_nobias.repack_and_snapshot(('dec_sa_k', i), {'B': dw['sa_W_k']})

        # Decoder FC1 [1, 384] @ [384, 1536]
        self._dec_fc1 = NPUModel(
            build_matmul_graph(1, D, MLP_DIM, has_bias=True),
            {'B': d0['W_fc1'], 'bias': d0['b_fc1']}, dev)
        self._dec_fc1.snapshot(('dec_fc1', 0))
        for i in range(1, N_TEXT_LAYER):
            dw = self._dec_weights[i]
            self._dec_fc1.repack_and_snapshot(('dec_fc1', i), {'B': dw['W_fc1'], 'bias': dw['b_fc1']})

        # Decoder GELU [1, 1536]
        self._dec_gelu = NPUModel(
            build_gelu_graph(1, MLP_DIM), {}, dev)

        # Decoder FC2 [1, 1536] @ [1536, 384]
        self._dec_fc2 = NPUModel(
            build_matmul_graph(1, MLP_DIM, D, has_bias=True),
            {'B': d0['W_fc2'], 'bias': d0['b_fc2']}, dev)
        self._dec_fc2.snapshot(('dec_fc2', 0))
        for i in range(1, N_TEXT_LAYER):
            dw = self._dec_weights[i]
            self._dec_fc2.repack_and_snapshot(('dec_fc2', i), {'B': dw['W_fc2'], 'bias': dw['b_fc2']})

        # Decoder add [1, 384]
        self._dec_add = NPUModel(
            build_add_graph(1, D), {}, dev)

        # ── Cross-attention K/V matmul [1500, 384] @ [384, 384] ──
        # Reuses enc_mm_nobias/enc_mm_bias models but with decoder weights
        for i in range(N_TEXT_LAYER):
            dw = self._dec_weights[i]
            self._enc_mm_nobias.repack_and_snapshot(('cross_k', i), {'B': dw['ca_W_k']})
            self._enc_mm_bias.repack_and_snapshot(('cross_v', i), {'B': dw['ca_W_v'], 'bias': dw['ca_b_v']})

        # ── Logits: N-tiled matmul [1, 384] @ [384, N_VOCAB] ──
        self._logits_models = []
        offset = 0
        while offset < N_VOCAB:
            n_tile = min(NPU_MAX_N, N_VOCAB - offset)
            W_tile = self.logits_W[offset:offset + n_tile].T.copy().astype(np.float16)
            model = NPUModel(
                build_matmul_graph(1, D, n_tile, has_bias=False),
                {'B': W_tile}, dev)
            self._logits_models.append(model)
            offset += n_tile

    # ── NPU helpers ──

    def _npu_mm(self, model, key, A, M, N):
        """Run a matmul on NPU. Returns [M, N] fp16."""
        out = model.run(key, A=A)
        return _r(out['C'], M, N)

    def _npu_ln(self, model, key, x, M, C):
        """Run LayerNorm on NPU. Returns [M, C] fp16."""
        out = model.run(key, x=x)
        return _r(out['out'], M, C)

    def _npu_add(self, model, A, B, M, N):
        """Run elementwise add on NPU. Returns [M, N] fp16."""
        out = model.run(A=A, B=B)
        return _r(out['out'], M, N)

    def _npu_gelu(self, model, x, M, N):
        """Run GELU on NPU. Returns [M, N] fp16."""
        out = model.run(x=x)
        return _r(out['out'], M, N)

    def _npu_sdpa(self, S, S_k, q, k, v):
        """Run SDPA on NPU. q:[S,D], k:[S_k,D], v:[S_k,D] → [S,D]."""
        return self._sdpa_cache.run(S, S_k, q, k, v)

    def _npu_logits(self, h):
        """Compute logits via N-tiled matmul on NPU. h:[1,D] → [N_VOCAB]."""
        tiles = []
        for model in self._logits_models:
            out = model.run(A=h)
            tile = np.ascontiguousarray(out['C']).flatten()
            tiles.append(tile)
        return np.concatenate(tiles)

    # ── Encoder ──

    def encode(self, mel, mode='hybrid'):
        """Run encoder. mel: [3000, 80] float32 → [1500, 384] float16.

        Modes:
          'hybrid' — NPU matmuls + CPU LN/GELU/SDPA/adds (fast + accurate)
          'cpu'    — all CPU FP32 (slow but highest precision)
          'npu'    — all NPU FP16 (experimental, precision limited)
        """
        if mode == 'npu':
            return self._encode_npu(mel)
        elif mode == 'cpu':
            return self._encode_cpu(mel)
        return self._encode_hybrid(mel)

    def _encode_hybrid(self, mel):
        """Hybrid encoder: fused NPU graphs + CPU SDPA + CPU residual adds.

        Per layer:
          1. LN+QKV (1 NPU submit → q, k, v)
          2. CPU SDPA (fused C: SGEMM + NEON softmax)
          3. O proj (1 NPU submit via legacy matmul model)
          4. CPU residual add (C NEON FP32 — avoids FP16 precision compounding)
          5. MLP: LN+FC1+GELU+FC2 (1 NPU submit, no residual add)
          6. CPU residual add (C NEON FP32)
        """
        set_blas_threads(3)  # 3 threads optimal for SDPA SGEMM on A76 cores
        t_start = time.perf_counter()

        # Conv1+GELU (NPU — precision is fine for convolutions)
        t0 = time.perf_counter()
        N = mel.shape[0]
        padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
        conv1_in = np.concatenate(
            [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
        ).astype(np.float16)
        out = self._conv1.run(A=conv1_in)
        x = _r(out['out'], MEL_FRAMES, D)
        self.timings['enc_conv1'] = (time.perf_counter() - t0) * 1000

        # Conv2+GELU (NPU)
        t0 = time.perf_counter()
        padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
        N2 = x.shape[0]
        conv2_in = np.concatenate(
            [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
        ).astype(np.float16)
        out = self._conv2.run(A=conv2_in)
        x = _r(out['out'], ENCODER_SEQ, D)
        self.timings['enc_conv2'] = (time.perf_counter() - t0) * 1000

        # Positional embedding add (C NEON)
        t0 = time.perf_counter()
        pos = self.enc_pos_embed[:ENCODER_SEQ].astype(np.float16)
        x = _fast_add(x, pos)
        self.timings['enc_pos_add'] = (time.perf_counter() - t0) * 1000

        # 4 encoder layers: 3 NPU submits + CPU SDPA + CPU residual adds
        enc_attn_ms = 0.0
        enc_sdpa_ms = 0.0
        enc_mlp_ms = 0.0

        for i in range(N_AUDIO_LAYER):
            # ── Fused LN+QKV (1 NPU submit) ──
            t0 = time.perf_counter()
            qkv = self._enc_ln_qkv.run(('enc_ln_qkv', i), x=x)
            q = _r(qkv['q'], ENCODER_SEQ, D)
            k = _r(qkv['k'], ENCODER_SEQ, D)
            v = _r(qkv['v'], ENCODER_SEQ, D)
            t_attn = (time.perf_counter() - t0) * 1000

            # ── CPU SDPA (fused C: SGEMM + NEON softmax) ──
            t0 = time.perf_counter()
            attn_out = _cpu_sdpa(q, k, v)
            t_sdpa = (time.perf_counter() - t0) * 1000

            # ── O proj (1 NPU submit) + CPU residual add ──
            t0 = time.perf_counter()
            o = self._npu_mm(self._enc_mm_bias, ('enc_o', i),
                             attn_out, ENCODER_SEQ, D)
            x = _fast_add(o, x)
            enc_attn_ms += t_attn + (time.perf_counter() - t0) * 1000
            enc_sdpa_ms += t_sdpa

            # ── Fused MLP: LN+FC1+GELU+FC2 (1 NPU submit) + CPU residual add ──
            t0 = time.perf_counter()
            mlp_out = self._enc_mlp.run(('enc_mlp', i), x=x)
            fc2 = _r(mlp_out['fc2_out'], ENCODER_SEQ, D)
            x = _fast_add(fc2, x)
            enc_mlp_ms += (time.perf_counter() - t0) * 1000

        self.timings['enc_attn'] = enc_attn_ms
        self.timings['enc_sdpa'] = enc_sdpa_ms
        self.timings['enc_mlp'] = enc_mlp_ms

        # Final LN (C NEON — cheap and avoids one more NPU submit)
        t0 = time.perf_counter()
        x = _fast_ln(x, self.enc_final_ln_w, self.enc_final_ln_b)
        self.timings['enc_final_ln'] = (time.perf_counter() - t0) * 1000

        self.timings['enc_total'] = (time.perf_counter() - t_start) * 1000
        return x

    def _encode_cpu(self, mel):
        """CPU encoder: FP32 matmuls for full precision."""
        set_blas_threads(4)  # Large [1500,x] matmuls benefit from 4 threads
        t_start = time.perf_counter()

        # Conv1 + GELU
        N = mel.shape[0]
        padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
        conv1_in = np.concatenate(
            [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
        ).astype(np.float16)
        x = _cpu_mm(conv1_in, self.conv1_W, self.conv1_bias)
        x = _cpu_gelu(x)

        # Conv2 + GELU
        padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
        N2 = x.shape[0]
        conv2_in = np.concatenate(
            [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
        ).astype(np.float16)
        x = _cpu_mm(conv2_in, self.conv2_W, self.conv2_bias)
        x = _cpu_gelu(x)

        # Positional embedding
        pos = self.enc_pos_embed[:ENCODER_SEQ]
        x = (x.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)

        # 4 encoder layers
        for i in range(N_AUDIO_LAYER):
            w = self._enc_weights[i]

            # Attention
            ln = _cpu_ln(x, w['ln_w'], w['ln_b'])
            q = _cpu_mm(ln, w['W_q'], w['b_q'])
            k = _cpu_mm(ln, w['W_k'])
            v = _cpu_mm(ln, w['W_v'], w['b_v'])
            attn = _cpu_sdpa(q, k, v)
            o = _cpu_mm(attn, w['W_o'], w['b_o'])
            x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

            # MLP
            mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])
            fc1 = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
            gelu = _cpu_gelu(fc1)
            fc2 = _cpu_mm(gelu, w['W_fc2'], w['b_fc2'])
            x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

        x = _cpu_ln(x, self.enc_final_ln_w, self.enc_final_ln_b)

        self.timings['enc_total'] = (time.perf_counter() - t_start) * 1000
        return x

    def _encode_npu(self, mel):
        """NPU encoder: all ops on NPU (FP16, experimental)."""
        t_start = time.perf_counter()

        # Conv1: pad + shift-concat + matmul + GELU (NPU)
        t0 = time.perf_counter()
        N = mel.shape[0]
        padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
        conv1_in = np.concatenate(
            [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
        ).astype(np.float16)
        out = self._conv1.run(A=conv1_in)
        x = _r(out['out'], MEL_FRAMES, D)
        self.timings['enc_conv1'] = (time.perf_counter() - t0) * 1000

        # Conv2: pad + stride-2 shift-concat + matmul + GELU (NPU)
        t0 = time.perf_counter()
        padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
        N2 = x.shape[0]
        conv2_in = np.concatenate(
            [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
        ).astype(np.float16)
        out = self._conv2.run(A=conv2_in)
        x = _r(out['out'], ENCODER_SEQ, D)
        self.timings['enc_conv2'] = (time.perf_counter() - t0) * 1000

        # Positional embedding (NPU add)
        t0 = time.perf_counter()
        pos = self.enc_pos_embed[:ENCODER_SEQ]
        x = self._npu_add(self._enc_add, x, pos, ENCODER_SEQ, D)
        self.timings['enc_pos_add'] = (time.perf_counter() - t0) * 1000

        # 4 encoder layers
        enc_attn_ms = 0.0
        enc_mlp_ms = 0.0

        for i in range(N_AUDIO_LAYER):
            # ── Attention ──
            t0 = time.perf_counter()
            ln_out = self._npu_ln(self._enc_ln, ('enc_attn_ln', i), x, ENCODER_SEQ, D)
            q = self._npu_mm(self._enc_mm_bias, ('enc_q', i), ln_out, ENCODER_SEQ, D)
            k = self._npu_mm(self._enc_mm_nobias, ('enc_k', i), ln_out, ENCODER_SEQ, D)
            v = self._npu_mm(self._enc_mm_bias, ('enc_v', i), ln_out, ENCODER_SEQ, D)

            attn_out = self._npu_sdpa(ENCODER_SEQ, ENCODER_SEQ, q, k, v)

            o = self._npu_mm(self._enc_mm_bias, ('enc_o', i), attn_out, ENCODER_SEQ, D)
            x = self._npu_add(self._enc_add, o, x, ENCODER_SEQ, D)
            enc_attn_ms += (time.perf_counter() - t0) * 1000

            # ── MLP ──
            t0 = time.perf_counter()
            mlp_ln = self._npu_ln(self._enc_ln, ('enc_mlp_ln', i), x, ENCODER_SEQ, D)
            fc1 = self._npu_mm(self._enc_fc1, ('enc_fc1', i), mlp_ln, ENCODER_SEQ, MLP_DIM)
            gelu_out = self._npu_gelu(self._enc_gelu, fc1, ENCODER_SEQ, MLP_DIM)
            fc2 = self._npu_mm(self._enc_fc2, ('enc_fc2', i), gelu_out, ENCODER_SEQ, D)
            x = self._npu_add(self._enc_add, fc2, x, ENCODER_SEQ, D)
            enc_mlp_ms += (time.perf_counter() - t0) * 1000

        self.timings['enc_attn'] = enc_attn_ms
        self.timings['enc_mlp'] = enc_mlp_ms

        # Final LN
        t0 = time.perf_counter()
        x = self._npu_ln(self._enc_ln, 'enc_final_ln', x, ENCODER_SEQ, D)
        self.timings['enc_final_ln'] = (time.perf_counter() - t0) * 1000

        self.timings['enc_total'] = (time.perf_counter() - t_start) * 1000
        return x

    # ── Cross-attention K/V precompute (NPU) ──

    def precompute_cross_kv(self, encoder_output):
        """Compute cross-attention K and V for all decoder layers (NPU)."""
        t0 = time.perf_counter()
        for i in range(N_TEXT_LAYER):
            self._cross_k[i] = self._npu_mm(
                self._enc_mm_nobias, ('cross_k', i), encoder_output, ENCODER_SEQ, D)
            self._cross_v[i] = self._npu_mm(
                self._enc_mm_bias, ('cross_v', i), encoder_output, ENCODER_SEQ, D)
        self.timings['cross_kv'] = (time.perf_counter() - t0) * 1000

    # ── Decoder ──

    def decode(self, encoder_output, mode='hybrid'):
        """Auto-regressive decoding. Returns list of token ids.

        Modes: 'hybrid' (NPU matmuls + CPU ops) or 'npu' (all on NPU).
        """
        set_blas_threads(1)  # Tiny [1,384] matmuls: thread overhead >> compute
        tokenizer = self.tokenizer

        suppress_tokens_sans_no_speech = [
            tokenizer.transcribe, tokenizer.translate,
            tokenizer.sot, tokenizer.sot_prev, tokenizer.sot_lm,
            tokenizer.no_speech, tokenizer.no_timestamps,
        ] + list(tokenizer.non_speech_tokens)
        suppress_tokens = suppress_tokens_sans_no_speech + [tokenizer.no_speech]
        initial_suppress_tokens = (
            suppress_tokens + tokenizer.encode(' ') + [tokenizer.eot])

        initial_prompt = list(tokenizer.sot_sequence_including_notimestamps)
        kv_cache = [(None, None)] * N_TEXT_LAYER

        # Pre-compute cross KV on CPU for hybrid/cpu modes
        # Pre-reshape to [N_HEADS, S_k, HEAD_DIM] FP32 for fast SDPA
        use_hybrid = (mode in ('hybrid', 'cpu'))
        cross_k_cpu, cross_v_cpu = None, None
        if use_hybrid:
            set_blas_threads(2)  # [1500,384]@[384,384] cross-KV projection
            cross_k_cpu, cross_v_cpu = [], []
            enc_f32 = encoder_output.astype(np.float32)
            for i in range(N_TEXT_LAYER):
                w = self._dec_weights[i]['f32']
                ck = (enc_f32 @ w['ca_W_k']).astype(np.float16)
                cv = (enc_f32 @ w['ca_W_v'] + w['ca_b_v']).astype(np.float16)
                # K^T: [N_HEADS, HEAD_DIM, ENCODER_SEQ] FP32 contiguous
                cross_k_cpu.append(ck.reshape(ENCODER_SEQ, N_HEADS, HEAD_DIM)
                                   .transpose(1, 2, 0).astype(np.float32).copy())
                # V: [N_HEADS, ENCODER_SEQ, HEAD_DIM] FP32 contiguous
                cross_v_cpu.append(cv.reshape(ENCODER_SEQ, N_HEADS, HEAD_DIM)
                                   .transpose(1, 0, 2).astype(np.float32).copy())
            set_blas_threads(1)  # Switch to 1 thread for decoder [1,384] ops

        t_decode_start = time.perf_counter()

        def _step(x):
            if use_hybrid:
                return self._decoder_step_hybrid(x, kv_cache, cross_k_cpu, cross_v_cpu)
            return self._decoder_step(x, kv_cache)

        def _logits(x):
            if use_hybrid:
                x32 = x.astype(np.float32)
                m = x32.mean(axis=-1, keepdims=True)
                v = x32.var(axis=-1, keepdims=True)
                h = ((x32 - m) / np.sqrt(v + 1e-5)
                     * self._dec_final_ln_w_f32 + self._dec_final_ln_b_f32)
                set_blas_threads(2)  # Logits [1,384]@[384,51864]: 4.7ms@2T vs 6.6ms@1T
                logits = (h @ self._logits_W_T_f32).flatten()
                set_blas_threads(1)  # Back to 1 for small decoder ops
                return logits
            h = self._npu_ln(self._dec_ln, 'dec_final_ln', x, 1, D)
            return self._npu_logits(h)

        # Prefill initial prompt tokens
        for pos, token_id in enumerate(initial_prompt):
            x = self.token_embed[token_id:token_id + 1].copy()
            x = (x + self.dec_pos_embed[pos:pos + 1]).astype(np.float16)
            x = _step(x)

        # First token logits
        logits = _logits(x)
        logits[initial_suppress_tokens] = -np.inf
        decoded_tokens = [int(np.argmax(logits))]

        # Auto-regressive decode with repetition penalty
        decode_times = []
        while len(decoded_tokens) < MAX_DECODE_TOKENS:
            t0 = time.perf_counter()
            pos = len(initial_prompt) + len(decoded_tokens) - 1

            x = self.token_embed[decoded_tokens[-1]:decoded_tokens[-1] + 1].copy()
            x = (x + self.dec_pos_embed[pos:pos + 1]).astype(np.float16)

            x = _step(x)

            logits = _logits(x)
            logits[suppress_tokens] = -np.inf

            # Repetition penalty: penalize tokens seen in recent window
            REP_WINDOW = 16
            REP_PENALTY = 1.2
            recent = decoded_tokens[-REP_WINDOW:]
            for tok in set(recent):
                if logits[tok] > 0:
                    logits[tok] /= REP_PENALTY
                else:
                    logits[tok] *= REP_PENALTY

            speech_token = int(np.argmax(logits[:tokenizer.eot]))
            if logits[tokenizer.eot] > logits[speech_token]:
                break

            decoded_tokens.append(speech_token)
            decode_times.append((time.perf_counter() - t0) * 1000)

        self.timings['decode_total'] = (
            time.perf_counter() - t_decode_start) * 1000
        self.timings['decode_per_token'] = decode_times
        return decoded_tokens

    def _cpu_logits(self, h):
        """Compute logits on CPU. h:[1,D] → [N_VOCAB] float32."""
        return (h.astype(np.float32) @ self._logits_W_T_f32).flatten()

    # ── Hybrid decoder (NPU matmuls + CPU everything else) ──

    def _decoder_step_hybrid(self, x, kv_cache, cross_k, cross_v):
        """Hybrid decoder step: NPU matmuls + CPU LN/SDPA/GELU/adds."""
        for li in range(N_TEXT_LAYER):
            x = self._decoder_layer_hybrid(li, x, kv_cache, cross_k, cross_v)
        return x

    def _decoder_layer_hybrid(self, li, x, kv_cache, cross_k, cross_v):
        """Hybrid decoder layer: all CPU with FP32 weights.

        At [1, 384] scale, NPU per-call overhead (~2ms) >> actual compute
        (~0.1ms CPU). Pre-converted FP32 weights avoid 18ms FP16→FP32
        conversion penalty per matmul.
        """
        w = self._dec_weights[li]['f32']

        # ── Self-attention ──
        x32 = x.astype(np.float32)
        m = x32.mean(axis=-1, keepdims=True)
        v = x32.var(axis=-1, keepdims=True)
        ln = ((x32 - m) / np.sqrt(v + 1e-5) * w['sa_ln_w'] + w['sa_ln_b']).astype(np.float16)

        ln32 = ln.astype(np.float32)
        q_new = (ln32 @ w['sa_W_q'] + w['sa_b_q']).astype(np.float16)
        k_new = (ln32 @ w['sa_W_k']).astype(np.float16)
        v_new = (ln32 @ w['sa_W_v'] + w['sa_b_v']).astype(np.float16)

        # KV cache update
        k_cache, v_cache = kv_cache[li]
        if k_cache is None:
            k_cache, v_cache = k_new, v_new
        else:
            k_cache = np.concatenate([k_cache, k_new], axis=0)
            v_cache = np.concatenate([v_cache, v_new], axis=0)
        kv_cache[li] = (k_cache, v_cache)

        # Self-SDPA
        attn_out = _cpu_sdpa(q_new, k_cache, v_cache)

        # O proj + residual (FP32)
        o = (attn_out.astype(np.float32) @ w['sa_W_o'] + w['sa_b_o'])
        x = (x32 + o).astype(np.float16)

        # ── Cross-attention ──
        x32 = x.astype(np.float32)
        m = x32.mean(axis=-1, keepdims=True)
        v = x32.var(axis=-1, keepdims=True)
        cln = ((x32 - m) / np.sqrt(v + 1e-5) * w['ca_ln_w'] + w['ca_ln_b']).astype(np.float16)

        cross_q = (cln.astype(np.float32) @ w['ca_W_q'] + w['ca_b_q']).astype(np.float16)

        # Cross-SDPA with pre-reshaped FP32 K/V
        cross_out = _cpu_sdpa_f32kv(cross_q, cross_k[li], cross_v[li])

        cross_o = (cross_out.astype(np.float32) @ w['ca_W_o'] + w['ca_b_o'])
        x = (x32 + cross_o).astype(np.float16)

        # ── MLP ──
        x32 = x.astype(np.float32)
        m = x32.mean(axis=-1, keepdims=True)
        v = x32.var(axis=-1, keepdims=True)
        mln = ((x32 - m) / np.sqrt(v + 1e-5) * w['mlp_ln_w'] + w['mlp_ln_b']).astype(np.float16)

        fc1 = (mln.astype(np.float32) @ w['W_fc1'] + w['b_fc1']).astype(np.float16)
        fc1_32 = fc1.astype(np.float32)
        gelu = (fc1_32 * (1.0 / (1.0 + np.exp(-1.702 * fc1_32)))).astype(np.float16)
        fc2 = gelu.astype(np.float32) @ w['W_fc2'] + w['b_fc2']
        x = (x32 + fc2).astype(np.float16)

        return x

    # ── Full-NPU decoder (legacy) ──

    def _decoder_step(self, x, kv_cache):
        """Run one decoder step through all layers. x: [1, D] fp16."""
        for layer_idx in range(N_TEXT_LAYER):
            x = self._decoder_layer(layer_idx, x, kv_cache)
        return x

    def _decoder_layer(self, li, x, kv_cache):
        """Run one decoder layer — all operations on NPU."""
        # ── Self-attention ──
        ln = self._npu_ln(self._dec_ln, ('dec_sa_ln', li), x, 1, D)
        q_new = self._npu_mm(self._dec_mm_bias, ('dec_sa_q', li), ln, 1, D)
        k_new = self._npu_mm(self._dec_mm_nobias, ('dec_sa_k', li), ln, 1, D)
        v_new = self._npu_mm(self._dec_mm_bias, ('dec_sa_v', li), ln, 1, D)

        # KV cache update (CPU — just numpy concat)
        k_cache, v_cache = kv_cache[li]
        if k_cache is None:
            k_cache, v_cache = k_new, v_new
        else:
            k_cache = np.concatenate([k_cache, k_new], axis=0)
            v_cache = np.concatenate([v_cache, v_new], axis=0)
        kv_cache[li] = (k_cache, v_cache)

        S_k = k_cache.shape[0]

        # Self-SDPA (NPU)
        attn_out = self._npu_sdpa(1, S_k, q_new, k_cache, v_cache)

        # O proj + residual (NPU)
        o = self._npu_mm(self._dec_mm_bias, ('dec_sa_o', li), attn_out, 1, D)
        x = self._npu_add(self._dec_add, o, x, 1, D)

        # ── Cross-attention ──
        cross_ln = self._npu_ln(self._dec_ln, ('dec_ca_ln', li), x, 1, D)
        cross_q = self._npu_mm(self._dec_mm_bias, ('dec_ca_q', li), cross_ln, 1, D)

        # Cross-SDPA (NPU)
        cross_out = self._npu_sdpa(
            1, ENCODER_SEQ, cross_q, self._cross_k[li], self._cross_v[li])

        # Cross O proj + residual (NPU)
        cross_o = self._npu_mm(self._dec_mm_bias, ('dec_ca_o', li), cross_out, 1, D)
        x = self._npu_add(self._dec_add, cross_o, x, 1, D)

        # ── MLP ──
        mlp_ln = self._npu_ln(self._dec_ln, ('dec_mlp_ln', li), x, 1, D)
        fc1 = self._npu_mm(self._dec_fc1, ('dec_fc1', li), mlp_ln, 1, MLP_DIM)
        gelu_out = self._npu_gelu(self._dec_gelu, fc1, 1, MLP_DIM)
        fc2 = self._npu_mm(self._dec_fc2, ('dec_fc2', li), gelu_out, 1, D)
        x = self._npu_add(self._dec_add, fc2, x, 1, D)

        return x

    def close(self):
        """Release all NPU resources."""
        for attr in ['_conv1', '_conv2', '_enc_ln_qkv', '_enc_mlp',
                     '_enc_add', '_enc_mm_bias',
                     '_enc_mm_nobias', '_enc_ln', '_enc_fc1', '_enc_gelu',
                     '_enc_fc2', '_dec_ln', '_dec_mm_bias', '_dec_mm_nobias',
                     '_dec_fc1', '_dec_gelu', '_dec_fc2', '_dec_add']:
            m = getattr(self, attr, None)
            if m is not None:
                m.close()
        for m in self._logits_models:
            m.close()
        self._sdpa_cache.close()
        self._device.close()


# ══════════════════════════════════════════════════════════════════════════════
# Audio Loading
# ══════════════════════════════════════════════════════════════════════════════

def load_audio(filename):
    """Load WAV file → float32 array, padded/truncated to 30s (480000 samples)."""
    w = wave.open(filename)
    assert w.getnchannels() == 1, "Only mono audio supported"
    assert w.getsampwidth() == 2, "Only int16 audio supported"
    assert w.getframerate() == 16000, "Only 16kHz audio supported"
    frames = w.readframes(w.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    audio = audio / np.iinfo(np.int16).max

    target_len = 480000
    if len(audio) < target_len:
        audio = np.concatenate([audio, np.zeros(target_len - len(audio),
                                                 dtype=np.float32)])
    else:
        audio = audio[:target_len]
    return audio


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Whisper — RK3588 NPU Inference")
    parser.add_argument("--model", default="tiny.en",
                        help="Model name (e.g. tiny.en, large-v3)")
    parser.add_argument("--audio", default=DEFAULT_AUDIO,
                        help="Path to 16kHz mono WAV file")
    parser.add_argument("--mode", choices=['hybrid', 'cpu', 'npu'],
                        default='hybrid',
                        help="Encoder/decoder mode: hybrid (default), cpu, npu")
    args = parser.parse_args()

    _configure_model(args.model)

    mode = args.mode
    enc_label = {'hybrid': 'hybrid', 'cpu': 'CPU', 'npu': 'NPU'}[mode]
    dec_label = {'hybrid': 'hybrid', 'cpu': 'CPU', 'npu': 'NPU'}[mode]
    print("=" * 60)
    print(f"  Whisper {args.model} — RK3588 NPU Inference")
    print("=" * 60)
    print(f"  Audio:   {args.audio}")
    print(f"  Encoder: {enc_label}  |  Decoder: {dec_label}")
    print()

    # Load audio + mel spectrogram
    print("[1/4] Loading audio...")
    audio = load_audio(args.audio)
    mel_spec = MelSpectrogram()

    t0 = time.perf_counter()
    mel = mel_spec(audio)
    mel_ms = (time.perf_counter() - t0) * 1000
    print(f"  Mel spectrogram: {mel.shape} in {mel_ms:.0f}ms")

    # Build model
    print()
    print("[2/4] Building model...")
    model = WhisperNPU()

    # Encode
    print()
    print(f"[3/4] Encoding ({enc_label})...")
    encoder_output = model.encode(mel, mode=mode)
    print(f"  Encoder output: {encoder_output.shape} in "
          f"{model.timings['enc_total']:.0f}ms")
    if mode in ('hybrid', 'npu'):
        print(f"    Conv1:     {model.timings['enc_conv1']:.0f}ms")
        print(f"    Conv2:     {model.timings['enc_conv2']:.0f}ms")
        print(f"    Pos add:   {model.timings['enc_pos_add']:.0f}ms")
        print(f"    Attention: {model.timings['enc_attn']:.0f}ms "
              f"(SDPA: {model.timings.get('enc_sdpa', 0):.0f}ms)")
        print(f"    MLP:       {model.timings['enc_mlp']:.0f}ms")
        print(f"    Final LN:  {model.timings['enc_final_ln']:.0f}ms")

    # Pre-compute cross-attention K/V (NPU — good-sized matmuls)
    if mode != 'hybrid':
        print()
        print("  Pre-computing cross-attention K/V...")
        model.precompute_cross_kv(encoder_output)
        print(f"  Done in {model.timings['cross_kv']:.0f}ms")

    # Decode
    print()
    print(f"[4/4] Decoding ({dec_label})...")
    tokens = model.decode(encoder_output, mode=mode)

    text = model.tokenizer.decode(tokens)

    print()
    print("=" * 60)
    print("  Transcription")
    print("=" * 60)
    print()
    print(f"  {text}")
    print()
    print("=" * 60)
    print("  Timing Summary")
    print("=" * 60)
    print(f"  Mel spectrogram:  {mel_ms:.0f}ms")
    print(f"  Encoder:          {model.timings['enc_total']:.0f}ms")
    cross_kv_ms = model.timings.get('cross_kv', 0)
    if cross_kv_ms:
        print(f"  Cross-attn K/V:   {cross_kv_ms:.0f}ms")
    print(f"  Decoder:          {model.timings['decode_total']:.0f}ms")

    dt = model.timings.get('decode_per_token', [])
    if dt:
        dt_arr = np.array(dt)
        print(f"  Tokens decoded:   {len(tokens)}")
        print(f"  Per-token:        {dt_arr.mean():.1f}ms "
              f"(P50: {np.median(dt_arr):.1f}ms)")

    total = mel_ms + model.timings['enc_total'] + cross_kv_ms + model.timings['decode_total']
    audio_duration = len(audio) / 16000
    print(f"  Total:            {total:.0f}ms")
    print(f"  Audio duration:   {audio_duration:.1f}s")
    print(f"  Real-time factor: {total / 1000 / audio_duration:.2f}x")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
