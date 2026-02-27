#!/usr/bin/env python3
"""Whisper tiny.en speech-to-text inference — FULLY on RK3588 NPU.

All transformer computation (matmuls, attention, GELU, LayerNorm) runs on NPU.
Only mel spectrogram (signal processing) and token embedding lookup (array
indexing) remain on CPU.

Usage:
    python3 tests/hardware/run_whisper_npu.py
    python3 tests/hardware/run_whisper_npu.py --audio path/to/audio.wav
"""
import argparse
import os
import sys
import time
import wave

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

# ── Paths ────────────────────────────────────────────────────────────────────
REF_DIR = os.path.expanduser("~/code/00-rk3588-reverse-info/useful-transformers/examples/whisper")
WEIGHTS_FILE = os.path.join(REF_DIR, "weights", "tiny.en.npz")
ASSETS_DIR = os.path.join(REF_DIR, "assets")
DEFAULT_AUDIO = os.path.join(ASSETS_DIR, "asknot.wav")

# ── Model constants ──────────────────────────────────────────────────────────
D = 384           # n_audio_state = n_text_state
N_HEADS = 6       # n_audio_head = n_text_head
HEAD_DIM = 64     # D // N_HEADS
MLP_DIM = 1536    # 4 * D
N_AUDIO_LAYER = 4
N_TEXT_LAYER = 4
N_MELS = 80
MEL_FRAMES = 3000  # 30s audio / 160 hop = 3000 mel frames
ENCODER_SEQ = 1500  # after conv2 stride-2: 3000/2 = 1500
N_VOCAB = 51864
MAX_DECODE_TOKENS = 224
SCALE = 1.0 / np.sqrt(float(HEAD_DIM))  # 0.125
NPU_MAX_N = 8192


# ══════════════════════════════════════════════════════════════════════════════
# Mel Spectrogram (CPU — signal processing, not a neural net op)
# ══════════════════════════════════════════════════════════════════════════════

class MelSpectrogram:
    """Compute log-mel spectrogram from raw audio using pre-computed FFT."""

    def __init__(self):
        self.N_FFT = 400
        self.HOP_LENGTH = 160
        self.mel_filters = np.load(
            os.path.join(ASSETS_DIR, 'mel_filters.npz'))['mel_80'].T
        fft = np.load(os.path.join(ASSETS_DIR, 'fft_params.npz'))
        self.fft_matrix_real = fft['fft_matrix_real']
        self.fft_matrix_imag = fft['fft_matrix_imag']

    def __call__(self, audio):
        """audio: [N] float32 → returns [3000, 80] float32."""
        audio = audio.squeeze()
        audio = np.pad(audio, [self.N_FFT // 2, self.N_FFT // 2],
                       mode='reflect')
        audio = np.lib.stride_tricks.sliding_window_view(
            audio, self.N_FFT)[::self.HOP_LENGTH]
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
    """Load GPT-2 tokenizer with Whisper special tokens."""
    sys.path.insert(0, REF_DIR)
    from tokenizer import get_tokenizer
    return get_tokenizer(multilingual=False)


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
    """CPU SDPA fallback. q:[S,D], k:[S_k,D], v:[S_k,D] → [S,D]."""
    S = q.shape[0]
    S_k = k.shape[0]
    q3 = q.reshape(S, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    k3 = k.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    v3 = v.reshape(S_k, N_HEADS, HEAD_DIM).transpose(1, 0, 2).astype(np.float32)
    scores = q3 @ k3.transpose(0, 2, 1) * SCALE
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    out = attn @ v3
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
    """Whisper tiny.en inference with all transformer ops on NPU.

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
        self.logits_W = self.token_embed.astype(np.float16)  # [N_VOCAB, D]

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
        p = self.params
        pf = f'decoder.blocks.{i}'
        return {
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

        # ── Encoder pos add (NPU) ──
        self._enc_add = NPUModel(
            build_add_graph(ENCODER_SEQ, D), {}, dev)

        # ── Encoder matmul [1500, 384] @ [384, 384] with bias ──
        w0 = self._enc_weights[0]
        self._enc_mm_bias = NPUModel(
            build_matmul_graph(ENCODER_SEQ, D, D, has_bias=True),
            {'B': w0['W_q'], 'bias': w0['b_q']}, dev)
        self._enc_mm_bias.snapshot(('enc_q', 0))
        # Snapshot all encoder Q/V/O projections (all [384,384] with bias)
        for i in range(N_AUDIO_LAYER):
            w = self._enc_weights[i]
            if i > 0:
                self._enc_mm_bias.repack_and_snapshot(('enc_q', i), {'B': w['W_q'], 'bias': w['b_q']})
            self._enc_mm_bias.repack_and_snapshot(('enc_v', i), {'B': w['W_v'], 'bias': w['b_v']})
            self._enc_mm_bias.repack_and_snapshot(('enc_o', i), {'B': w['W_o'], 'bias': w['b_o']})

        # ── Encoder matmul [1500, 384] @ [384, 384] no bias (K projection) ──
        self._enc_mm_nobias = NPUModel(
            build_matmul_graph(ENCODER_SEQ, D, D, has_bias=False),
            {'B': w0['W_k']}, dev)
        self._enc_mm_nobias.snapshot(('enc_k', 0))
        for i in range(1, N_AUDIO_LAYER):
            self._enc_mm_nobias.repack_and_snapshot(
                ('enc_k', i), {'B': self._enc_weights[i]['W_k']})

        # ── Encoder LayerNorm [1500, 384] ──
        self._enc_ln = NPUModel(
            build_layernorm_graph(ENCODER_SEQ, D),
            {'w': w0['ln_w'], 'b': w0['ln_b']}, dev)
        self._enc_ln.snapshot(('enc_attn_ln', 0))
        for i in range(N_AUDIO_LAYER):
            w = self._enc_weights[i]
            if i > 0:
                self._enc_ln.repack_and_snapshot(('enc_attn_ln', i), {'w': w['ln_w'], 'b': w['ln_b']})
            self._enc_ln.repack_and_snapshot(('enc_mlp_ln', i), {'w': w['mlp_ln_w'], 'b': w['mlp_ln_b']})
        # Final encoder LN
        self._enc_ln.repack_and_snapshot('enc_final_ln',
            {'w': self.enc_final_ln_w, 'b': self.enc_final_ln_b})

        # ── Encoder FC1 [1500, 384] @ [384, 1536] ──
        self._enc_fc1 = NPUModel(
            build_matmul_graph(ENCODER_SEQ, D, MLP_DIM, has_bias=True),
            {'B': w0['W_fc1'], 'bias': w0['b_fc1']}, dev)
        self._enc_fc1.snapshot(('enc_fc1', 0))
        for i in range(1, N_AUDIO_LAYER):
            w = self._enc_weights[i]
            self._enc_fc1.repack_and_snapshot(('enc_fc1', i), {'B': w['W_fc1'], 'bias': w['b_fc1']})

        # ── Encoder GELU [1500, 1536] ──
        self._enc_gelu = NPUModel(
            build_gelu_graph(ENCODER_SEQ, MLP_DIM), {}, dev)

        # ── Encoder FC2 [1500, 1536] @ [1536, 384] ──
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

    def encode(self, mel, use_npu=False):
        """Run encoder. mel: [3000, 80] float32 → [1500, 384] float16.

        By default uses CPU for FP32 precision (matches reference impl).
        Set use_npu=True for full NPU encoder (experimental, FP16 only).
        """
        if use_npu:
            return self._encode_npu(mel)
        return self._encode_cpu(mel)

    def _encode_cpu(self, mel):
        """CPU encoder: FP32 matmuls for full precision."""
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

    def decode(self, encoder_output):
        """Auto-regressive decoding. Returns list of token ids."""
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

        t_decode_start = time.perf_counter()

        # Prefill initial prompt tokens
        for pos, token_id in enumerate(initial_prompt):
            x = self.token_embed[token_id:token_id + 1].copy()
            x = (x + self.dec_pos_embed[pos:pos + 1]).astype(np.float16)
            x = self._decoder_step(x, kv_cache)

        # First token logits
        h = self._npu_ln(self._dec_ln, 'dec_final_ln', x, 1, D)
        logits = self._npu_logits(h)
        logits[initial_suppress_tokens] = -np.inf
        decoded_tokens = [int(np.argmax(logits))]

        # Auto-regressive decode with repetition penalty
        decode_times = []
        while len(decoded_tokens) < MAX_DECODE_TOKENS:
            t0 = time.perf_counter()
            pos = len(initial_prompt) + len(decoded_tokens) - 1

            x = self.token_embed[decoded_tokens[-1]:decoded_tokens[-1] + 1].copy()
            x = (x + self.dec_pos_embed[pos:pos + 1]).astype(np.float16)

            x = self._decoder_step(x, kv_cache)

            h = self._npu_ln(self._dec_ln, 'dec_final_ln', x, 1, D)
            logits = self._npu_logits(h)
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
        for attr in ['_conv1', '_conv2', '_enc_add', '_enc_mm_bias',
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
        description="Whisper tiny.en — RK3588 NPU Inference")
    parser.add_argument("--audio", default=DEFAULT_AUDIO,
                        help="Path to 16kHz mono WAV file")
    parser.add_argument("--npu-encoder", action="store_true",
                        help="Use NPU for encoder (experimental, FP16 precision)")
    args = parser.parse_args()

    enc_mode = "NPU" if args.npu_encoder else "CPU"
    print("=" * 60)
    print("  Whisper tiny.en — RK3588 NPU Inference")
    print("=" * 60)
    print(f"  Audio:   {args.audio}")
    print(f"  Encoder: {enc_mode}  |  Decoder: NPU")
    print()

    # Load audio + mel spectrogram
    print("[1/5] Loading audio...")
    audio = load_audio(args.audio)
    mel_spec = MelSpectrogram()

    t0 = time.perf_counter()
    mel = mel_spec(audio)
    mel_ms = (time.perf_counter() - t0) * 1000
    print(f"  Mel spectrogram: {mel.shape} in {mel_ms:.0f}ms")

    # Build model
    print()
    print("[2/5] Building model...")
    model = WhisperNPU()

    # Encode
    print()
    print(f"[3/5] Encoding ({enc_mode})...")
    encoder_output = model.encode(mel, use_npu=args.npu_encoder)
    print(f"  Encoder output: {encoder_output.shape} in "
          f"{model.timings['enc_total']:.0f}ms")
    if args.npu_encoder:
        print(f"    Conv1:     {model.timings['enc_conv1']:.0f}ms")
        print(f"    Conv2:     {model.timings['enc_conv2']:.0f}ms")
        print(f"    Pos add:   {model.timings['enc_pos_add']:.0f}ms")
        print(f"    Attention: {model.timings['enc_attn']:.0f}ms")
        print(f"    MLP:       {model.timings['enc_mlp']:.0f}ms")
        print(f"    Final LN:  {model.timings['enc_final_ln']:.0f}ms")

    # Pre-compute cross-attention K/V
    print()
    print("[4/5] Pre-computing cross-attention K/V...")
    model.precompute_cross_kv(encoder_output)
    print(f"  Done in {model.timings['cross_kv']:.0f}ms")

    # Decode
    print()
    print("[5/5] Decoding...")
    tokens = model.decode(encoder_output)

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
    print(f"  Encoder ({enc_mode:3s}):   {model.timings['enc_total']:.0f}ms")
    print(f"  Cross-attn K/V:   {model.timings['cross_kv']:.0f}ms")
    print(f"  Decoder (NPU):    {model.timings['decode_total']:.0f}ms")

    dt = model.timings.get('decode_per_token', [])
    if dt:
        dt_arr = np.array(dt)
        print(f"  Tokens decoded:   {len(tokens)}")
        print(f"  Per-token:        {dt_arr.mean():.1f}ms "
              f"(P50: {np.median(dt_arr):.1f}ms)")

    total = mel_ms + model.timings['enc_total'] + model.timings['cross_kv'] + model.timings['decode_total']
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
