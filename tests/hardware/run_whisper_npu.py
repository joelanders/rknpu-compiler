#!/usr/bin/env python3
"""Whisper tiny.en speech-to-text inference on RK3588.

All transformer computation runs on CPU in FP32 (with FP16 storage).
NPU SDPA was tested but has insufficient precision at S=1500 due to
FP16 M-tiling artifacts in QK matmuls — errors compound through
transformer layers and the auto-regressive decoder loop.

Achieves ~0.5x real-time (2x faster than real-time) on RK3588.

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
# Mel Spectrogram (CPU)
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
# CPU helpers (FP32 compute, FP16 storage)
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
# NPU SDPA graph builder + cache
# ══════════════════════════════════════════════════════════════════════════════

def _t(name, shape):
    """Shorthand for creating a float16 Tensor."""
    from npu.ir.tensors import Tensor
    return Tensor(name, shape, "float16")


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


class SDPAModelCache:
    """Cache of compiled SDPA models keyed by KV sequence length."""

    def __init__(self, device):
        self._device = device
        self._cache = {}

    def get(self, S, S_k):
        key = (S, S_k)
        if key not in self._cache:
            self._cache[key] = self._compile(S, S_k)
        return self._cache[key]

    def _compile(self, S, S_k):
        from npu.runtime.compiled import CompiledModel
        graph = build_sdpa_graph(S, S_k)
        return CompiledModel(graph, weights={},
                             config={'enable_sdpa_npu': True},
                             device=self._device)

    def run(self, S, S_k, q, k, v):
        """Run SDPA on NPU. q:[S,D], k:[S_k,D], v:[S_k,D] → [S,D]."""
        model = self.get(S, S_k)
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
# Whisper Model (CPU matmuls + NPU SDPA)
# ══════════════════════════════════════════════════════════════════════════════

class WhisperNPU:
    """Whisper tiny.en inference.

    Currently runs entirely on CPU (FP32 compute → FP16 storage).
    NPU SDPA infrastructure is available via SDPAModelCache for
    experimentation, but not used by default due to FP16 matmul
    precision issues at large sequence lengths (S=1500).
    """

    def __init__(self):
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

        # Pre-process encoder convolution weights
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
        self.token_embed = p['decoder.token_embedding.weight']  # keep original dtype

        # Pre-transpose weight matrices for all layers (store as FP16)
        self._enc_weights = []
        for i in range(N_AUDIO_LAYER):
            self._enc_weights.append(self._load_enc_layer(i))

        self._dec_weights = []
        for i in range(N_TEXT_LAYER):
            self._dec_weights.append(self._load_dec_layer(i))

        # Final LN weights
        self.enc_final_ln_w = p['encoder.ln_post.weight'].astype(np.float16)
        self.enc_final_ln_b = p['encoder.ln_post.bias'].astype(np.float16)
        self.dec_final_ln_w = p['decoder.ln.weight'].astype(np.float16)
        self.dec_final_ln_b = p['decoder.ln.bias'].astype(np.float16)

        # Logits weight (weight-tied with token embedding)
        self.logits_W = self.token_embed.astype(np.float16)  # [N_VOCAB, D]

        # Cross-attention K/V (populated after encoding)
        self._cross_k = [None] * N_TEXT_LAYER
        self._cross_v = [None] * N_TEXT_LAYER

    def _load_enc_layer(self, i):
        """Load and pre-transpose encoder layer weights."""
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
        """Load and pre-transpose decoder layer weights."""
        p = self.params
        pf = f'decoder.blocks.{i}'
        return {
            # Self-attention
            'sa_ln_w': p[f'{pf}.attn_ln.weight'].astype(np.float16),
            'sa_ln_b': p[f'{pf}.attn_ln.bias'].astype(np.float16),
            'sa_W_q': p[f'{pf}.attn.query.weight'].T.copy().astype(np.float16),
            'sa_b_q': p[f'{pf}.attn.query.bias'].astype(np.float16),
            'sa_W_k': p[f'{pf}.attn.key.weight'].T.copy().astype(np.float16),
            'sa_W_v': p[f'{pf}.attn.value.weight'].T.copy().astype(np.float16),
            'sa_b_v': p[f'{pf}.attn.value.bias'].astype(np.float16),
            'sa_W_o': p[f'{pf}.attn.out.weight'].T.copy().astype(np.float16),
            'sa_b_o': p[f'{pf}.attn.out.bias'].astype(np.float16),
            # Cross-attention
            'ca_ln_w': p[f'{pf}.cross_attn_ln.weight'].astype(np.float16),
            'ca_ln_b': p[f'{pf}.cross_attn_ln.bias'].astype(np.float16),
            'ca_W_q': p[f'{pf}.cross_attn.query.weight'].T.copy().astype(np.float16),
            'ca_b_q': p[f'{pf}.cross_attn.query.bias'].astype(np.float16),
            'ca_W_k': p[f'{pf}.cross_attn.key.weight'].T.copy().astype(np.float16),
            'ca_W_v': p[f'{pf}.cross_attn.value.weight'].T.copy().astype(np.float16),
            'ca_b_v': p[f'{pf}.cross_attn.value.bias'].astype(np.float16),
            'ca_W_o': p[f'{pf}.cross_attn.out.weight'].T.copy().astype(np.float16),
            'ca_b_o': p[f'{pf}.cross_attn.out.bias'].astype(np.float16),
            # MLP
            'mlp_ln_w': p[f'{pf}.mlp_ln.weight'].astype(np.float16),
            'mlp_ln_b': p[f'{pf}.mlp_ln.bias'].astype(np.float16),
            'W_fc1': p[f'{pf}.mlp.0.weight'].T.copy().astype(np.float16),
            'b_fc1': p[f'{pf}.mlp.0.bias'].astype(np.float16),
            'W_fc2': p[f'{pf}.mlp.2.weight'].T.copy().astype(np.float16),
            'b_fc2': p[f'{pf}.mlp.2.bias'].astype(np.float16),
        }

    @staticmethod
    def _sdpa(q, k, v):
        """Run SDPA on CPU. q:[S,D], k:[S_k,D], v:[S_k,D] → [S,D]."""
        return _cpu_sdpa(q, k, v)

    # ── Encoder ──

    def encode(self, mel):
        """Run encoder. mel: [3000, 80] float32 → [1500, 384] float16."""
        t_start = time.perf_counter()

        # Conv1: pad + shift-concat + matmul + GELU
        t0 = time.perf_counter()
        N = mel.shape[0]
        padded = np.pad(mel, ((1, 1), (0, 0)), mode='constant')
        conv1_in = np.concatenate(
            [padded[0:N], padded[1:N+1], padded[2:N+2]], axis=1
        ).astype(np.float16)
        x = _cpu_gelu(_cpu_mm(conv1_in, self.conv1_W, self.conv1_bias))
        self.timings['enc_conv1'] = (time.perf_counter() - t0) * 1000

        # Conv2: pad + stride-2 shift-concat + matmul + GELU
        t0 = time.perf_counter()
        padded2 = np.pad(x, ((1, 1), (0, 0)), mode='constant')
        N2 = x.shape[0]
        conv2_in = np.concatenate(
            [padded2[0:N2:2], padded2[1:N2+1:2], padded2[2:N2+2:2]], axis=1
        ).astype(np.float16)
        x = _cpu_gelu(_cpu_mm(conv2_in, self.conv2_W, self.conv2_bias))
        self.timings['enc_conv2'] = (time.perf_counter() - t0) * 1000

        # Positional embedding
        t0 = time.perf_counter()
        pos = self.enc_pos_embed[:ENCODER_SEQ]
        x = (x.astype(np.float32) + pos.astype(np.float32)).astype(np.float16)
        self.timings['enc_pos_add'] = (time.perf_counter() - t0) * 1000

        # 4 encoder layers
        enc_attn_ms = 0.0
        enc_mlp_ms = 0.0

        for i in range(N_AUDIO_LAYER):
            w = self._enc_weights[i]

            # LN + QKV
            t0 = time.perf_counter()
            ln_out = _cpu_ln(x, w['ln_w'], w['ln_b'])
            q = _cpu_mm(ln_out, w['W_q'], w['b_q'])
            k = _cpu_mm(ln_out, w['W_k'])
            v = _cpu_mm(ln_out, w['W_v'], w['b_v'])

            # SDPA (CPU)
            attn_out = self._sdpa(q, k, v)

            # O proj + residual
            o = _cpu_mm(attn_out, w['W_o'], w['b_o'])
            x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)
            enc_attn_ms += (time.perf_counter() - t0) * 1000

            # MLP
            t0 = time.perf_counter()
            mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])
            fc1 = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
            fc2 = _cpu_mm(_cpu_gelu(fc1), w['W_fc2'], w['b_fc2'])
            x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)
            enc_mlp_ms += (time.perf_counter() - t0) * 1000

        self.timings['enc_attn'] = enc_attn_ms
        self.timings['enc_mlp'] = enc_mlp_ms

        # Final LN
        t0 = time.perf_counter()
        x = _cpu_ln(x, self.enc_final_ln_w, self.enc_final_ln_b)
        self.timings['enc_final_ln'] = (time.perf_counter() - t0) * 1000

        self.timings['enc_total'] = (time.perf_counter() - t_start) * 1000
        return x

    # ── Cross-attention K/V precompute ──

    def precompute_cross_kv(self, encoder_output):
        """Compute cross-attention K and V for all decoder layers (CPU)."""
        t0 = time.perf_counter()
        for i in range(N_TEXT_LAYER):
            w = self._dec_weights[i]
            self._cross_k[i] = _cpu_mm(encoder_output, w['ca_W_k'])
            self._cross_v[i] = _cpu_mm(encoder_output, w['ca_W_v'], w['ca_b_v'])
        self.timings['cross_kv'] = (time.perf_counter() - t0) * 1000

    # ── Decoder ──

    def decode(self, encoder_output):
        """Auto-regressive decoding. Returns list of token ids."""
        tokenizer = self.tokenizer

        # Token suppression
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
            x = self._decoder_step(x, kv_cache, pos)

        # First token logits
        h = _cpu_ln(x, self.dec_final_ln_w, self.dec_final_ln_b)
        logits = _cpu_mm(h, self.logits_W.T)[0]
        logits[initial_suppress_tokens] = -np.inf
        decoded_tokens = [int(np.argmax(logits))]

        # Auto-regressive decode
        decode_times = []
        while len(decoded_tokens) < MAX_DECODE_TOKENS:
            t0 = time.perf_counter()
            pos = len(initial_prompt) + len(decoded_tokens) - 1

            x = self.token_embed[decoded_tokens[-1]:decoded_tokens[-1] + 1].copy()
            x = (x + self.dec_pos_embed[pos:pos + 1]).astype(np.float16)

            x = self._decoder_step(x, kv_cache, pos)

            h = _cpu_ln(x, self.dec_final_ln_w, self.dec_final_ln_b)
            logits = _cpu_mm(h, self.logits_W.T)[0]
            logits[suppress_tokens] = -np.inf

            speech_token = int(np.argmax(logits[:tokenizer.eot]))
            if logits[tokenizer.eot] > logits[speech_token]:
                break

            decoded_tokens.append(speech_token)
            decode_times.append((time.perf_counter() - t0) * 1000)

        self.timings['decode_total'] = (
            time.perf_counter() - t_decode_start) * 1000
        self.timings['decode_per_token'] = decode_times
        return decoded_tokens

    def _decoder_step(self, x, kv_cache, pos):
        """Run one decoder step through all layers. x: [1, D] fp16."""
        for layer_idx in range(N_TEXT_LAYER):
            x = self._decoder_layer(layer_idx, x, kv_cache)
        return x

    def _decoder_layer(self, layer_idx, x, kv_cache):
        """Run one decoder layer (CPU matmuls + NPU SDPA)."""
        w = self._dec_weights[layer_idx]

        # ── Self-attention ──
        ln = _cpu_ln(x, w['sa_ln_w'], w['sa_ln_b'])
        q_new = _cpu_mm(ln, w['sa_W_q'], w['sa_b_q'])
        k_new = _cpu_mm(ln, w['sa_W_k'])
        v_new = _cpu_mm(ln, w['sa_W_v'], w['sa_b_v'])

        # KV cache update
        k_cache, v_cache = kv_cache[layer_idx]
        if k_cache is None:
            k_cache, v_cache = k_new, v_new
        else:
            k_cache = np.concatenate([k_cache, k_new], axis=0)
            v_cache = np.concatenate([v_cache, v_new], axis=0)
        kv_cache[layer_idx] = (k_cache, v_cache)

        S_k = k_cache.shape[0]

        # Self-SDPA (CPU)
        attn_out = self._sdpa(q_new, k_cache, v_cache)

        # O proj + residual
        o = _cpu_mm(attn_out, w['sa_W_o'], w['sa_b_o'])
        x = (x.astype(np.float32) + o.astype(np.float32)).astype(np.float16)

        # ── Cross-attention ──
        cross_ln = _cpu_ln(x, w['ca_ln_w'], w['ca_ln_b'])
        cross_q = _cpu_mm(cross_ln, w['ca_W_q'], w['ca_b_q'])

        # Cross-SDPA (CPU)
        cross_out = self._sdpa(
            cross_q, self._cross_k[layer_idx], self._cross_v[layer_idx])

        # Cross O proj + residual
        cross_o = _cpu_mm(cross_out, w['ca_W_o'], w['ca_b_o'])
        x = (x.astype(np.float32) + cross_o.astype(np.float32)).astype(np.float16)

        # ── MLP ──
        mlp_ln = _cpu_ln(x, w['mlp_ln_w'], w['mlp_ln_b'])
        fc1 = _cpu_mm(mlp_ln, w['W_fc1'], w['b_fc1'])
        fc2 = _cpu_mm(_cpu_gelu(fc1), w['W_fc2'], w['b_fc2'])
        x = (x.astype(np.float32) + fc2.astype(np.float32)).astype(np.float16)

        return x

    def close(self):
        """Release resources."""
        pass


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
        description="Whisper tiny.en — Hybrid CPU/NPU Inference")
    parser.add_argument("--audio", default=DEFAULT_AUDIO,
                        help="Path to 16kHz mono WAV file")
    args = parser.parse_args()

    print("=" * 60)
    print("  Whisper tiny.en — RK3588 Inference")
    print("=" * 60)
    print(f"  Audio: {args.audio}")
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
    print("[3/5] Encoding...")
    t0 = time.perf_counter()
    encoder_output = model.encode(mel)
    enc_ms = (time.perf_counter() - t0) * 1000
    print(f"  Encoder output: {encoder_output.shape} in {enc_ms:.0f}ms")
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
    t0 = time.perf_counter()
    tokens = model.decode(encoder_output)
    dec_ms = (time.perf_counter() - t0) * 1000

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
    print(f"  Cross-attn K/V:   {model.timings['cross_kv']:.0f}ms")
    print(f"  Decoder:          {model.timings['decode_total']:.0f}ms")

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
