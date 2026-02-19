#!/usr/bin/env python3
"""SmolVLM-256M end-to-end inference: image + text → generated text.

Runs the full pipeline using ONNX Runtime on CPU:
  1. Image preprocessing (PIL + numpy)
  2. Vision encoder (SigLIP ViT + pixel-shuffle connector)
  3. Token embedding (embed_tokens)
  4. Embedding merge (splice vision features into text embeddings)
  5. Decoder prefill + autoregressive decode (SmolLM2-135M, 30 layers)

Usage:
    python3 tests/hardware/run_smolvlm.py                          # default Moon.jpg
    python3 tests/hardware/run_smolvlm.py --image Pizza.jpg        # specify image
    python3 tests/hardware/run_smolvlm.py --prompt "What is this?" # custom prompt
    python3 tests/hardware/run_smolvlm.py --max-tokens 100         # limit output
"""
import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.expanduser("~/code/SmolVLM-256M-Instruct")
ONNX_DIR = os.path.join(MODEL_DIR, "onnx")
IMAGE_DIR = os.path.expanduser("~/code/SmolVLM2-256M-NPU")

# ── Constants ─────────────────────────────────────────────────────────────────
IMAGE_TOKEN_ID = 49190        # <image>
EOS_TOKEN_ID = 49279          # <end_of_utterance>
FAKE_TOKEN_ID = 49189         # <fake_token_around_image>
GLOBAL_IMG_TOKEN_ID = 49152   # <global-img>
IMAGE_SEQ_LEN = 64            # patches per image tile
NUM_LAYERS = 30
NUM_KV_HEADS = 3
HEAD_DIM = 64
HIDDEN_SIZE = 576
VOCAB_SIZE = 49280
IMAGE_SIZE = 512


def build_prompt(question: str) -> str:
    """Build a single-image VLM prompt using the SmolVLM chat template."""
    img_seq = (
        "<fake_token_around_image>"
        "<global-img>"
        + "<image>" * IMAGE_SEQ_LEN
        + "<fake_token_around_image>"
    )
    return f"<|im_start|>User:{img_seq}{question}<end_of_utterance>\nAssistant:"


def preprocess_image(path: str) -> tuple:
    """Load and preprocess an image for the vision encoder.

    Returns (pixel_values, pixel_attention_mask) numpy arrays.
    """
    img = Image.open(path).convert("RGB")
    w, h = img.size

    # Pad to square with gray background
    size = max(w, h)
    sq = Image.new("RGB", (size, size), (128, 128, 128))
    sq.paste(img, ((size - w) // 2, (size - h) // 2))

    # Resize to 512x512
    sq = sq.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

    # Convert to float, rescale and normalize: (pixel/255 - 0.5) / 0.5
    arr = np.array(sq, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # range [-1, 1]
    arr = arr.transpose(2, 0, 1)  # [3, 512, 512]

    pixel_values = arr[np.newaxis, np.newaxis, ...]  # [1, 1, 3, 512, 512]
    pixel_mask = np.ones((1, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    return pixel_values, pixel_mask


def main():
    parser = argparse.ArgumentParser(description="SmolVLM-256M E2E Inference")
    parser.add_argument("--image", default="Moon.jpg",
                        help="Image filename (in SmolVLM2-256M-NPU dir) or full path")
    parser.add_argument("--prompt", default="Describe this image in detail.",
                        help="Text prompt for the model")
    parser.add_argument("--max-tokens", type=int, default=200,
                        help="Maximum new tokens to generate")
    parser.add_argument("--quant", default="fp32",
                        choices=["fp32", "fp16", "int8"],
                        help="ONNX model quantization variant")
    args = parser.parse_args()

    # Resolve image path
    image_path = args.image
    if not os.path.isabs(image_path):
        image_path = os.path.join(IMAGE_DIR, image_path)
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)

    # Model file suffix
    suffix = {"fp32": "", "fp16": "_fp16", "int8": "_int8"}[args.quant]

    print(f"SmolVLM-256M E2E Inference ({args.quant})")
    print(f"  Image: {image_path}")
    print(f"  Prompt: {args.prompt}")
    print(f"  Max tokens: {args.max_tokens}")

    # ── 1. Load tokenizer ─────────────────────────────────────────────────────
    print("\n[1/6] Loading tokenizer...")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))

    # ── 2. Preprocess image ───────────────────────────────────────────────────
    print("[2/6] Preprocessing image...")
    t0 = time.perf_counter()
    pixel_values, pixel_mask = preprocess_image(image_path)
    t_preproc = time.perf_counter() - t0
    print(f"  Image preprocessed in {t_preproc*1000:.1f}ms "
          f"→ pixel_values {pixel_values.shape}")

    # ── 3. Vision encoder ─────────────────────────────────────────────────────
    print("[3/6] Running vision encoder...")
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 4
    opts.intra_op_num_threads = 4

    vision_path = os.path.join(ONNX_DIR, f"vision_encoder{suffix}.onnx")
    t0 = time.perf_counter()
    vision_sess = ort.InferenceSession(vision_path, opts)
    t_load = time.perf_counter() - t0
    print(f"  Model loaded in {t_load*1000:.0f}ms")

    t0 = time.perf_counter()
    image_features = vision_sess.run(
        ["image_features"],
        {"pixel_values": pixel_values, "pixel_attention_mask": pixel_mask},
    )[0]
    t_vision = time.perf_counter() - t0
    print(f"  Vision encode: {t_vision*1000:.1f}ms "
          f"→ image_features {image_features.shape}")

    # Free vision session
    del vision_sess

    # ── 4. Tokenize + embed ───────────────────────────────────────────────────
    print("[4/6] Tokenizing and embedding...")
    prompt_str = build_prompt(args.prompt)
    enc = tok.encode(prompt_str)
    input_ids = np.array([enc.ids], dtype=np.int64)  # [1, seq_len]
    seq_len = input_ids.shape[1]
    print(f"  Prompt: {seq_len} tokens")

    embed_path = os.path.join(ONNX_DIR, f"embed_tokens{suffix}.onnx")
    embed_sess = ort.InferenceSession(embed_path, opts)

    t0 = time.perf_counter()
    inputs_embeds = embed_sess.run(
        ["inputs_embeds"],
        {"input_ids": input_ids},
    )[0]  # [1, seq_len, 576]
    t_embed = time.perf_counter() - t0
    print(f"  Embed: {t_embed*1000:.1f}ms → {inputs_embeds.shape}")

    # ── 5. Splice vision embeddings ───────────────────────────────────────────
    print("[5/6] Merging vision + text embeddings...")
    img_positions = np.where(input_ids[0] == IMAGE_TOKEN_ID)[0]
    assert len(img_positions) == IMAGE_SEQ_LEN, (
        f"Expected {IMAGE_SEQ_LEN} <image> tokens, found {len(img_positions)}")

    # image_features may be [num_tiles, 64, 576] — for single image, num_tiles=1
    vis_embeds = image_features.reshape(-1, HIDDEN_SIZE)  # [64, 576]
    inputs_embeds[0, img_positions, :] = vis_embeds[:IMAGE_SEQ_LEN]
    print(f"  Spliced {IMAGE_SEQ_LEN} vision tokens at positions "
          f"{img_positions[0]}..{img_positions[-1]}")

    # ── 6. Decoder: prefill + generate ────────────────────────────────────────
    print("[6/6] Running decoder...")
    decoder_path = os.path.join(ONNX_DIR, f"decoder_model_merged{suffix}.onnx")
    t0 = time.perf_counter()
    decoder_sess = ort.InferenceSession(decoder_path, opts)
    t_load = time.perf_counter() - t0
    print(f"  Decoder loaded in {t_load*1000:.0f}ms")

    output_names = ["logits"] + [
        f"present.{i}.{kv}"
        for i in range(NUM_LAYERS)
        for kv in ("key", "value")
    ]

    # Prefill: empty KV cache
    attention_mask = np.ones((1, seq_len), dtype=np.int64)
    position_ids = np.arange(seq_len, dtype=np.int64)[np.newaxis, :]
    empty_kv = {
        f"past_key_values.{i}.{kv}": np.zeros(
            (1, NUM_KV_HEADS, 0, HEAD_DIM), dtype=np.float32
        )
        for i in range(NUM_LAYERS)
        for kv in ("key", "value")
    }

    prefill_inputs = {
        "inputs_embeds": inputs_embeds.astype(np.float32),
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        **empty_kv,
    }

    print(f"  Prefilling {seq_len} tokens...")
    t0 = time.perf_counter()
    outs = decoder_sess.run(output_names, prefill_inputs)
    t_prefill = time.perf_counter() - t0
    print(f"  Prefill: {t_prefill*1000:.1f}ms")

    logits = outs[0]  # [1, seq_len, vocab]
    past_kv = {output_names[j + 1]: outs[j + 1] for j in range(NUM_LAYERS * 2)}

    # Greedy decode loop
    generated_ids = []
    next_token = int(np.argmax(logits[0, -1, :]))
    generated_ids.append(next_token)

    print(f"  Generating (max {args.max_tokens} tokens)...")
    t_decode_start = time.perf_counter()
    decode_times = []

    for step in range(args.max_tokens - 1):
        if next_token == EOS_TOKEN_ID:
            break

        past_len = past_kv["present.0.key"].shape[2]

        # Embed single token
        token_embed = embed_sess.run(
            ["inputs_embeds"],
            {"input_ids": np.array([[next_token]], dtype=np.int64)},
        )[0]  # [1, 1, 576]

        attn_mask = np.ones((1, past_len + 1), dtype=np.int64)
        pos_ids = np.array([[past_len]], dtype=np.int64)

        kv_inputs = {
            f"past_key_values.{i}.{kv}": past_kv[f"present.{i}.{kv}"]
            for i in range(NUM_LAYERS)
            for kv in ("key", "value")
        }

        decode_inputs = {
            "inputs_embeds": token_embed.astype(np.float32),
            "attention_mask": attn_mask,
            "position_ids": pos_ids,
            **kv_inputs,
        }

        t_step = time.perf_counter()
        outs = decoder_sess.run(output_names, decode_inputs)
        dt = time.perf_counter() - t_step
        decode_times.append(dt)

        logits = outs[0]
        past_kv = {output_names[j + 1]: outs[j + 1] for j in range(NUM_LAYERS * 2)}

        next_token = int(np.argmax(logits[0, -1, :]))
        generated_ids.append(next_token)

        # Print token as it's generated
        partial = tok.decode(generated_ids)
        sys.stdout.write(f"\r  Generating... {len(generated_ids)} tokens: "
                         f"{partial[:60]}{'...' if len(partial) > 60 else ''}")
        sys.stdout.flush()

    t_decode_total = time.perf_counter() - t_decode_start

    # ── Results ───────────────────────────────────────────────────────────────
    output_text = tok.decode(generated_ids)
    n_tokens = len(generated_ids)

    print(f"\n\n{'='*60}")
    print(f"  Generated {n_tokens} tokens")
    print(f"{'='*60}")
    print(f"\n{output_text}\n")
    print(f"{'='*60}")
    print(f"  Timing Summary")
    print(f"{'='*60}")
    print(f"  Image preprocess:  {t_preproc*1000:8.1f} ms")
    print(f"  Vision encoder:    {t_vision*1000:8.1f} ms")
    print(f"  Token embedding:   {t_embed*1000:8.1f} ms")
    print(f"  Decoder prefill:   {t_prefill*1000:8.1f} ms  ({seq_len} tokens)")
    print(f"  Decoder decode:    {t_decode_total*1000:8.1f} ms  ({n_tokens} tokens)")
    if decode_times:
        dt_arr = np.array(decode_times) * 1000
        print(f"    Per-token mean:  {np.mean(dt_arr):8.1f} ms")
        print(f"    Per-token P50:   {np.percentile(dt_arr, 50):8.1f} ms")
        print(f"    Tokens/sec:      {n_tokens / t_decode_total:8.1f}")
    total = t_preproc + t_vision + t_embed + t_prefill + t_decode_total
    print(f"  Total E2E:         {total*1000:8.1f} ms")


if __name__ == "__main__":
    main()
