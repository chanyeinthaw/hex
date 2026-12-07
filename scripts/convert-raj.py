#!/usr/bin/env python3
"""Convert a Raj MLX checkpoint (0.6B or 1.7B) into a transcribe.cpp Q8_0 GGUF."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

CHECKPOINT_FILES = (
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
)


def unpack_affine(packed, scales, biases, bits):
    """Restore MLX's row-major affine groups for the upstream Qwen converter."""
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    codes = ((packed[..., None] >> shifts) & ((1 << bits) - 1)).reshape(
        *scales.shape, -1
    )
    weights = codes.astype(np.float32) * scales[..., None] + biases[..., None]
    return weights.reshape(packed.shape[0], -1)


def prepare_checkpoint(source: Path, destination: Path) -> None:
    config = json.loads((source / "config.json").read_text())
    quantization = config.pop("quantization")
    text_config = config["thinker_config"]["text_config"]
    if not text_config["tie_word_embeddings"]:
        raise ValueError("transcribe.cpp requires tied Qwen3-ASR token embeddings")

    config["support_languages"] = ["my", "English"]
    (destination / "config.json").write_text(json.dumps(config))
    for filename in CHECKPOINT_FILES:
        shutil.copyfile(source / filename, destination / filename)

    weights = {}
    with safe_open(source / "model.safetensors", framework="numpy") as checkpoint:
        keys = set(checkpoint.keys())
        for suffix in ("weight", "scales", "biases"):
            embedding = checkpoint.get_tensor(f"model.embed_tokens.{suffix}")
            head = checkpoint.get_tensor(f"lm_head.{suffix}")
            if not np.array_equal(embedding, head):
                raise ValueError("Raj's output head differs from its token embeddings")

        for key in sorted(keys):
            if key.startswith("lm_head.") or key.endswith((".scales", ".biases")):
                continue
            tensor = checkpoint.get_tensor(key)
            layer = key.removesuffix(".weight")
            if key.endswith(".weight") and f"{layer}.scales" in keys:
                layer_quantization = quantization.get(layer, quantization)
                tensor = unpack_affine(
                    tensor,
                    checkpoint.get_tensor(f"{layer}.scales").astype(np.float32),
                    checkpoint.get_tensor(f"{layer}.biases").astype(np.float32),
                    layer_quantization["bits"],
                )
            if key.startswith("audio_tower.conv2d") and key.endswith(".weight"):
                tensor = tensor.transpose(0, 3, 1, 2)
            weights[f"thinker.{key}"] = (
                torch.from_numpy(np.array(tensor, copy=True))
                .to(torch.bfloat16)
                .contiguous()
            )
    save_file(weights, destination / "model.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Install numpy, safetensors, torch, gguf, and librosa. "
            "Download mlx/ from https://huggingface.co/aungzaythant/Raj-0.6B "
            "or Raj-1.7B. Use the transcribe.cpp revision pinned by Hex."
        ),
    )
    parser.add_argument(
        "source", type=Path, help="mlx directory from the Raj model repository"
    )
    parser.add_argument("output", type=Path, help="path for the new Q8_0 GGUF")
    parser.add_argument("--size", choices=("0.6b", "1.7b"), default="0.6b")
    parser.add_argument(
        "--converter",
        type=Path,
        required=True,
        help="transcribe.cpp's scripts/convert-qwen3_asr.py",
    )
    parser.add_argument(
        "--quantizer",
        type=Path,
        required=True,
        help="compiled transcribe-quantize executable",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} already exists")

    with TemporaryDirectory(prefix="raj-conversion-", dir=output.parent) as work:
        stage = Path(work)
        prepare_checkpoint(args.source, stage)
        intermediate = stage / "raj-bf16.gguf"
        quantized = stage / "raj-q8_0.gguf"
        subprocess.run(
            [
                sys.executable,
                str(args.converter),
                str(stage),
                str(intermediate),
                "--variant",
                f"qwen3-asr-{args.size}",
                "--repo-id",
                f"aungzaythant/Raj-{args.size.upper()}",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(args.quantizer.resolve()),
                str(intermediate),
                str(quantized),
                "--quant",
                "Q8_0",
            ],
            check=True,
        )
        quantized.replace(output)


if __name__ == "__main__":
    main()
