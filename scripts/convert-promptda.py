#!/usr/bin/env python3
"""Pack the approved PromptDA ViT-S checkpoint for WebGPU (requires PyTorch and NumPy)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1] / "public/data/models"
CHECKPOINT_SHA256 = "51b99fef5e3c467f3ccd12f2f4687220e7f1e88f6a07fe21f7a66adffca2af99"
SOURCE = "https://huggingface.co/depth-anything/prompt-depth-anything-vits"
REVISION = "bdc8715134ff95362ffd0402748c6f08071bc1e4"
SHARD_BYTES = 16 * 1024**2
ALIGNMENT = 256  # WebGPU storage binding alignment in bytes.


def pack_tensor(name, tensor):
    tensor = tensor.to(dtype=torch.float32)
    if re.fullmatch(r"pretrained\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])\.weight", name):
        # Toolkit matmul consumes [input, output].
        tensor = tensor.T
    elif re.fullmatch(r"depth_head\.resize_layers\.[01]\.(weight|bias)", name):
        # The transpose convolution has kernel = stride and no overlap. A 1x1
        # convolution produces the subpixels, which the shader then interleaves.
        stride = 4 if name.split(".")[2] == "0" else 2
        if name.endswith(".bias"):
            tensor = tensor.repeat_interleave(stride**2)
        else:
            inputs, outputs, _, _ = tensor.shape
            tensor = tensor.permute(1, 2, 3, 0).reshape(outputs * stride**2, inputs, 1, 1)
    return tensor.contiguous().numpy().astype("<f4", copy=False)


def convert(checkpoint, output):
    with checkpoint.open("rb") as source_file:
        digest = hashlib.file_digest(source_file, "sha256").hexdigest()
        if digest != CHECKPOINT_SHA256:
            raise ValueError(f"Unexpected checkpoint SHA-256: {digest}")
        source_file.seek(0)
        state = torch.load(source_file, map_location="cpu", weights_only=True)["state_dict"]

    output.mkdir(parents=True, exist_ok=True)
    layout = {
        "model": "prompt-depth-anything-vits",
        "source": SOURCE,
        "revision": REVISION,
        "license": "Apache-2.0",
        "checkpointSha256": digest,
        "bufferLengths": [],
        "shardFiles": [],
        "sha256": [],
        "tensors": {},
    }
    shard = bytearray()
    with TemporaryDirectory(prefix="promptda-", dir=output) as temporary:
        staging = Path(temporary)

        def flush():
            sha256 = hashlib.sha256(shard).hexdigest()
            filename = f"promptda-{len(layout['shardFiles'])}-{sha256[:12]}.f32"
            path = staging / filename
            path.write_bytes(shard)
            path.replace(output / filename)
            layout["bufferLengths"].append(len(shard) // 4)
            layout["shardFiles"].append(filename)
            layout["sha256"].append(sha256)
            shard.clear()

        for key, tensor in state.items():
            name = key.removeprefix("pipeline.")
            # There is no masked RGB token or skip input at the deepest fusion level.
            if name == "pretrained.mask_token" or name.startswith("depth_head.scratch.refinenet4.resConfUnit1."):
                continue
            values = pack_tensor(name, tensor)
            padding = -len(shard) % ALIGNMENT
            if len(shard) + padding + values.nbytes > SHARD_BYTES:
                flush()
                padding = 0
            shard.extend(bytes(padding))
            layout["tensors"][name] = {
                "buffer": len(layout["shardFiles"]),
                "offset": len(shard) // 4,
                "shape": list(values.shape),
            }
            shard.extend(values.tobytes())
        if shard:
            flush()
        manifest = staging / "promptda-vits-layout.json"
        manifest.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
        manifest.replace(output / manifest.name)

    tensor_count = sum(math.prod(tensor["shape"]) for tensor in layout["tensors"].values())
    print(f"Packed {tensor_count:,} floats in {len(layout['shardFiles'])} shards at {output}")
    print(f"Checkpoint SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "raw/prompt-depth-anything-vits.ckpt")
    parser.add_argument("--output", type=Path, default=ROOT / "promptda-vits")
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
