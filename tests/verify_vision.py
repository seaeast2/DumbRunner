"""Compare native Qwen3.5-0.8B vision stages against NumPy FP64 + Pillow.

python tests/verify_vision.py --exe build/release/vision_test.exe [--cuda] [--safetensors]
"""

import argparse
import json
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from PIL import Image


class Weights:
    """Independent GGUF reader for this trusted single-file F16 projector."""

    def __init__(self, buf):
        self.buf = buf

        def read(fmt):
            return struct.unpack("<" + fmt, buf.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return buf.read(read("Q")).decode()

        def skip(tag):
            if tag == 8:
                string()
            elif tag == 9:
                item = read("I")
                for _ in range(read("Q")):
                    skip(item)
            else:
                read("BbHhIif?xxQqd"[tag])

        if buf.read(4) != b"GGUF" or read("I") != 3:
            raise ValueError("expected GGUF v3")
        count = read("Q")
        for _ in range(read("Q")):
            string()
            skip(read("I"))
        self.index = {}
        for _ in range(count):
            name = string()
            shape = tuple(read("Q") for _ in range(read("I")))[::-1]
            self.index[name] = (shape, {0: "<f4", 1: "<f2"}[read("I")], read("Q"))
        self.base = (buf.tell() + 31) & ~31

    def raw(self, name):
        shape, dtype, offset = self.index[name]
        return np.ndarray(shape, dtype, self.buf, self.base + offset)

    def __getitem__(self, name):
        return self.raw(name).astype(np.float64)

    def linear(self, x, name):
        return x @ self[name + ".weight"].T + self[name + ".bias"]

    def norm(self, x, name):
        unit = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
        return unit * self[name + ".weight"] + self[name + ".bias"]


def safetensors_fixture(m, directory):
    """Repack only the visual subtree using HF names, including the unsplit Conv3d kernel."""
    names = {"mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2",
             "v.post_ln": "merger.norm", "v.patch_embd": "patch_embed.proj",
             "v.position_embd": "pos_embed"}
    blocks = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1",
              "ffn_down": "mlp.linear_fc2", "ln1": "norm1", "ln2": "norm2"}
    parts = [{}, {}]
    for key in m.index:
        if key == "v.patch_embd.weight.1":
            continue
        prefix, suffix = key.rsplit(".", 1)
        data = m.raw(key)
        if prefix.startswith("v.blk."):
            _, _, layer, op = prefix.split(".")
            mapped = f"blocks.{layer}.{blocks[op]}"
            part = int(layer) % 2
        else:
            mapped, part = names[prefix], 0
        if key == "v.patch_embd.weight":
            data = np.stack((data, m.raw(key + ".1")), axis=2)
        parts[part][f"model.visual.{mapped}.{suffix}"] = data
    index = {"weight_map": {}, "metadata": {"total_size": 0}}
    for i, weights in enumerate(parts):
        filename = f"visual-{i}.safetensors"
        header, offset = {}, 0
        for name, tensor in weights.items():
            index["weight_map"][name] = filename
            header[name] = {"shape": tensor.shape, "dtype": {2: "F16", 4: "F32"}[tensor.itemsize],
                            "data_offsets": [offset, offset + tensor.nbytes]}
            offset += tensor.nbytes
        index["metadata"]["total_size"] += offset
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)
        with (directory / filename).open("xb") as file:
            file.write(struct.pack("<Q", len(blob)))
            file.write(blob)
            for tensor in weights.values():
                file.write(memoryview(tensor))
    path = directory / "model.safetensors.index.json"
    path.write_text(json.dumps(index))
    return path


def reference(m):
    # Deliberately non-square, with nonconstant and distinct RGB channels.
    y, x = np.indices((128, 192))
    rgb = np.stack([11 * x + y, 5 * y + x // 7, x ^ y], axis=-1).astype(np.uint8)
    image = Image.fromarray(rgb).resize((96, 64), Image.Resampling.BICUBIC)
    grid = np.asarray(image).astype(np.float64) / 127.5 - 1
    patches = grid.reshape(2, 2, 16, 3, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5).reshape(24, -1)
    yield "patches", patches

    # Expand temporal dimension explicitly. The native code folds the two kernels.
    pixels = np.repeat(patches.reshape(24, 3, 1, 16, 16), 2, axis=2)
    projection = np.stack([m["v.patch_embd.weight"], m["v.patch_embd.weight.1"]], axis=2)
    x = pixels.reshape(24, -1) @ projection.reshape(768, -1).T + m["v.patch_embd.bias"]
    order = np.arange(24).reshape(2, 2, 3, 2).transpose(0, 2, 1, 3).ravel()
    coords = np.column_stack(np.unravel_index(order, (4, 6)))
    pos = coords * np.array([47 / 3, 47 / 5])
    table = m["v.position_embd.weight"].reshape(48, 48, -1)
    for dy, dx in np.ndindex(2, 2):
        indices = pos.astype(int) + [dy, dx]
        weight = np.prod(1 - np.abs(pos - indices), axis=1)
        row, col = indices.clip(0, 47).T
        x += table[row, col] * weight[:, None]
    yield "positions", x

    angles = (coords[..., None] * 10000 ** (-np.arange(16) / 16)).reshape(24, 1, 32)
    rotation = np.exp(1j * angles)

    def rotate(a):
        z = (a[..., :32] + 1j * a[..., 32:]) * rotation
        return np.concatenate((z.real, z.imag), axis=-1).transpose(1, 0, 2)

    for i in range(12):
        p = f"v.blk.{i}."
        qkv = m.linear(m.norm(x, p + "ln1"), p + "attn_qkv")
        q, k, v = qkv.reshape(24, 3, 12, 64).transpose(1, 0, 2, 3)
        logits = rotate(q) @ rotate(k).transpose(0, 2, 1) / 8
        scores = np.exp(logits - logits.max(-1, keepdims=True))
        att = (scores / scores.sum(-1, keepdims=True)) @ v.transpose(1, 0, 2)
        x = x + m.linear(att.transpose(1, 0, 2).reshape(24, -1), p + "attn_out")
        h = m.linear(m.norm(x, p + "ln2"), p + "ffn_up")
        h *= 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h ** 3)))
        x = x + m.linear(h, p + "ffn_down")
        yield f"block{i}", x

    h = m.linear(m.norm(x, "v.post_ln").reshape(6, -1), "mm.0")
    h *= 0.5 * (1 + np.vectorize(math.erf)(h / np.sqrt(2)))
    yield "features", m.linear(h, "mm.2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/mmproj-Qwen3.5-0.8B-F16.gguf"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--safetensors", action="store_true",
                        help="also verify a temporary two-shard Safetensors copy (~205 MB)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as out, args.model.open("rb") as f:
        def run(model, dest):
            subprocess.run([args.exe.resolve(), model, dest] + (["--cuda"] if args.cuda else []), check=True)

        run(args.model, out)
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            m = Weights(buf)
            if args.safetensors:
                dest = Path(out) / "hf"
                dest.mkdir()
                run(safetensors_fixture(m, dest), dest)
            for name, expected in reference(m):
                actual = np.fromfile(Path(out) / (name + ".f32"), "<f4").reshape(expected.shape)
                if args.safetensors:
                    other = np.fromfile(dest / (name + ".f32"), "<f4").reshape(expected.shape)
                    np.testing.assert_array_equal(actual, other, err_msg=f"Safetensors mismatch at {name}")
                diff = actual - expected
                rel = np.linalg.norm(diff) / np.linalg.norm(expected)
                peak = np.max(np.abs(diff))
                print(f"{name:12} max_abs={peak:.7g} rel_l2={rel:.7g}")
                if not (rel < 1e-4 and peak < 1e-4 * max(1, np.abs(expected).max())):
                    raise ValueError(f"mismatch at {name}")


if __name__ == "__main__":
    main()
