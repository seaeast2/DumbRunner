"""Independent Qwen2 GGUF oracle. Requires Python 3 and NumPy only.

python tests/verify_qwen2.py --runner build/ninja-cpu/DumbRunner.exe \
    --model build/reference/qwen2.5-0.5b-instruct-q8_0.gguf --ids 1,42,123

The reference uses float64, dense causal attention, and all input positions
at once. The candidate is invoked separately for every full prefix.
"""

import argparse
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np


class Reader:
    """Minimal independent reader for the trusted single-file Q8_0 test model."""

    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
               6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    q8 = np.dtype([("d", "<f2"), ("q", "i1", (32,))])

    def read(self, fmt):
        value, = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return value

    def string(self):
        n = self.read("Q")
        self.pos += n
        return self.buf[self.pos - n:self.pos].decode("utf-8")

    def value(self, tag):
        if tag == 8:
            return self.string()
        if tag == 9:
            item, count = self.read("I"), self.read("Q")
            # No tokenizer data is needed when verifying fixed token IDs.
            if item == 8:
                for _ in range(count):
                    size = self.read("Q")
                    self.pos += size
            else:
                self.pos += count * struct.calcsize("<" + self.scalars[item])
            return None
        return self.read(self.scalars[tag])

    def __init__(self, buf):
        self.buf, self.pos = buf, 4
        if buf[:4] != b"GGUF" or self.read("I") != 3:
            raise ValueError("expected GGUF v3")
        tensors, fields = self.read("Q"), self.read("Q")
        self.meta, self.info = {}, {}
        for _ in range(fields):
            name = self.string()
            self.meta[name] = self.value(self.read("I"))
        if self.meta["general.architecture"] != "qwen2" or self.meta.get("split.count", 1) != 1:
            raise ValueError("expected a single qwen2 GGUF")
        for _ in range(tensors):
            name = self.string()
            dims = [self.read("Q") for _ in range(self.read("I"))]
            self.info[name] = (dims, self.read("I"), self.read("Q"))
        alignment = self.meta.get("general.alignment", 32)
        self.start = (self.pos + alignment - 1) // alignment * alignment

    def tensor(self, name, first=0, count=None):
        dims, kind, offset = self.info[name]
        n, rows = dims[0], dims[1] if len(dims) == 2 else 1
        if count is None:
            count = rows - first
        if not 0 <= first < rows or not 0 < count <= rows - first:
            raise IndexError(name)
        offset += self.start
        if kind == 0:
            a = np.frombuffer(self.buf, "<f4", count * n, offset + first * n * 4)
            result = a.astype(np.float64)
        elif kind == 8 and n % 32 == 0:
            blocks = np.frombuffer(self.buf, self.q8, count * n // 32,
                                   offset + first * n // 32 * self.q8.itemsize)
            result = blocks["q"].astype(np.float64) * blocks["d"][:, None]
        else:
            raise ValueError(f"unsupported {name} type {kind} or shape {dims}")
        return result.reshape((count, n) if len(dims) == 2 else (n,))

    def linear(self, name, x):
        # Chunk by output rows, including the large vocabulary projection.
        rows = self.info[name + ".weight"][0][1]
        out = np.empty((len(x), rows))
        for first in range(0, rows, 2048):
            count = min(2048, rows - first)
            w = self.tensor(name + ".weight", first, count)
            out[:, first:first + count] = x @ w.T
        if name + ".bias" in self.info:
            out += self.tensor(name + ".bias")
        return out


def reference(model, ids):
    cfg = model.meta
    t = len(ids)
    heads = cfg["qwen2.attention.head_count"]
    groups = cfg["qwen2.attention.head_count_kv"]
    dim = cfg["qwen2.embedding_length"] // heads
    eps = cfg["qwen2.attention.layer_norm_rms_epsilon"]
    theta = cfg["qwen2.rope.freq_base"]
    inv_freq = theta ** (-np.arange(0, dim, 2) / dim)
    angle = np.outer(np.arange(t), inv_freq)[:, None, :]
    cosine, sine = np.cos(angle), np.sin(angle)
    causal = np.triu(np.ones((t, t), dtype=bool), 1)

    def norm(x, name):
        return model.tensor(name) * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    def rope(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a * cosine - b * sine, a * sine + b * cosine), axis=-1)

    x = np.vstack([model.tensor("token_embd.weight", token, 1) for token in ids])
    for layer in range(cfg["qwen2.block_count"]):
        prefix = f"blk.{layer}."
        u = norm(x, prefix + "attn_norm.weight")
        q = rope(model.linear(prefix + "attn_q", u).reshape(t, heads, dim))
        k = rope(model.linear(prefix + "attn_k", u).reshape(t, groups, dim))
        v = model.linear(prefix + "attn_v", u).reshape(t, groups, dim)
        k = np.repeat(k, heads // groups, axis=1)
        v = np.repeat(v, heads // groups, axis=1)
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(dim)
        scores[:, causal] = -np.inf
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        values = np.einsum("hts,shd->thd", probs, v).reshape(t, -1)
        x += model.linear(prefix + "attn_output", values)
        u = norm(x, prefix + "ffn_norm.weight")
        gate = model.linear(prefix + "ffn_gate", u)
        up = model.linear(prefix + "ffn_up", u)
        x += model.linear(prefix + "ffn_down", gate / (1 + np.exp(-gate)) * up)
    output = "output" if "output.weight" in model.info else "token_embd"
    return model.linear(output, norm(x, "output_norm.weight"))


def verify(args):
    ids = [int(s) for s in args.ids.split(",")]
    if not 1 <= len(ids) <= 64:
        raise ValueError("expected 1 to 64 test IDs")
    with args.model.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        expected = reference(Reader(data), ids)
    if not np.isfinite(expected).all():
        raise ArithmeticError("nonfinite reference scores")
    args.scratch.mkdir(parents=True, exist_ok=True)
    report = []
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        for i, ref in enumerate(expected):
            path = Path(tmp) / f"position-{i}.bin"
            cmd = [str(args.runner.resolve()), "run", str(args.model), "--backend", args.backend,
                   "--ids", ",".join(map(str, ids[:i + 1])), "--kv", "f32", "--max-new", "1",
                   "--logits-file", str(path)]
            if args.gpu_layers is not None:
                cmd += ["--gpu-layers", str(args.gpu_layers)]
            result = subprocess.run(cmd, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr.decode("utf-8", "replace"))
            out = np.fromfile(path, "<f4")
            if out.shape != ref.shape or not np.isfinite(out).all():
                raise ValueError(f"invalid candidate output at position {i}")
            diff = np.abs(out - ref)
            top_ref = np.argsort(-ref)[:5].tolist()
            top_out = np.argsort(-out)[:5].tolist()
            passed = top_ref[0] == top_out[0] and np.all(diff <= args.atol + args.rtol * np.abs(ref))
            report.append(dict(position=i, max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                               largest_error_id=int(diff.argmax()), ref_top5=top_ref, actual_top5=top_out,
                               passed=bool(passed)))
    print(json.dumps(dict(model=args.model.name, backend=args.backend, ids=ids, vocab=expected.shape[1],
                          atol=args.atol, rtol=args.rtol, positions=report), indent=2))
    return 0 if all(p["passed"] for p in report) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ids", default="1,42,123")
    parser.add_argument("--backend", default="avx2", choices=["scalar", "avx2", "cuda", "hybrid"])
    parser.add_argument("--gpu-layers", type=int)
    parser.add_argument("--scratch", type=Path, default=Path("build/reference"))
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    raise SystemExit(verify(parser.parse_args()))
