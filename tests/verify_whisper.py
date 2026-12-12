"""Independent FP64 Whisper Tiny Q8_0 reference for tests/whisper_test.cpp.

python tests/verify_whisper.py --runner build/release/whisper_test.exe \
    --input build/speech-fixtures/ko-01.wav --backend cpu

Requires NumPy. No external inference runtime or model conversion is needed.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import subprocess
import tempfile
import wave

from verify_qwen2 import Reader, np

try:
    from scipy.special import erf
except ImportError:
    # Preserve the NumPy-only path on machines without SciPy.
    def erf(x):
        return np.fromiter(map(math.erf, x.flat), np.float64, x.size).reshape(x.shape)


class Whisper(Reader):
    """Read the trusted Q8_0 GGUF using the Qwen2 oracle's GGUF primitives."""

    def __init__(self, path):
        self.buf, self.pos = path.read_bytes(), 4
        if self.buf[:4] != b"GGUF" or self.read("I") != 3:
            raise ValueError("expected GGUF v3")
        nt, nk = self.read("Q"), self.read("Q")
        self.meta, self.info, self.weights = {}, {}, {}
        for _ in range(nk):
            key = self.string()
            tag = self.read("I")
            if key in ("tokenizer.ggml.tokens", "stt.whisper.suppress_tokens",
                       "stt.whisper.begin_suppress_tokens"):
                if tag != 9:
                    raise ValueError(f"expected array for {key}")
                item = self.read("I")
                self.meta[key] = [self.value(item) for _ in range(self.read("Q"))]
            else:
                self.meta[key] = self.value(tag)
        if self.meta["stt.variant"] != "whisper-tiny":
            raise ValueError("expected Whisper Tiny")
        for _ in range(nt):
            key = self.string()
            dims = [self.read("Q") for _ in range(self.read("I"))]
            self.info[key] = dims, self.read("I"), self.read("Q")
        a = self.meta.get("general.alignment", 32)
        self.start = (self.pos + a - 1) // a * a

    def weight(self, name):
        # Full FP64 weights reused across many prefixes. Unlike the larger Qwen2
        # oracle this small model can keep even the tied vocabulary head in RAM.
        if name not in self.weights:
            self.weights[name] = self.tensor(name)
        return self.weights[name]

    def linear(self, name, x):
        y = x @ self.weight(name + ".weight").T
        if name + ".bias" in self.info:
            y += self.weight(name + ".bias")
        return y

    def convolution(self, name, x, stride):
        dims, kind, offset = self.info[name + ".weight"]
        if kind != 0 or len(dims) != 3:
            raise ValueError("expected FP32 convolution")
        w = np.frombuffer(self.buf, "<f4", math.prod(dims), offset + self.start).reshape(dims[::-1])
        padded = np.pad(x, ((1, 1), (0, 0)))
        y = sum(padded[j:j+len(x):stride] @ np.ascontiguousarray(w[:, :, j], dtype=np.float64).T for j in range(3))
        return gelu(y + self.tensor(name + ".bias"))


def gelu(x):
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def norm(m, x, name):
    y = x - x.mean(axis=1, keepdims=True)
    y /= np.sqrt((y*y).mean(axis=1, keepdims=True) + 1e-5)
    return m.weight(name + ".weight") * y + m.weight(name + ".bias")


def attention(m, name, x, source, causal=False, cross=None):
    def project(suffix, data):
        return m.linear(name+"."+suffix, data).reshape(len(data), 6, 64).transpose(1, 0, 2)
    q = project("q", x)
    if cross is not None and name in cross:
        k, v = cross[name]
    else:
        k, v = project("k", source), project("v", source)
        if cross is not None:
            cross[name] = k, v
    # Process one head at a time to avoid retaining all 6 x 1500 x 1500 logits.
    values = np.empty_like(q)
    for h in range(6):
        scores = q[h] @ k[h].T / 8
        if causal:
            scores[np.triu_indices(len(x), k=1)] = -np.inf
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        values[h] = scores @ v[h]
    return m.linear(name+".out", values.transpose(1, 0, 2).reshape(len(x), 384))


def ffn(m, x, block):
    y = gelu(m.linear(block + "ffn.fc1", norm(m, x, block + "norm_ffn")))
    return m.linear(block + "ffn.fc2", y)


def encode(m, pcm):
    pcm = np.pad(pcm.astype(np.float64), (0, 480000 - len(pcm)))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(pcm, 200, mode="reflect"), 400)
    power = abs(np.fft.rfft(windows[:-1:160] * m.weight("frontend.window"))) ** 2
    log_mel = np.log10(np.maximum(1e-10, power @ m.weight("frontend.mel_filterbank").T))
    mel = (np.maximum(log_mel, log_mel.max() - 8) + 4) / 4
    x = m.convolution("enc.conv.0", mel, 1)
    x = m.convolution("enc.conv.1", x, 2) + m.weight("enc.pos_emb.weight")
    for i in range(4):
        block = f"enc.blocks.{i}."
        y = norm(m, x, block + "norm_attn")
        x += attention(m, block+"attn", y, y)
        x += ffn(m, x, block)
    return mel, norm(m, x, "enc.final_norm")


def decode(m, encoder, prefix, cross=None, last_only=False):
    # Always recompute full causal self-attention. Only reuse projections of
    # the fixed audio sequence across prefixes of the same utterance.
    x = m.weight("dec.token_embd.weight")[prefix] + m.weight("dec.pos_emb.weight")[:len(prefix)]
    for i in range(4):
        block = f"dec.blocks.{i}."
        y = norm(m, x, block + "norm_self")
        x += attention(m, block + "self_attn", y, y, causal=True)
        x += attention(m, block + "cross_attn", norm(m, x, block + "norm_cross"), encoder, cross=cross)
        x += ffn(m, x, block)
    return m.linear("dec.token_embd", norm(m, x[-1:] if last_only else x, "dec.final_norm"))


def reference(m, pcm):
    mel, encoder = encode(m, pcm)
    scores = decode(m, encoder, [50258, 50264, 50359, 50364])
    return {"mel": mel, "encoder": encoder,
            **{f"position_{i}": row for i, row in enumerate(scores)}}


def verify(args):
    with wave.open(str(args.input), "rb") as f:
        if f.getparams()[:3] != (1, 2, 16000) or not 0 < f.getnframes() <= 480000:
            raise ValueError("expected 16 kHz mono int16 WAV, up to 30 seconds")
        pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("<f4") / 32768
    expected = reference(Whisper(args.model), pcm)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        raw, path = Path(tmp)/"pcm.f32", Path(tmp)/"probe.f32"
        pcm.tofile(raw)
        subprocess.run([args.runner, "--dump", args.model, raw, path, args.backend], check=True)
        actual = np.fromfile(path, "<f4")
    report = {}
    for key, ref in expected.items():
        candidate, actual = actual[:ref.size].reshape(ref.shape), actual[ref.size:]
        diff = np.abs(candidate - ref)
        passed = np.all(np.isfinite(diff)) and np.all(diff <= args.atol + args.rtol * abs(ref))
        row = dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                   rmse=float(np.sqrt(np.mean(diff**2))))
        if key == "encoder":
            # Some padded positions are sensitive to FP32 reductions after
            # four layers of bidirectional attention. Keep the per-element
            # test for real audio, and bound both peak and RMS drift on the
            # remaining padded positions. Report these errors separately.
            n = (len(pcm) + 319) // 320
            row["audio_max_abs"] = float(diff[:n].max())
            row["padding_max_abs"] = float(diff[n:].max(initial=0))
            passed = (np.all(diff[:n] <= args.atol + args.rtol * abs(ref[:n]))
                      and row["padding_max_abs"] <= 0.01 and row["rmse"] <= 1e-4)
        if key.startswith("position"):
            row.update(ref_top5=np.argsort(-ref)[:5].tolist(), top5=np.argsort(-candidate)[:5].tolist())
            passed = passed and row["ref_top5"][0] == row["top5"][0]
        report[key] = dict(row, passed=bool(passed))
    if actual.size:
        raise ValueError("unexpected extra output")
    print(json.dumps(dict(backend=args.backend, atol=args.atol, rtol=args.rtol, checks=report), indent=2))
    return 0 if all(r["passed"] for r in report.values()) else 1


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="whisper_test.exe")
    parser.add_argument("--model", type=Path, default=Path("models/whisper-tiny-Q8_0.gguf"))
    parser.add_argument("--input", type=Path, default=Path("build/speech-fixtures/ko-01.wav"))
    parser.add_argument("--backend", choices=("cpu", "scalar", "cuda"), default="cpu")
    parser.add_argument("--scratch", type=Path, default=Path("build/reference"))
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    raise SystemExit(verify(parser.parse_args()))
