"""Run the selected real GGUFs. No downloads. Logs go to a fresh build/ directory."""
import argparse
import array
import hashlib
import json
import math
import pathlib
import re
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--exe", type=pathlib.Path, default=root / "build/release/DumbRunner.exe")
parser.add_argument("--qwen", type=pathlib.Path)
parser.add_argument("--ministral", type=pathlib.Path)
parser.add_argument("--only", choices=["qwen", "ministral"])
parser.add_argument("--stress-only", action="store_true", help="128 natural input tokens and 32 decode steps")
parser.add_argument("--reserve-mib", type=int, default=512)
args = parser.parse_args()
out = pathlib.Path(tempfile.mkdtemp(prefix="verify-", dir=root / "build"))
print("Logs", out, flush=True)


def invoke(label, *cmd):
    print(label, flush=True)
    result = subprocess.run([str(args.exe.resolve()), *map(str, cmd)], capture_output=True)
    (out / (label + ".out")).write_bytes(result.stdout)
    (out / (label + ".log")).write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf8", "replace"))
    return result.stdout.decode("utf8", "replace")


def choose(explicit, pattern):
    if explicit:
        return explicit
    candidates = [p for p in (root / "models").rglob("*.gguf")
                  if re.search(pattern, p.name, re.I) and "mmproj" not in p.name.lower()
                  and (not re.search(r"-\d{5}-of-", p.name) or "-00001-of-" in p.name)]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one {pattern} in models/, found {candidates}. Specify a path.")
    return candidates[0]


def stress_test(name, path, full, target):
    # Tekken IDs below 1000 include reserved slots. Form a real chat turn,
    # keeping both the header and the final question when trimming the context.
    prompt = ("The classroom is quiet. Students are practicing counting in English. " * 24
              + "Write the English names of all numbers from one to fifty, in order. "
                "Separate them with commas. Begin with one, two, three and continue to fifty.")
    text = invoke(name+"-tokenize", "tokenize", path, "--chat", "--prompt", prompt)
    tokens = json.loads(text.splitlines()[0])
    if len(tokens) < 128:
        raise ValueError("stress prompt too short")
    ids = tokens[:4] + tokens[-124:]
    stress = invoke(name+"-128x32", "run", path, *target, "--ids",
                    ",".join(map(str, ids)), "--max-new", 33, "--no-eos")
    data = json.loads(stress)
    if data["input_tokens"] != 128 or len(data["ids"]) != 33 or data["d2h_bytes"] != 33*4:
        raise AssertionError("wrong token or transfer count")
    if data["h2d_bytes"] != (0 if full else 160 * 5120 * 4):
        raise AssertionError("unexpected boundary transfers")
    answer = invoke(name+"-decode", "tokenize", path, "--ids", ",".join(map(str, data["ids"])))
    print(answer, flush=True)
    if len(set(data["ids"])) < 4 or not all(x in answer.lower() for x in ("one", "two", "three")):
        raise AssertionError("check the decoded counting sequence")
    return data


def run_model(name, path, full):
    meta = invoke(name + "-inspect", "inspect", path, "--verbose")
    if not re.search(r"architecture=" + ("qwen35" if full else "m(inistral|istral)3") + r"\b", meta):
        raise ValueError("unexpected architecture")
    expected = ("block_count=32", "embedding_length=4096") if full else ("block_count=40", "embedding_length=5120")
    if not all(k in meta for k in expected) or not re.search(r"Q[45]_K=", meta, re.I):
        raise ValueError("expected the selected K-quantized model size")
    size = int(re.search(r"weight_bytes=(\d+)", meta)[1])
    target = ["--backend", "cuda" if full else "hybrid", "--ctx", 8192,
              "--reserve-mib", args.reserve_mib, "--chunk", 8]
    plan = invoke(name + "-plan", "plan", path, *target)
    gpu_layers = int(re.search(r"GPU layers=(\d+)", plan)[1])
    if (full and gpu_layers != 32) or (not full and not 0 < gpu_layers < 40):
        raise AssertionError(plan)
    print(plan, flush=True)
    if args.stress_only:
        stress_test(name, path, full, target)
        return
    logits = []
    for label, backend in (("cpu", ["--backend", "avx2", "--ctx", 64]), ("target", target)):
        scores = out / f"{name}-{label}.f32"
        invoke(name + "-" + label, "run", path, *backend, "--ids", "1,42,123",
               "--max-new", 1, "--logits-file", scores, "--dump-logits")
        values = array.array("f")
        values.frombytes(scores.read_bytes())
        if not values or not all(map(math.isfinite, values)):
            raise ValueError("empty or non-finite logits")
        logits.append(values)
    a, b = logits
    if len(a) != len(b):
        raise ValueError("wrong output size")
    errors = [abs(x-y) for x,y in zip(a,b)]
    top = [sorted(range(len(v)), key=v.__getitem__, reverse=True)[:5] for v in logits]
    print(name, "logits", max(errors), sum(errors)/len(a), top, flush=True)
    if top[0][0] not in top[1] or top[1][0] not in top[0] or sum(errors)/len(a) > 0.05:
        raise AssertionError("inspect CPU/GPU logit mismatch")
    metrics = out / (name + ".json")
    chat = invoke(name+"-chat", "run", path, *target, "--chat", "--prompt",
                  "What is the capital of France? Answer in one short sentence.", "--max-new", 32, "--json", metrics)
    print(chat, flush=True)
    info = json.loads(metrics.read_text(encoding="utf8"))
    if not info["gpu_gemv"] or (full and (info["cpu_gemv"] or info["h2d_bytes"])) or (not full and not info["cpu_gemv"]):
        raise AssertionError("unexpected backend")
    if "paris" not in chat.split('{"input_tokens"')[0].lower():
        raise AssertionError("check generated text")
    # Fixed input/decode counts independent of early EOS. No extra full-logits downloads.
    data = stress_test(name, path, full, target)
    with path.open("rb") as model:
        sha = hashlib.file_digest(model, "sha256").hexdigest()
    summary = dict(file=path.name, sha256=sha, weight_bytes=size, gpu_layers=gpu_layers,
                   max_abs=max(errors), mean_abs=sum(errors)/len(a), top5=top, chat=info, stress=data)
    (out / (name + "-summary.json")).write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(name, "passed", flush=True)


print(invoke("doctor", "doctor"), flush=True)
if args.only != "ministral":
    run_model("qwen", choose(args.qwen, r"qwen3[._-]?5.*9b"), True)
if args.only != "qwen":
    run_model("ministral", choose(args.ministral, r"ministral.*14b"), False)
