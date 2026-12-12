"""Record CPU scaling, teacher-forced quality, and optional hybrid chunk timings."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--exe", type=Path, default=Path("build/release/DumbRunner.exe"))
parser.add_argument("--model", type=Path, default=Path("build/reference/qwen2.5-0.5b-instruct-q8_0.gguf"))
parser.add_argument("--hybrid", action="store_true")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--prefill", type=int, default=32)
parser.add_argument("--decode", type=int, default=8)
parser.add_argument("--quality", action="store_true")
args = parser.parse_args()


def invoke(*cmd):
    r = subprocess.run([args.exe, *map(str, cmd)], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode("utf8", "replace"))
    return r.stdout.decode("utf8", "replace").strip()


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quality():
    sentence = "The capital of France is Paris."
    ids = json.loads(invoke("tokenize", args.model, "--prompt", sentence).splitlines()[0])
    scores = []
    reference = None
    for kv, activation, backend in (("f32", "f32", "avx2"), ("f16", "f32", "avx2"),
                                    ("f32", "i8x32", "avx2"), ("f32", "i8x32", "generated")):
        loss = 0.0
        greedy = []
        for pos in range(1, len(ids)):
            with tempfile.TemporaryDirectory(dir=folder) as d:
                path = Path(d) / "logits.bin"
                invoke("run", args.model, "--ids", ",".join(map(str, ids[:pos])),
                       "--backend", backend, "--activation", activation, "--kv", kv, "--max-new", 1,
                       "--strict-backend", "--logits-file", path)
                logits = array.array("f")
                logits.frombytes(path.read_bytes())
            high = max(logits)
            greedy.append(logits.index(high))
            loss += high + math.log(math.fsum(math.exp(x-high) for x in logits)) - logits[ids[pos]]
        if reference is None:
            reference = greedy
        scores.append(dict(kv=kv, activation=activation, backend=backend, greedy=greedy,
                           mean_nll=loss/len(greedy),
                           agreement=sum(a==b for a,b in zip(reference, greedy))/len(greedy)))
        print(scores[-1], flush=True)
    return dict(sentence=sentence, ids=ids, results=scores)


folder = Path(tempfile.mkdtemp(prefix="evaluation-", dir="build"))
print(folder, flush=True)
head = subprocess.run(["git","rev-parse","--verify","HEAD"], capture_output=True, text=True)
details = dict(commit=head.stdout.strip() or None, exe_sha256=hash_file(args.exe),
               model_sha256=hash_file(args.model), os=platform.platform(),
               doctor=invoke("doctor"), runs=[])
output = folder/"results.json"


def bench(*flags):
    data = json.loads(invoke("bench","model",args.model,"--prefill",args.prefill,
                            "--decode",args.decode,"--warmup",2,"--repeats",args.repeats,*flags))
    print(flags, data["prefill_tps"], data["decode_tps"], flush=True)
    details["runs"].append(dict(options=flags, **data))
    output.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf8")


if args.hybrid:
    # One chunk forces serial stages. Four chunks let the suffix overlap the next prefix.
    for chunk in (args.prefill, max(1, args.prefill//4)):
        bench("--backend","hybrid","--gpu-layers",12,"--chunk",chunk)
else:
    details["korean"] = invoke("run", args.model, "--chat", "--prompt", "대한민국의 수도는 어디인가요?",
                               "--backend", "avx2", "--max-new", 24)
    print(details["korean"].encode("unicode_escape").decode("ascii"), flush=True)
    if not details["korean"]:
        raise RuntimeError("empty generation")
    for threads in (1, 2, 3, 4):
        bench("--backend", "avx2", "--threads", threads)
    if args.quality:
        details["quality"] = quality()
        output.write_text(json.dumps(details,indent=2,ensure_ascii=False),encoding="utf8")
