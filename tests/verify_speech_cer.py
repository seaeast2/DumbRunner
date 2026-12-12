"""Compare an existing Korean CLI evaluation to independent greedy FP64 ASR.

python tests/verify_speech_cer.py --report build/speech-evaluation.json

Input is the 20+ clean single-window WAVs and their known text. The oracle
reads the exact Q8_0 GGUF, never calls the runner and never conditions on
either reference text or candidate output. Reuses verify_whisper's NumPy
model. SciPy is optional and speeds up GELU. Set OPENBLAS_NUM_THREADS before
starting Python to select a different CPU thread count.
"""

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from evaluate_speech import digest, edits, normalize, samples
from verify_whisper import Whisper, encode, decode, np


# Whisper's GPT-2 byte alphabet. Concatenate pieces before decoding UTF-8.
def byte_map():
    literal = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [i for i in range(256) if i not in literal]
    return {**{chr(i): i for i in literal}, **{chr(256 + j): i for j, i in enumerate(other)}}


def greedy(m, encoder):
    words = m.meta["tokenizer.ggml.tokens"]
    eot, sot, ko, task, silence, ts = (words.index(token) for token in (
        "<|endoftext|>", "<|startoftranscript|>", "<|ko|>", "<|transcribe|>",
        "<|nocaptions|>", "<|0.00|>"))
    cache = {}
    initial = decode(m, encoder, [sot], cache)[0]
    no_speech = math.exp(initial[silence] - np.logaddexp.reduce(initial))
    generated, logprob = [], 0.0
    for step in range(m.meta["stt.whisper.decoder.max_target_positions"] // 2):
        logits = decode(m, encoder, [sot, ko, task] + generated, cache, last_only=True)[0]
        logits[m.meta["stt.whisper.suppress_tokens"]] = -np.inf
        logits[eot + 1:ts] = -np.inf
        # OpenAI Whisper timestamp grammar: one opening timestamp in [0,1] s,
        # text, a strictly later closing timestamp, then EOT or another start.
        if not generated:
            logits[m.meta["stt.whisper.begin_suppress_tokens"]] = -np.inf
            logits[:ts] = -np.inf
            logits[ts + 51:] = -np.inf
        else:
            last_time = max(i for i in generated if i >= ts)
            if generated[-1] < ts:
                logits[ts:last_time + 1] = -np.inf
            elif len(generated) == 1 or generated[-2] >= ts:
                logits[ts:] = -np.inf
            else:
                logits[:eot] = -np.inf
                logits[ts:last_time] = -np.inf
        if np.logaddexp.reduce(logits[ts:]) > logits[:ts].max():
            logits[:ts] = -np.inf
        best = int(logits.argmax())
        if not np.isfinite(logits[best]):
            raise ValueError("no valid greedy token")
        logprob += logits[best] - np.logaddexp.reduce(logits)
        if best == eot:
            break
        generated.append(best)
    if no_speech > 0.6 and logprob / (step + 1) <= -1.0:
        return "", generated
    table = byte_map()
    text = bytes(table[c] for token in generated if token < eot for c in words[token])
    return text.decode("utf8", "replace").strip(), generated


def run(args):
    raw = json.loads(args.report.read_text(encoding="utf8"))
    manifest = json.loads((args.fixtures / "manifest.json").read_text(encoding="utf-8-sig"))
    clean = [r for r in raw["cases"] if r["kind"] == "clean"]
    if len(clean) < 20 or len(clean) != len(manifest["cases"]):
        raise ValueError("expected a complete evaluation of 20 or more clean waveforms")
    if digest(args.model) != raw["model_sha256"]:
        raise ValueError("the candidate and reference models are not identical")
    for row, case in zip(clean, manifest["cases"]):
        if (row["file"] != case["file"] or row["reference"] != case["text"] or
                row["sha256"] != digest(args.fixtures / case["file"])):
            raise ValueError(f"recording or ground truth changed: {case['file']}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    m = Whisper(args.model)
    records = []
    for row in clean[:args.limit]:
        pcm = np.array(samples(args.fixtures / row["file"]), dtype=np.float64) / 32768
        if not 0 < len(pcm) <= 480000:
            raise ValueError("expected a nonempty single-window WAV")
        _, encoder = encode(m, pcm)
        predicted, ids = greedy(m, encoder)
        gold = normalize(row["reference"])
        if not gold:
            raise ValueError("missing transcript")
        native = normalize(row["text"])
        records.append(dict(file=row["file"], sha256=row["sha256"], reference=row["reference"],
                            candidate=row["text"], oracle=predicted, oracle_ids=ids, chars=len(gold),
                            candidate_errors=edits(gold, native), oracle_errors=edits(gold, normalize(predicted)),
                            same_text=native == normalize(predicted)))
        print(f"{len(records)}/{len(clean)} {row['file']} errors CLI={records[-1]['candidate_errors']} "
              f"FP64={records[-1]['oracle_errors']}", flush=True)
    n = sum(r["chars"] for r in records)
    candidate = sum(r["candidate_errors"] for r in records)
    oracle = sum(r["oracle_errors"] for r in records)
    full = len(records) == len(clean)
    passed = candidate * 100 <= n * 15 and (candidate - oracle) * 100 <= n
    summary = dict(complete=full, count=len(records), chars=n, candidate_cer=candidate/n,
                   oracle_cer=oracle/n, clean_cer_change_pp=100*(candidate-oracle)/n,
                   normalized_matches=sum(r["same_text"] for r in records),
                   passed=passed if full else None)
    result = dict(candidate_report_sha256=digest(args.report), model_sha256=raw["model_sha256"],
                  numpy=np.__version__, summary=summary, cases=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))
    if full and not passed:
        raise SystemExit("candidate CER >15% or more than 1 percentage point above FP64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/whisper-tiny-Q8_0.gguf"))
    parser.add_argument("--fixtures", type=Path, default=Path("build/speech-fixtures"))
    parser.add_argument("--report", type=Path, default=Path("build/speech-evaluation.json"))
    parser.add_argument("--output", type=Path, default=Path("build/speech-cer-reference.json"))
    parser.add_argument("--limit", type=int, help="smoke test only, with no corpus-level pass result")
    run(parser.parse_args())
