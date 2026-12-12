"""Evaluate benchmark_generation.py --kind speech --suite output, without re-synthesis.

For paired evaluation, supply 00-00.wav through 34-00.wav from the same Worker
inputs in --reference. Give the reviewer only the listening/ directory, then
fill in each preferred recording ("A", "B" or "tie") and run --score OUT.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import wave

from benchmark_generation import cases, sha, verify
from evaluate_speech import edits, normalize, recognize
from generation_cases import SPEECH
from verify_http import ROOT


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def check_wave(path):
    with wave.open(str(path), "rb") as src:
        n = src.getnframes()
        if not n or src.getparams()[:3] != (1, 2, 24000) or len(src.readframes(n)) != 2*n:
            raise ValueError(f"Expected non-empty 24 kHz mono PCM16: {path}")


def listening(out, pairs, seed):
    rng = random.Random(seed)
    folder = out / "listening"
    folder.mkdir()
    key, form = {}, []
    for i, index in enumerate(rng.sample(range(30), 10), 1):
        native, worker = pairs[index]
        label = f"{i:02d}"
        key[label] = rng.choice(("A", "B"))
        for side in ("A", "B"):
            shutil.copyfile(native if side == key[label] else worker, folder / f"{label}-{side}.wav")
        form.append({"id": label, "text": SPEECH[index], "instructions": "차분하게 읽어 주세요.",
                     "pronunciation": None, "direction": None})
    save(folder / "review.json", form)
    save(out / "answer-key.json", key)


def score(folder):
    key = json.loads((folder / "answer-key.json").read_text(encoding="utf-8"))
    form = json.loads((folder / "listening/review.json").read_text(encoding="utf-8"))
    if len(form) != 10 or {r["id"] for r in form} != set(key) or len(key) != 10:
        raise ValueError("Expected ten unique paired reviews")
    count = 0
    for row in form:
        choices = (row["pronunciation"], row["direction"])
        if not all(c in ("A", "B", "tie") for c in choices):
            raise ValueError("Fill in pronunciation and direction with A, B or tie")
        count += all(c in ("tie", key[row["id"]]) for c in choices)
    return {"listening_equal_or_better": count, "listening_target_met": count >= 8}


def evaluate(args):
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["kind"] != "speech":
        raise ValueError("Expected a speech report")
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = {i: hashlib.sha256(json.dumps(opts).encode()).hexdigest()
              for i, opts, _ in cases("speech", True)}
    rows, pairs = {}, {}
    paired = args.reference is not None
    cached = not paired or (report["executable"] == sha(args.runner) and report["config"] == sha(args.config))
    for row in report["cases"]:
        i = row["index"]
        if i in rows or i not in inputs or inputs[i] != row["input"]:
            raise ValueError("Expected unique cases and matching speech prompts from --suite")
        if "failure" in row:
            rows[i] = {"failed": True}
            continue
        name = f"{i:02d}-00.wav"
        path = args.report.parent / name
        check_wave(path)
        duration = verify(path, row["result"])
        phrase = normalize(SPEECH[i])
        transcript = row.get("transcription") if cached else None
        if transcript is None:
            transcript = recognize(args, path)[0]
        rows[i] = {"characters": len(phrase), "seconds": duration,
                   "errors": edits(phrase, normalize(transcript)), "transcription": transcript}
        if paired:
            other = args.reference / name
            check_wave(other)
            pairs[i] = path, other
            rows[i]["reference_sha256"] = sha(other)
            rows[i]["reference_errors"] = edits(phrase, normalize(recognize(args, other)[0]))
    valid = [r for r in rows.values() if "errors" in r]
    summary = {"expected": len(SPEECH), "valid_wavs": len(valid),
               "all_wavs_verified": len(valid) == len(SPEECH)}
    if valid:
        total = sum(r["characters"] for r in valid)
        summary["cer"] = sum(r["errors"] for r in valid) / total
        if paired:
            summary["reference_cer"] = sum(r["reference_errors"] for r in valid) / total
            summary["cer_delta_pp"] = 100 * (summary["cer"] - summary["reference_cer"])
            summary["investigate_cer"] = summary["cer_delta_pp"] > 2
    if all(i in pairs for i in range(30)):
        listening(args.out, pairs, args.seed)
        summary["listening_pairs"] = 10
    save(args.out / "evaluation.json", {"summary": summary, "cases": rows, "report_sha256": sha(args.report)})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--report", type=Path)
    modes.add_argument("--score", type=Path, help="existing evaluation directory with completed review")
    parser.add_argument("--runner", type=Path, default=ROOT/"build/generation-cuda/DumbRunner.exe")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/generation.json")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"build/tts-evaluation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(score(args.score) if args.score else evaluate(args)))
