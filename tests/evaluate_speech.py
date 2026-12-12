r"""Korean ASR evaluation on fixed Windows speech fixtures, Python 3.11+.

Generate clean files: .\scripts\make-speech-fixtures.ps1
Measure: python tests/evaluate_speech.py --runner build/release/DumbRunner.exe

Every invocation starts a new CLI process. Its latency includes model loading.
Synthetic voice accuracy and energy-based boundaries do not replace a human
speech corpus with independently annotated times. Clean CER compares literal
characters, so substitutions between digits and spoken Korean are counted.
Use --baseline with a previous report from another backend to compare the
same model on the same files. Use verify_speech_cer.py to independently
decode the clean subset of this report with the FP64 reference.

The optional --manual-labels JSON maps each clean filename to its SHA-256
and manually annotated first-speech onset and final-speech offset. Example:
{"ko-01.wav": {"sha256": "<file digest>", "start_ms": 120, "end_ms": 4010}}
Use integer milliseconds from the beginning of the file. A partial label set
is rejected to keep automatic and human timing measurements separate.
"""

from argparse import ArgumentParser
from array import array
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import subprocess
from time import perf_counter
import unicodedata
import wave


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def edits(reference, text):
    """Levenshtein distance with O(len(text)) memory."""
    prev = list(range(len(text) + 1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(text, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (a != b)))
        prev = row
    return prev[-1]


def samples(path):
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError(f"{path}: expected 16 kHz mono int16")
        return array("h", f.readframes(f.getnframes()))


def bounds(pcm):
    # Use the clean source even when adding noise. 10 ms blocks, -50 dBFS RMS.
    active = [i for i in range(0, len(pcm), 160)
              if sum(v*v for v in pcm[i:i+160]) > 160 * 32768**2 * 1e-5]
    return [active[0] // 16, min(len(pcm), active[-1] + 160) // 16] if active else []


def fixtures(folder, manifest):
    def save(name, pcm):
        path = folder / name
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(pcm.tobytes())
        return path

    clean = manifest["cases"]
    if len(clean) < 20:
        raise ValueError("need at least 20 clean reference utterances")
    for case in clean:
        path = folder / case["file"]
        pcm = samples(path)
        if not bounds(pcm):
            raise ValueError(f"empty reference: {path}")
        yield "clean", path, case["text"], bounds(pcm)
    rng = random.Random(139)
    for n in (1, 7):
        case = clean[n-1]
        original = samples(folder / case["file"])
        noisy = array("h", (min(32767, max(-32768, v + rng.randint(-512, 512))) for v in original))
        yield "noise", save(f"noise-{n}.wav", noisy), case["text"], bounds(original)
    # One early utterance and a second straddling the nominal 30 s boundary.
    first, second = clean[0], clean[2]
    a, b = samples(folder / first["file"]), samples(folder / second["file"])
    start = 30 * 16000 - sum(bounds(b)) * 8
    joined = a + array("h", [0]) * (start - len(a)) + b
    yield "boundary", save("boundary.wav", joined), first["text"] + " " + second["text"], bounds(joined)
    for ms in (100, 500, 2000, 6500, 31000):
        yield "silence", save(f"silence-{ms}.wav", array("h", [0]) * (ms * 16)), "", []


def recognize(args, path):
    command = [str(args.runner), "transcribe", "--config", str(args.config), "--input", str(path),
               "--language", "ko", "--response-format", "verbose_json"]
    begin = perf_counter()
    result = subprocess.run(command, capture_output=True, timeout=180)
    elapsed = perf_counter() - begin
    if result.returncode:
        raise RuntimeError(f"{path}: {result.stderr.decode('utf8', errors='replace')}")
    response = json.loads(result.stdout)
    return response["text"], response["segments"], elapsed, response.get("dr_metrics", {})


def manual_bounds(labels, path, duration):
    entry = labels[path.name]
    if entry["sha256"] != digest(path):
        raise ValueError(f"stale waveform annotation for {path}")
    start, end = entry["start_ms"], entry["end_ms"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= duration * 1000:
        raise ValueError(f"invalid manual speech interval for {path}")
    return [start, end]


def run(args):
    manifest = json.loads((args.fixtures / "manifest.json").read_text(encoding="utf-8-sig"))
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    speech = config["speech"]
    report = {"voice": manifest["voice"], "backend": speech["backend"],
              "model_sha256": digest(args.config.parent / speech["path"]),
              "exe_sha256": digest(args.runner), "config_sha256": digest(args.config), "cases": []}
    labels = None
    report["clean_boundary_source"] = "automatic_10ms_rms_-50dBFS"
    if args.manual_labels:
        labels = json.loads(args.manual_labels.read_text(encoding="utf-8-sig"))
        if set(labels) != {c["file"] for c in manifest["cases"]}:
            raise ValueError("manual labels must cover exactly the clean fixture set")
        report["clean_boundary_source"] = "manual"
        report["manual_labels_sha256"] = digest(args.manual_labels)
    errors_ms = []
    for kind, path, expected, reference_ms in fixtures(args.fixtures, manifest):
        duration = len(samples(path)) / 16000
        if kind == "clean" and labels is not None:
            reference_ms = manual_bounds(labels, path, duration)
        text, segments, seconds, metrics = recognize(args, path)
        prev = 0
        for seg in segments:
            if not prev <= seg["start"] < seg["end"] <= duration + 0.001 or not seg["text"].strip():
                raise ValueError(f"invalid timestamps or empty segment: {path} {seg}")
            prev = seg["end"]
        if normalize(text) != normalize("".join(s["text"] for s in segments)):
            raise ValueError(f"segments disagree with full text: {path}")
        predicted_ms = ([round(segments[0]["start"] * 1000), round(segments[-1]["end"] * 1000)]
                        if segments else [])
        if kind == "clean" and predicted_ms:
            errors_ms.extend(abs(a-b) for a, b in zip(reference_ms, predicted_ms))
        target = normalize(expected)
        report["cases"].append(dict(file=path.name, sha256=digest(path), kind=kind,
                                    duration=duration, reference=expected, text=text,
                                    reference_ms=reference_ms, predicted_ms=predicted_ms,
                                    segments=segments, errors=edits(target, normalize(text)),
                                    chars=len(target), process_seconds=seconds,
                                    rtf=seconds/duration, metrics=metrics))
    rows = report["cases"]
    clean = [c for c in rows if c["kind"] == "clean"]
    boundary = next(c for c in rows if c["kind"] == "boundary")
    summary = {
        "clean_count": len(clean),
        "clean_errors": sum(row["errors"] for row in clean),
        "clean_chars": sum(row["chars"] for row in clean),
        "clean_missing": sum(not row["segments"] for row in clean),
        "clean_boundary_source": report["clean_boundary_source"],
        "measured_endpoints": len(errors_ms),
        "median_boundary_error_ms": median(errors_ms) if errors_ms else None,
        "clean_median_process_seconds": median(c["process_seconds"] for c in clean),
        "clean_median_process_rtf": median(c["rtf"] for c in clean),
        "silence_false_positives": sum(bool(c["text"] or c["segments"]) for c in rows if c["kind"] == "silence"),
        "boundary_covers_30s": any(s["start"] < 30 < s["end"] for s in boundary["segments"]),
    }
    for key in ("audio_decode_ms", "speech_load_ms", "speech_ms", "rtf"):
        if all(key in c["metrics"] for c in clean):
            summary["clean_median_" + key] = median(c["metrics"][key] for c in clean)
    for kind in ("clean", "noise", "boundary"):
        subset = [c for c in rows if c["kind"] == kind]
        summary[kind + "_cer"] = sum(c["errors"] for c in subset) / sum(c["chars"] for c in subset)
    if args.baseline:
        previous = json.loads(args.baseline.read_text(encoding="utf8"))
        def keys(data):
            return [(c["kind"], c["sha256"], c["reference"]) for c in data["cases"]]
        if previous["model_sha256"] != report["model_sha256"] or keys(previous) != keys(report):
            raise ValueError("baseline model, recordings or references differ")
        report["baseline_sha256"] = digest(args.baseline)
        summary["baseline_backend"] = previous["backend"]
        summary["clean_cer_change_pp"] = 100 * (summary["clean_cer"] - previous["summary"]["clean_cer"])
        summary["exact_text_matches"] = sum(a["text"] == b["text"] for a, b in zip(previous["cases"], rows))
    report["summary"] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))
    if args.require_targets and (summary["clean_cer"] > 0.15 or summary["silence_false_positives"] or
                                 summary.get("clean_cer_change_pp", 0) > 1.0 or
                                 summary["clean_missing"] or not summary["boundary_covers_30s"] or
                                 summary["median_boundary_error_ms"] > 500):
        raise SystemExit("Speech quality target missed (see report)")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=Path("build/release/DumbRunner.exe"))
    parser.add_argument("--config", type=Path, default=Path("configs/multimodal.json"))
    parser.add_argument("--fixtures", type=Path, default=Path("build/speech-fixtures"))
    parser.add_argument("--output", type=Path, default=Path("build/speech-evaluation.json"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--manual-labels", type=Path, help="complete hash-bound manual onset/offset labels")
    parser.add_argument("--require-targets", action="store_true")
    run(parser.parse_args())
