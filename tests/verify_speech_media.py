"""Transcribe the same Korean speech in WAV and in an offset H.264/AAC MP4.

Generate the speech fixtures first. The MP4 has a neutral video track that
starts at 0 and a delayed audio track. This checks ASR time alignment, whose
tolerance is separate from the 1 ms timebase checks in media_test.cpp.
"""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from evaluate_speech import bounds, digest, normalize, recognize, samples


def materialize(ffmpeg, wav, mp4, delay, duration):
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"color=c=gray:s=160x160:r=10:d={duration+delay+0.5}",
                    "-itsoffset", str(delay), "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libopenh264", "-threads", "1", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "64k", mp4], check=True, timeout=30)


def run(args):
    fixture = json.loads((args.fixtures / "manifest.json").read_text(encoding="utf-8-sig"))
    case = next(x for x in fixture["cases"] if normalize(x["text"]) == "지금입니다")
    wav = args.fixtures / case["file"]
    delay_ms = 800
    pcm = samples(wav)
    args.scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="speech-media-", dir=args.scratch))
    mp4 = work / "offset.mp4"
    materialize(args.ffmpeg, wav, mp4, delay_ms / 1000, len(pcm) / 16000)
    print(mp4, flush=True)
    if args.make_only:
        return
    report = {"expected": case["text"], "delay_ms": delay_ms, "exe_sha256": digest(args.runner),
              "config_sha256": digest(args.config), "reference_ms": bounds(pcm),
              "reference_source": "automatic_10ms_rms_-50dBFS", "cases": []}
    for path, offset in [(wav, 0), (mp4, delay_ms)]:
        text, segments, _, _ = recognize(args, path)
        correct = (normalize(text) == normalize(case["text"]) and
                   normalize("".join(s["text"] for s in segments)) == normalize(case["text"]))
        interval = [round(segments[0]["start"] * 1000), round(segments[-1]["end"] * 1000)] if segments else []
        errors = [abs(t - offset - ref) for t, ref in zip(interval, report["reference_ms"])]
        report["cases"].append(dict(file=path.name, sha256=digest(path), text=text, segments=segments,
                                    correct_text=correct, interval_ms=interval, boundary_errors_ms=errors))
    raw, wrapped = report["cases"]
    delta = [b - a for a, b in zip(raw["interval_ms"], wrapped["interval_ms"])]
    report["measured_delay_ms"] = delta
    # Check both the relative timing across containers and all four absolute
    # boundaries against waveform activity, including SAPI's trailing silence.
    errors = [e for case in report["cases"] for e in case["boundary_errors_ms"]]
    report["media_alignment_passed"] = (len(delta) == 2 and all(abs(v-delay_ms) <= 500 for v in delta)
                                        and all(r["correct_text"] for r in report["cases"]))
    report["median_boundary_error_ms"] = median(errors) if errors else None
    report["max_boundary_error_ms"] = max(errors, default=None)
    report["all_endpoints_within_500ms"] = len(errors) == 4 and max(errors) <= 500
    report["passed"] = report["media_alignment_passed"] and report["all_endpoints_within_500ms"]
    (work / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("WAV and MP4 transcription or speech alignment did not match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=Path("build/multi/DumbRunner.exe"))
    parser.add_argument("--config", type=Path, default=Path("configs/multimodal.json"))
    parser.add_argument("--fixtures", type=Path, default=Path("build/speech-fixtures"))
    parser.add_argument("--ffmpeg", type=Path, default=Path(".tools/ffmpeg/bin/ffmpeg.exe"))
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    parser.add_argument("--make-only", action="store_true")
    run(parser.parse_args())
