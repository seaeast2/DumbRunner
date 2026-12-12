"""Prepare or score human reviews of benchmark_generation.py --suite outputs.

Run with --suite DIR --template ratings.json. For video also pass --image with
the same path used by the benchmark. Inspect the originals, replace every null
with true/false, then use --review ratings.json instead of --template.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import benchmark_generation as benchmark
from generation_cases import IMAGE, VIDEO

STILL = VIDEO[2]  # Only this prompt requests both a stationary train and a stationary camera.


def template(folder, image):
    report = folder / "report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    kind = data["kind"]
    if kind not in ("image", "video") or (kind == "video") != bool(image):
        raise ValueError("Expected an image or video suite, with --image only for video")
    sheet = dict(kind=kind, report_sha256=benchmark.sha(report), cases=[])
    if image:
        if data["input_sha256"] != benchmark.sha(image):
            raise ValueError("The original train image has changed")
        sheet.update(image=str(image), input_sha256=data["input_sha256"])

    # Replay the benchmark's exact CLI argument lists, including its source path.
    benchmark.args = SimpleNamespace(image=image)
    expected = list(benchmark.cases(kind, True))
    if len(expected) != (12 + len(VIDEO) - 1 if image else 2 * len(IMAGE)):
        raise ValueError("Unexpected benchmark case matrix")
    for (i, opts, ext), row in zip(expected, data["cases"], strict=True):
        path = folder / f"{i:02d}-00.{ext}"
        digest = hashlib.sha256(json.dumps(opts).encode()).hexdigest()
        if (row["index"] != i or row["stage"] != "case" or row["input"] != digest
                or "failure" in row or "seconds" not in row):
            raise ValueError(f"{path.name} is incomplete or used different inputs")
        spec = dict(zip(opts[1::2], opts[2::2]))
        result = row["result"]
        size = f"{result['width']}x{result['height']}"
        if (result["seed"] != 42 or result["model"] != spec["--model"] or size != spec["--size"]
                or result["format"] != ext or path.stat().st_size != result["bytes"]
                or result["bytes"] <= 0 or benchmark.sha(path) != result["sha256"]):
            raise ValueError(f"{path.name} file or metadata mismatch")
        item = dict(file=path.name, sha256=result["sha256"], prompt=spec["--prompt"], size=size)
        if kind == "image":
            item.update(pair=i // 2 + 1, condition=IMAGE[i // 2][1 + i % 2],
                        ratings={"condition_satisfied": None})
        else:
            ms = int(spec["--duration-ms"])
            if result["fps"] != 24 or result["frames"] != round(ms * 24 / 1000):
                raise ValueError(f"{path.name} frame count or rate changed")
            item.update(duration_ms=ms, ratings={"plays_correctly": None})
            # Compare the ten prompts with duration and framing held constant.
            if size == "960x544" and ms == 1000:
                item["ratings"].update(subject_preserved=None, requested_motion_or_stillness=None,
                                       no_severe_flicker_or_discontinuity=None, static_frame_repeat=None)
        sheet["cases"].append(item)
    return sheet


def score(sheet, review):
    # Only verdicts may differ. Reject stale files, partial answers and reordering.
    verdicts = []
    if {**sheet, "cases": None} != {**review, "cases": None}:
        raise ValueError("Review does not match this benchmark report")
    for expected, item in zip(sheet["cases"], review["cases"], strict=True):
        answers = item["ratings"]
        if answers.keys() != expected["ratings"].keys() or any(type(v) is not bool for v in answers.values()):
            raise ValueError(f"Fill all ratings for {expected['file']} with true or false")
        if item != {**expected, "ratings": answers}:
            raise ValueError(f"Review does not match {expected['file']}")
        verdicts.append(answers)

    if sheet["kind"] == "image":
        passed = [a["condition_satisfied"] and b["condition_satisfied"]
                  for a, b in zip(verdicts[::2], verdicts[1::2], strict=True)]
        playback = []
    else:
        playback = [r["plays_correctly"] for r in verdicts[:12]]
        motion = [(item["prompt"], r) for item, r in zip(sheet["cases"], verdicts)
                  if "static_frame_repeat" in r]
        if [prompt for prompt, _ in motion] != VIDEO:
            raise ValueError("Expected the ten fixed motion instructions")
        passed = [r["plays_correctly"] and r["subject_preserved"] and r["requested_motion_or_stillness"]
                  and r["no_severe_flicker_or_discontinuity"]
                  and (prompt == STILL or not r["static_frame_repeat"]) for prompt, r in motion]
    return dict(kind=sheet["kind"], report_sha256=sheet["report_sha256"], passed=sum(passed),
                total=len(passed), failed_pair_or_prompt_numbers=[i for i, ok in enumerate(passed, 1) if not ok],
                playback_failures=[sheet["cases"][i]["file"] for i, ok in enumerate(playback) if not ok],
                meets_visual_target=len(passed) == 10 and sum(passed) >= 8 and all(playback))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--image", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", type=Path)
    mode.add_argument("--review", type=Path)
    args = parser.parse_args()
    try:
        sheet = template(args.suite, args.image)
        if args.template:
            with args.template.open("x", encoding="utf-8") as dest:
                json.dump(sheet, dest, ensure_ascii=False, indent=2)
            return
        result = score(sheet, json.loads(args.review.read_text(encoding="utf-8")))
        result["review_sha256"] = benchmark.sha(args.review)
        print(json.dumps(result, indent=2))
        if not result["meets_visual_target"]:
            raise SystemExit(1)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
