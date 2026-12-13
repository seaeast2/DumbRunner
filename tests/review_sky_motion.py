"""Decode matched SkyReels clips and align frames for human motion review."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from compare_generation_clips import (ROOT, SETTINGS, CheckFailed, check, check_geometry,
                                      decode, digest, inspect, load, pixels)
from generation_cases import VIDEO


def trials(args):
    report, identity = load(args.right)
    check(identity["transport"] == "http" and identity["prompt_index"] == 0, "expected_right_http")
    first = report["cases"][0]
    yield "Right", 0, args.right, report, first
    motion = report.get("motion_cases", [])
    by_file = {row["file"]: row for row in motion}
    check(len(by_file) == len(motion) and by_file.keys() <= {"left.mp4", "right-again.mp4", "still.mp4"},
          "unexpected_motion_cases")
    for label, index, name, alternate in (("Left", 1, "left.mp4", args.left),
                                          ("Right again", 0, "right-again.mp4", None),
                                          ("Still", 2, "still.mp4", args.still)):
        if name in by_file:
            check(not alternate and by_file[name]["stage"] == "motion", "ambiguous_motion_case")
            yield label, index, args.right, report, by_file[name]
        elif alternate:
            other, settings = load(alternate)
            check(settings["transport"] == "http" and settings["prompt_index"] == index,
                  "unexpected_independent_trial")
            yield label, index, alternate, other, other["cases"][0]


def review(args):
    rows = list(trials(args))
    _, _, _, source, first = rows[0]
    base = first["result"]
    manifest = check_geometry(base, base["duration_ms"])
    stable = [k for k in SETTINGS if k not in ("prompt_tokens", "truncated_tokens")]
    selected = [round((base["frames"] - 1) * i / 5) for i in range(6)]
    width = 216
    height = round(base["height"] * width / base["width"])
    margin, caption = 12, 38
    sheet = Image.new("RGB", (margin + (width + margin) * len(selected),
                              margin + (height + caption + margin) * len(rows)), "#15191f")
    draw = ImageDraw.Draw(sheet)
    clips = []
    reference = None
    reproduced = None
    for n, (label, index, folder, report, row) in enumerate(rows):
        check("seconds" in row and "failure" not in row and row["index"] == index, "incomplete_case")
        meta = row["result"]
        check(report["config"] == source["config"] and report.get("devices") == source.get("devices")
              and all(meta[k] == base[k] for k in stable)
              and meta["duration_ms"] == base["duration_ms"] and meta["seed"] == 42
              and meta["input_sha256"] == source["input_sha256"] == report["input_sha256"]
              and meta["manifest_sha256"] == manifest and meta["sky_cuda"]["ffn_bits"] == 32
              and meta["prompt_sha256"] == hashlib.sha256(VIDEO[index].encode()).hexdigest(),
              "incompatible_request")
        check(Path(row["file"]).name == row["file"] and row["file"].endswith(".mp4"), "unexpected_filename")
        path = folder / row["file"]
        check(meta["sha256"] == digest(path) and meta["bytes"] == path.stat().st_size, "damaged_video")
        stream = inspect(args.ffprobe, path, meta, 256 << 20)
        frames = decode(args.ffmpeg, path, meta)
        if reference is None:
            reference = frames
        elif index == 0:
            reproduced = meta["sha256"] == base["sha256"]
            check(reproduced and source.get("right_reproduced") is True, "right_repeat_mismatch")
        clips.append(dict(label=label, prompt_index=index, same_server=report is source,
                          report_sha256=digest(folder / "report.json"), executable_sha256=report["executable"],
                          prompt_sha256=meta["prompt_sha256"], stream=stream, **pixels(frames, reference)))
        y = margin + n * (height + caption + margin)
        for column, number in enumerate(selected):
            x = margin + column * (width + margin)
            draw.text((x, y + 9), f"{label} | frame {number} | {number/24:.3f}s", fill="white")
            frame = Image.fromarray(frames[number]).resize((width, height), Image.Resampling.LANCZOS)
            sheet.paste(frame, (x, y + caption))
    result = dict(input_sha256=source["input_sha256"], manifest_sha256=manifest, selected_frames=selected,
                  controls_complete={row[1] for row in rows} == {0, 1, 2}, right_reproduced=reproduced,
                  motion_quality="requires_human_review", clips=clips)
    args.out.mkdir(parents=True, exist_ok=False)
    sheet.save(args.out / "frames.png")
    (args.out / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--right", type=Path, required=True, help="rightward HTTP run, optionally with --motion-check")
    parser.add_argument("--left", type=Path, help="independent leftward HTTP run")
    parser.add_argument("--still", type=Path, help="independent stationary HTTP run")
    parser.add_argument("--ffprobe", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffprobe.exe")
    parser.add_argument("--ffmpeg", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffmpeg.exe")
    parser.add_argument("--out", type=Path, required=True)
    try:
        review(parser.parse_args())
    except CheckFailed as exc:
        parser.error(str(exc))
