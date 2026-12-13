"""Review cold Worker trials offline. Recheck both MP4 files against the retained RGB24."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from compare_generation_clips import decode, pixels
from generation_cases import VIDEO
from verify_sky_worker import ASPECTS, BUDGETS, ROOT, CheckFailed, check, digest, inspect


def frame_strip(frames, label, selected):
    height, width = frames.shape[1:3]
    scale = 248 / max(height, width)
    w, h = round(width * scale), round(height * scale)
    strip = Image.new("RGB", ((w + 12) * len(selected), h + 34), "#15191f")
    draw = ImageDraw.Draw(strip)
    for col, number in enumerate(selected):
        x = col * (w + 12) + 6
        draw.text((x, 6), f"{label}  #{number}  {number / 24:.3f}s", fill="white")
        strip.paste(Image.fromarray(frames[number]).resize((w, h), Image.Resampling.LANCZOS), (x, 28))
    return strip


def review(folder, args, revision, manifest, config):
    path = folder / "report.json"
    trial = json.loads(path.read_bytes())
    check(trial["mode"] == "worker" and trial["status"] in ("complete", "failed")
          and trial.get("server_reused") is False and trial.get("ready_before") is False,
          "expected_terminal_cold_worker_trial")
    size, duration = trial["size"], trial["duration_ms"]
    check(size in ASPECTS and duration in (250, 1000, 2000, 4000), "unsupported_geometry")
    hashes = trial["sha256"]
    check(trial["seed"] == 42 and trial["prompt_sha256"] == hashlib.sha256(VIDEO[0].encode()).hexdigest()
          and trial["profile"] == {"id": "skyreels-v2-i2v-540p-fp32", "version": 1}
          and hashes["manifest"] == manifest and hashes["config"] == config
          and trial["budgets"] == BUDGETS and 0 < trial.get("request_timeout_s", 3600) <= 3600,
          "unexpected_worker_settings")
    elapsed = trial["timing_ms"]["worker"]
    check(math.isfinite(elapsed) and elapsed > 0, "invalid_elapsed_time")
    row = dict(size=size, duration_ms=duration, report_sha256=digest(path), sha256=hashes,
               submitted_png_sha256=trial.get("submitted_png_sha256"), timing_ms=trial["timing_ms"],
               status=trial["status"], last_status=trial.get("last_status"), worker_ms=elapsed,
               devices=trial.get("devices"), device_samples=trial.get("device_samples"),
               playback_verified=False, quality="unavailable", server_within_budget=None,
               worker_within_budget=None, meets_time_targets=None)
    if trial["status"] == "failed":
        error = trial.get("server_failure", {}).get("code", trial.get("error"))
        if trial.get("client_timeout"):
            error = "client_timeout"
        row.update(error=error, stage=trial["stage"], stage_ms=trial.get("stage_ms"))
        if error in ("client_timeout", "deadline_exceeded") or elapsed > BUDGETS["worker_ms"]:
            row["worker_within_budget"] = False
            row["meets_time_targets"] = False
        return row

    width, height = map(int, size.split("x"))
    count = duration * 24 // 1000
    expected = dict(width=width, height=height, frames=count, inference_frames=max(9, count+1),
                    precision="fp32", revision=revision, format="rgb24", steps=30, flow_shift=5,
                    guidance=5, fps=24, bytes=count*height*width*3)
    rgb = trial["rgb"]
    check(all(rgb[k] == v for k, v in expected.items()) and trial["ready_after"]
          and trial["sky_cuda"].get("ffn_bits", 32) == 32, "unexpected_rgb_settings")
    # Cross-check the response saved by dr_client. Never copy its request
    # identifiers or recovery data into the comparison.
    result = json.loads((folder / "dumbrunner.rgb.dr.json").read_bytes())["result"]
    server = trial["server"]
    check(result["kind"] == "video" and result["model"] == "skyreels-i2v"
          and result["scheduler"] == "UniPC-bh2" and result["manifest_sha256"] == manifest
          and result["duration_ms"] == duration and result["seed"] == trial["seed"]
          and result["prompt_sha256"] == trial["prompt_sha256"]
          and result["input_sha256"] == trial["submitted_png_sha256"]
          and all(result[k] == v for k, v in rgb.items()), "inconsistent_server_result")
    check(result["metrics"]["verification"]["hit"] is False and result["umt5"]["blank_cache_hit"] is False
          and all(result["metrics"].get(k, result.get(k)) == v for k, v in server.items())
          and all(result["sky_cuda"][k] == v for k, v in trial["sky_cuda"].items()),
          "inconsistent_server_metrics")
    timing = server["total_ms"]
    check(math.isfinite(timing) and 0 < timing <= elapsed, "invalid_server_time")
    server_ok = timing <= BUDGETS["server_ms"]
    worker_ok = elapsed <= BUDGETS["worker_ms"]
    within = server_ok and worker_ok
    check(trial["server_within_budget"] is server_ok and trial["worker_within_budget"] is worker_ok
          and trial["meets_time_targets"] is within, "inconsistent_time_gate")
    raw = folder / "video.rgb"
    check(raw.stat().st_size == rgb["bytes"] and digest(raw) == rgb["sha256"], "rgb_integrity")
    reference = np.memmap(raw, dtype=np.uint8, mode="r", shape=(count, height, width, 3))
    if args.frames:
        selected = [round((count - 1) * i / 5) for i in range(6)]
        strips = [frame_strip(reference, "RGB24", selected)]
    for name in ("original", "preview"):
        mp4 = folder / (name + ".mp4")
        stream = inspect(args.ffprobe, mp4, rgb, 256 << 20)
        check(stream == trial[name], "changed_" + name)
        frames = decode(args.ffmpeg, mp4, rgb)
        metrics = pixels(frames, reference)
        if args.frames:
            strips.append(frame_strip(frames, name, selected))
        del frames
        metrics["vs_rgb24"] = metrics.pop("vs_baseline_first")
        row[name] = dict(stream=stream, **metrics)
    if args.frames:
        row.update(selected_frames=selected, frame_sheet=f"{size}-{duration}.png")
        w, h = strips[0].size
        sheet = Image.new("RGB", (w, h * len(strips)))
        for i, strip in enumerate(strips):
            sheet.paste(strip, (0, i * h))
        sheet.save(args.out / row["frame_sheet"])
    row.update(server_ms=timing, server=server, sky_cuda=trial["sky_cuda"],
               peak_gpu_bytes=server["peak_gpu_allocated_bytes"],
               process_peak_ram_bytes=server.get("process_peak_ram_bytes"), rgb_sha256=rgb["sha256"],
               device=rgb["device"], playback_verified=True, quality="requires_human_review",
               server_within_budget=server_ok, worker_within_budget=worker_ok, meets_time_targets=within)
    return row


def summarize(args):
    config = ROOT / "configs/generation.json"
    video = json.loads(config.read_bytes())["generators"]["video"]
    manifest = digest(config.parent / video["manifest"])
    check(manifest == video["manifest_sha256"] and video["timeout_seconds"] == 3600, "worker_config")
    args.out.mkdir(parents=True, exist_ok=False)
    cases = {}
    for folder in args.trials:
        row = review(folder, args, video["revision"], manifest, digest(config))
        key = row["size"], row["duration_ms"]
        check(key not in cases, "duplicate_trial")
        cases[key] = row
    check(len({r["sha256"]["image"] for r in cases.values()}) == 1, "different_first_frame")

    def timing(row, key):
        value = row.get(key + "_ms")
        gate = {True: "Pass", False: "Fail", None: "-"}[row[key + "_within_budget"]]
        return f"{value/1000:.2f} ({gate})" if value is not None else "-"

    lines = ["# SkyReels Worker trials", "",
             "Each row represents one cold server. GPU samples cover the entire device.",
             "Timing and playback are independent. Motion quality needs a separate review.", "",
             "| Size | ms | Server s (3000) | Worker s (3600) | Peak GPU MiB (server / device) | Both | Playback | Last stage | Error |",
             "|---|---:|---:|---:|---:|---|---|---|---|"]
    for duration in (250, 1000, 2000, 4000):
        for size in ASPECTS:
            r = cases.get((size, duration))
            if not r:
                lines.append(f"| {size} | {duration} | - | - | - | - | - | Unmeasured | - |")
                continue
            peak = f"{r['peak_gpu_bytes']/2**20:.1f}" if "peak_gpu_bytes" in r else "-"
            samples = (r["device_samples"] or {}).values()
            device = next(iter(samples))["peak_mib"] if len(samples) == 1 else "-"
            gate = {True: "Pass", False: "Fail", None: "-"}[r["meets_time_targets"]]
            tick = r["last_status"] or {}
            last = tick.get("stage", r.get("stage", "-"))
            if r["status"] == "failed" and tick.get("total"):
                last += f" {tick['completed']}/{tick['total']}"
            playback = "Verified" if r["playback_verified"] else "Unavailable"
            lines.append(f"| {size} | {duration} | {timing(r, 'server')} | {timing(r, 'worker')} "
                         f"| {peak} / {device} | {gate} | {playback} | {last} | {r.get('error', '-')} |")
    (args.out / "comparison.json").write_text(json.dumps(list(cases.values()), indent=2, allow_nan=False),
                                              encoding="utf-8")
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="verify_sky_worker.py --keep-rgb output folders")
    parser.add_argument("--ffprobe", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffprobe.exe")
    parser.add_argument("--ffmpeg", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffmpeg.exe")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", action="store_true", help="align six RGB24, original and preview frames")
    try:
        summarize(parser.parse_args())
    except CheckFailed as exc:
        parser.error(str(exc))
