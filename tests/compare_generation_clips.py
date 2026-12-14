"""Compare two completed benchmark_generation.py video runs, offline.

Use --baseline-image-arg with the original --image argument when comparing
an older report lacking prompt hashes against a run using a renamed PNG.
The image and prompt themselves are never copied into the comparison.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from generation_cases import VIDEO
from verify_sky_worker import ROOT, CheckFailed, check, digest, inspect

SETTINGS = ("model", "revision", "device", "precision", "width", "height", "fps", "frames",
            "inference_frames", "latent_shape_thwc", "seed", "scheduler", "steps", "guidance",
            "flow_shift", "prompt_tokens", "truncated_tokens")
METRICS = ("wall_s", "total_ms", "queue_ms", "load_ms", "inference_ms", "encode_ms", "gpu_init_ms",
           "umt5_ms", "clip_ms", "vae_encode_ms", "diffusion_ms", "vae_decode_ms",
           "gpu_copy_ms", "gpu_kernel_ms", "process_peak_ram_bytes", "peak_gpu_allocated_bytes",
           "h2d_bytes", "d2h_bytes", "cache_hit_bytes", "cache_miss_bytes", "process_read_bytes",
           "process_page_faults", "verification_read_ms", "verification_hash_ms")


def load(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8-sig"))
    check(report["kind"] == "video" and report["transport"] in ("http", "cli"), "video_runs_only")
    rows = report["cases"]
    check(len(rows) == 1 or len(rows) >= 8, "incomplete_run")
    stages = ["first"] if len(rows) == 1 else ["first", "warmup", "warmup"] + ["repeat"] * (len(rows)-3)
    check([r["stage"] for r in rows] == stages, "expected_first_or_two_warmups_and_five_plus_repeats")
    if "greedy_before" in report:
        check(report["greedy_before"] == report.get("greedy_after"), "chat_regression_or_incomplete")
    identity = {k: report[k] for k in ("config", "worker_revision", "transport", "input_sha256")}
    for row in rows:
        check("failure" not in row and "seconds" in row and "result" in row, "unsuccessful_case")
        meta = row["result"]
        check(meta["kind"] == "video" and meta["format"] == "mp4", "video_output")
        settings = {k: meta[k] for k in SETTINGS}
        settings["prompt_index"] = row["index"]
        settings["profiling"] = meta["metrics"].get("profiling", False)
        check(all(identity.setdefault(k, v) == v for k, v in settings.items()), "inconsistent_run")
        check(row["input"] == rows[0]["input"] and 0 <= row["index"] < len(VIDEO), "inconsistent_request")
        check(meta.get("input_sha256", report["input_sha256"]) == report["input_sha256"], "image_mismatch")
        for k in ("prompt_sha256", "duration_ms", "manifest_sha256"):
            check(meta.get(k) == rows[0]["result"].get(k), "inconsistent_" + k)
        check(meta.get("sky_cuda", {}).get("ffn_bits", 32) == 32, "experimental_storage")
        check(math.isclose(row["seconds"] * 1000, meta["metrics"]["total_ms"]), "inconsistent_time")
    check(identity["model"] == "skyreels-i2v" and identity["precision"] == "fp32"
          and identity["fps"] == 24 and identity["steps"] == 30 and identity["scheduler"] == "UniPC-bh2"
          and identity["guidance"] == identity["flow_shift"] == 5, "unsupported_profile")
    return report, identity


def check_geometry(common, duration):
    profile = ROOT / "configs/manifests/skyreels-i2v.json"
    check(common["revision"] == json.loads(profile.read_text(encoding="utf-8"))["revision"], "unknown_revision")
    w, h, t = common["width"], common["height"], common["inference_frames"]
    check((w, h) in ((544, 544), (544, 960), (960, 544)) and 9 <= t <= 97 and t % 4 == 1
          and 6 <= common["frames"] <= 96 and common["latent_shape_thwc"] == [1+t//4, h//8, w//8, 16],
          "unexpected_geometry")
    if duration is not None:
        target = (duration*24+999)//1000
        check(250 <= duration <= 4000 and common["frames"] == round(duration*24/1000)
              and t == max(9, 4*((target+2)//4)+1), "duration_frame_count")
    return digest(profile)


def match(a, b, image_arg):
    before, common = a
    after, other = b
    for key in common:
        check(common[key] == other[key], "different_" + key)
    left, right = before["cases"][0], after["cases"][0]
    prompt = VIDEO[common["prompt_index"]]
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    duration = right["result"].get("duration_ms", left["result"].get("duration_ms"))
    manifest = check_geometry(common, duration)
    for run, row in ((before, left), (after, right)):
        meta = row["result"]
        check(meta.get("duration_ms", duration) == duration, "different_duration")
        check(meta.get("prompt_sha256", prompt_hash) == prompt_hash, "different_prompt")
        check(meta.get("manifest_sha256", manifest) == manifest, "different_manifest")
        env = run.get("environment", {}).get("manifests", {}).get("video")
        if env:
            check(env["sha256"] == env["expected"] == manifest and env["revision"] == common["revision"],
                  "unverified_manifest")
    # Older request digests include the image filename. Matching bytes alone
    # cannot prove the same prompt, size and duration when paths differ.
    if image_arg:
        check(duration is not None, "missing_duration_for_request_verification")
        opts = ["video", "--model", common["model"], "--size", f"{common['width']}x{common['height']}",
                "--duration-ms", str(duration), "--prompt", prompt, "--image", str(image_arg)]
        check(hashlib.sha256(json.dumps(opts).encode()).hexdigest() == left["input"], "baseline_request_mismatch")
    if left["input"] != right["input"]:
        check(("prompt_sha256" in left["result"] and "duration_ms" in left["result"] or image_arg)
              and "prompt_sha256" in right["result"] and "duration_ms" in right["result"],
              "different_request_or_missing_baseline_image_arg")
    devices = [r.get("devices") for r in (before, after)]
    if all(devices):
        check(devices[0] == devices[1], "different_gpu")
    return dict(common, duration_ms=duration, gpu_inventory_match=True if all(devices) else None,
                prompt_sha256=prompt_hash if "prompt_sha256" in right["result"] or image_arg else None,
                request_digest_match=left["input"] == right["input"])


def decode(ffmpeg, path, settings):
    proc = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
                           "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                           "-f", "rawvideo", "pipe:1"], capture_output=True, timeout=180)
    shape = settings["frames"], settings["height"], settings["width"], 3
    check(not proc.returncode and not proc.stderr.strip() and len(proc.stdout) == math.prod(shape), "rgb_decode")
    return np.frombuffer(proc.stdout, np.uint8).reshape(shape)


def pixels(frames, reference):
    adjacent, differences = [], []
    peak = changed = 0
    for i, frame in enumerate(frames):
        if i:
            adjacent.append(float(np.abs(frame.astype(np.int16) - frames[i-1]).mean()))
        diff = np.abs(frame.astype(np.int16) - reference[i])
        peak = max(peak, int(diff.max()))
        changed += int(np.count_nonzero(diff.any(axis=-1)))
        differences.append(float(diff.mean()))
    return dict(decoded_rgb_sha256=hashlib.sha256(frames).hexdigest(),
                adjacent_mean_abs=adjacent, identical_adjacent_pairs=adjacent.count(0.0),
                vs_baseline_first=dict(max_abs=peak, mean_abs=sum(differences)/len(differences),
                                       changed_pixels=changed, per_frame_mean_abs=differences))


def measurements(row):
    meta = row["result"]
    metrics = meta["metrics"]
    values = {**meta, **metrics, "wall_s": row["wall_s"]}
    for field in ("read_ms", "hash_ms"):
        if field in metrics.get("verification", {}):
            values["verification_" + field] = metrics["verification"][field]
    data = {k: values[k] for k in METRICS if k in values}
    check(all(math.isfinite(v) and v >= 0 for v in data.values())
          and data["wall_s"] > 0 and data["total_ms"] > 0, "invalid_measurements")
    return data


def repeat_statistics(results):
    repeated = [row["metrics"] for row in results if row["stage"] == "repeat"]
    summary = {}
    for key in METRICS:
        if repeated and all(key in item for item in repeated):
            values = [item[key] for item in repeated]
            summary[key] = dict(median=median(values), minimum=min(values), maximum=max(values))
    return dict(repeats=len(repeated), repeat_summary=summary,
                distinct_mp4s=len({row["mp4_sha256"] for row in results}))


def summarize(folder, report, args, clips, reference):
    results = []
    for i, row in enumerate(report["cases"]):
        meta = row["result"]
        name = f"{row['index']:02d}-{i:02d}.mp4"
        check(row.get("file", name) == name, "unexpected_filename")
        path = folder / name
        sha = digest(path)
        check(sha == meta["sha256"] and path.stat().st_size == meta["bytes"], "mp4_digest")
        if sha not in clips:
            info = inspect(args.ffprobe, path, meta, 256 << 20)
            frames = decode(args.ffmpeg, path, meta)
            if reference is None:
                reference = frames
            clips[sha] = {**info, **pixels(frames, reference)}
        results.append(dict(stage=row["stage"], mp4_sha256=sha, metrics=measurements(row),
                            verification_hit=meta["metrics"].get("verification", {}).get("hit"),
                            blank_cache_hit=meta.get("umt5", {}).get("blank_cache_hit"),
                            effective_path=meta.get("sky_cuda", {}).get("effective_path"),
                            kv_blocks=meta.get("sky_cuda", {}).get("kv_blocks"),
                            device_samples=row.get("device_samples")))
    first = report["cases"][0]["result"]
    return dict(executable=report["executable"], report_sha256=digest(folder / "report.json"),
                request_sha256=report["cases"][0]["input"], devices=report.get("devices"),
                checkout=report.get("environment", {}).get("checkout"), sky_cuda=first.get("sky_cuda"),
                joined=first.get("umt5", {}).get("joined"),
                runs=results, **repeat_statistics(results)), reference


def compare(args):
    a, b = load(args.baseline), load(args.candidate)
    identity = match(a, b, args.baseline_image_arg)
    clips = {}
    old, ref = summarize(args.baseline, a[0], args, clips, None)
    new, _ = summarize(args.candidate, b[0], args, clips, ref)
    first, second = (item["runs"][0]["metrics"] for item in (old, new))
    reductions = {k: 1-second[k]/first[k] for k in METRICS if k in second and first.get(k)}
    changes = {k: 1-new["repeat_summary"][k]["median"]/s["median"]
               for k, s in old["repeat_summary"].items() if s["median"] and k in new["repeat_summary"]}
    return dict(identity=identity, baseline=old, candidate=new, clips=clips,
                first_reduction=reductions, repeat_median_reduction=changes,
                first_wall_reduction_at_least_30_percent=reductions["wall_s"] >= .3,
                first_server_reduction_at_least_30_percent=reductions["total_ms"] >= .3)


def markdown(report):
    def fmt(row, k):
        return f"{row[k]:,.3f}" if k in row else "-"

    def repeat(run, key):
        s = run["repeat_summary"].get(key)
        return f"{s['median']:,.3f} [{s['minimum']:,.3f}, {s['maximum']:,.3f}]" if s else "-"

    a, b = report["baseline"], report["candidate"]
    first, second = (item["runs"][0]["metrics"] for item in (a, b))
    lines = ["# SkyReels FP32 clip comparison", "",
             f"First wall time reduction {report['first_reduction']['wall_s']:.2%}. "
             f"First server time reduction {report['first_reduction']['total_ms']:.2%}.",
             f"Repeat medians and ranges exclude both warm-ups. Repeat counts {a['repeats']} and {b['repeats']}.",
             "", "| Metric | Baseline first | Candidate first | Baseline repeats | Candidate repeats |",
             "|---|---:|---:|---:|---:|"]
    for k in METRICS:
        if k in first or k in second:
            lines.append(f"| {k} | {fmt(first, k)} | {fmt(second, k)} | {repeat(a, k)} | {repeat(b, k)} |")
    hit = {True: "hit", False: "miss", None: "-"}
    for name, run in (("Baseline", a), ("Candidate", b)):
        if not run["repeats"]:
            continue
        hashes = run["distinct_mp4s"]
        consistency = "All MP4 hashes matched." if hashes == 1 else f"Found {hashes} distinct MP4 hashes."
        lines += ["", f"### {name} requests", "", consistency,
                  "GPU samples include other processes on the same device.", "",
                  "| Request | Stage | Server s | Wall s | Path | KV blocks | Model verification | Blank text | Device peak MiB | MP4 vs first |",
                  "|---:|---|---:|---:|---|---:|---|---|---:|---|"]
        for index, row in enumerate(run["runs"], 1):
            m = row["metrics"]
            samples = (row["device_samples"] or {}).values()
            peak = next(iter(samples))["peak_mib"] if len(samples) == 1 else "-"
            equal = "same" if row["mp4_sha256"] == run["runs"][0]["mp4_sha256"] else "different"
            kv = row["kv_blocks"] if row["kv_blocks"] is not None else "-"
            lines.append(f"| {index} | {row['stage']} | {m['total_ms']/1000:.3f} | {m['wall_s']:.3f} | "
                         f"{row['effective_path'] or '-'} | {kv} | {hit[row['verification_hit']]} | "
                         f"{hit[row['blank_cache_hit']]} | {peak} | {equal} |")
    lines += ["", "| First clip | Frames | Range | Adjacent identical pairs | RGB MAE vs baseline | Max error |",
              "|---|---:|---|---:|---:|---:|"]
    for name, run in (("Baseline", a), ("Candidate", b)):
        clip = report["clips"][run["runs"][0]["mp4_sha256"]]
        d = clip["vs_baseline_first"]
        lines.append(f"| {name} | {clip['frames']} | {clip['color_range']} | {clip['identical_adjacent_pairs']} "
                     f"| {d['mean_abs']:.6f} | {d['max_abs']} |")
    lines += ["", "Frame differences describe decoded RGB. Motion instructions and full latent accuracy "
              "require separate evaluations."]
    if not report["identity"]["gpu_inventory_match"]:
        lines.append("GPU inventory was missing in at least one report. Independently confirm the same hardware.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-image-arg", type=Path)
    parser.add_argument("--ffprobe", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffprobe.exe")
    parser.add_argument("--ffmpeg", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffmpeg.exe")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args)
    except CheckFailed as exc:
        parser.error(str(exc))
    text = markdown(report)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.out / "comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
