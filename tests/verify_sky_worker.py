"""Offline FP32 Worker render against one new loopback server, without leases or uploads.

Use --exe for the native model. --self-test replaces only the generation call
with fixed RGB frames and never qualifies a device or measures model budgets.
"""
import argparse
from contextlib import contextmanager, nullcontext
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from unittest.mock import patch
from urllib.error import HTTPError

from PIL import Image
from device_samples import DeviceSamples
from generation_cases import VIDEO
from verify_http import ROOT, local_server

ASPECTS = {"544x544": "1:1", "960x544": "16:9", "544x960": "9:16"}
PROMPTS = dict(zip(("right", "left", "still"), VIDEO[:3]))
STAGES = {"queued", "loading", "verifying_model", "conditioning", "umt5", "clip", "vae_encode", "diffusion",
          "vae_decode", "encoding", "verifying", "complete"}
SERVER_ERRORS = {"deadline_exceeded", "deadline_unlikely", "hash_mismatch", "model_unavailable", "invalid_manifest",
                 "insufficient_vram", "insufficient_ram", "storage_full", "storage_error",
                 "cancelled", "verification_failed", "unsupported_media", "unsupported_profile"}
BUDGETS = {"server_ms": 3_000_000, "worker_ms": 3_600_000}


class CheckFailed(Exception):
    pass


def check(value, code):
    if not value:
        raise CheckFailed(code)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def ms(start):
    return round(1000 * (monotonic() - start), 3)


def save(out, report):
    partial = out / "report.partial.json"
    partial.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(out / "report.json")


def inspect(probe, path, settings, limit):
    size = path.stat().st_size
    check(0 < size <= limit, "mp4_size")
    # Decode frames. Encoded packet order can differ from presentation order.
    proc = subprocess.run([probe, "-v", "error", "-protocol_whitelist", "file", "-of", "json",
                           "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,time_base,"
                           "color_range,color_space,nb_frames:frame=pts,width,height,pix_fmt", str(path)],
                          capture_output=True, timeout=90, stdin=subprocess.DEVNULL)
    check(not proc.returncode and not proc.stderr.strip(), "mp4_decode")
    info = json.loads(proc.stdout)
    check(len(info["streams"]) == 1, "unexpected_media_streams")
    video = info["streams"][0]
    frames = info["frames"]
    check(video["codec_name"] == "h264" and Fraction(video["avg_frame_rate"]) == 24, "mp4_codec")
    check(len(frames) == int(video["nb_frames"]) == settings["frames"], "mp4_frame_count")
    for item in [video, *frames]:
        check(item["width"] == settings["width"] and item["height"] == settings["height"]
              and item["pix_fmt"] == "yuv420p", "mp4_geometry")
    base = Fraction(video["time_base"])
    check(all(int(f["pts"]) * base == Fraction(i, 24) for i, f in enumerate(frames)), "mp4_pts")
    check(video.get("color_range") == "tv" and video.get("color_space") == "bt709", "unexpected_mp4_range")
    return dict(bytes=size, sha256=digest(path), codec="h264", pixel_format="yuv420p",
                frames=len(frames), pts_verified=True, silent=True,
                color_range=video["color_range"], color_space=video["color_space"])


@contextmanager
def isolated(args, dr_client, report, existing=None):
    if args.self_test:
        yield
        return
    started = monotonic()
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        server = nullcontext(existing) if existing else local_server(args.exe, args.config, scratch=Path(scratch))
        with server as client:
            with patch.dict(os.environ, DR_GENERATION_URL=f"http://127.0.0.1:{client.port}"):
                report["startup_ms"] = None if existing else ms(started)
                report["server_reused"] = bool(existing)
                alias, revision, precision = dr_client.MODELS["video"]
                models = client.request("GET", "/v1/models")["data"]
                check(any(m.get("id") == alias and m.get("revision") == revision
                          and m.get("precision") == precision and m.get("files_present")
                          and args.size in m.get("sizes", []) for m in models), "unavailable_profile")
                report["ready_before"] = dr_client.ready("video")
                yield
                report["ready_after"] = dr_client.ready("video")
                check(report["ready_after"], "profile_verification_failed")


def render(args, worker, settings, job, report):
    real_run = worker.run
    engine = worker.DumbRunnerVideoEngine("dumbrunner-test", str(args.ffmpeg))
    real_encode = engine._encode
    out = args.out
    timing = report["timing_ms"]
    start = monotonic()

    def log(stage):
        report["stage"] = stage
        save(out, report)

    def progress(value):
        events = report["progress"]
        check(0 <= value <= 100 and (not events or value >= events[-1]["percent"]), "worker_progress")
        events.append(dict(percent=value, at_ms=ms(start)))

    def encode(flags, destination, stop, preview=False):
        label = "preview_encode" if preview else "original_encode"
        log(label)
        begin = monotonic()
        real_encode(flags, destination, stop, preview)
        timing[label] = ms(begin)

    def observed_run(kind, fields, destination, should_stop, *, png, seconds, progress):
        check(kind == "video" and fields["output_format"] == "rgb24"
              and fields["size"] == args.size and 0 < seconds <= 3600, "worker_request")
        sent = hashlib.sha256(png).hexdigest()
        report["request_timeout_s"] = seconds
        report["submitted_png_sha256"] = sent
        with Image.open(BytesIO(png)) as image:
            check(image.format == "PNG" and image.mode == "RGB", "worker_png")
        received = None

        def update(status):
            nonlocal received
            progress(status)
            if status["status"] == "succeeded":
                received = monotonic()
            if status.get("error"):
                error = status["error"]
                code = error.get("code")
                report["server_failure"] = {"status": error.get("status"), "retryable": bool(error.get("retryable")),
                                            "code": code if code in SERVER_ERRORS else "other"}
            stage = status.get("stage")
            tick = dict(stage=stage if stage in STAGES else "unknown",
                        completed=int(status.get("completed", 0)), total=int(status.get("total", 0)))
            if tick != report.get("last_status"):
                report["last_status"] = tick
                report.setdefault("stage_ms", {}).setdefault(tick["stage"], ms(start))
                log("server")

        begin = monotonic()
        if args.self_test:
            update(dict(status="running", stage="diffusion", completed=15, total=30))
            with destination.open("wb") as file:
                for i in range(settings["frames"]):
                    file.write(bytes([i, 80, 125]) * (settings["width"] * settings["height"]))
            meta = {k: settings[k] for k in ("width", "height", "frames", "inference_frames", "seed", "duration_ms")}
            meta.update(format="rgb24", revision=worker.PIN, precision="fp32", device="cpu", fps=24,
                        steps=30, flow_shift=5, guidance=5, sha256=digest(destination), bytes=destination.stat().st_size,
                        input_sha256=sent, prompt_sha256=report["prompt_sha256"],
                        metrics=dict(total_ms=0, queue_ms=0, peak_gpu_allocated_bytes=0))
        else:
            try:
                meta = real_run(kind, fields, destination, should_stop, png=png, seconds=seconds, progress=update)
            except TimeoutError:
                report["client_timeout"] = True
                report["meets_time_targets"] = False
                raise
            except HTTPError as exc:
                # A rejected submission never reaches the status callback.
                # Keep only the status and a known code, never the body.
                failure = report["server_failure"] = dict(status=exc.code, code="other")
                try:
                    error = json.loads(exc.read(8192))["error"]
                    if error.get("code") in SERVER_ERRORS:
                        failure.update(code=error["code"], retryable=bool(error.get("retryable")))
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    pass
                finally:
                    exc.close()
                raise
            check(received is not None, "missing_completion")
            timing["download_verify_delete"] = ms(received)
        timing["client"] = ms(begin)
        log("rgb_validation")
        check(meta["input_sha256"] == sent and meta["prompt_sha256"] == report["prompt_sha256"]
              and meta["duration_ms"] == args.duration_ms, "input_identity")
        size = settings["width"] * settings["height"] * settings["frames"] * 3
        check(size == meta["bytes"] == destination.stat().st_size and digest(destination) == meta["sha256"],
              "rgb_integrity")
        if args.keep_rgb:
            try:
                os.link(destination, out / "video.rgb")
            except OSError:
                shutil.copyfile(destination, out / "video.rgb")
        report["rgb"] = {k: meta[k] for k in ("sha256", "bytes", "format", "width", "height", "fps", "frames",
                                               "inference_frames", "device", "precision", "revision", "steps",
                                               "guidance", "flow_shift")}
        metrics = meta["metrics"]
        report["server"] = {k: metrics[k] for k in ("total_ms", "queue_ms", "peak_gpu_allocated_bytes",
                            "process_peak_ram_bytes", "process_page_faults", "process_read_bytes",
                            "h2d_bytes", "d2h_bytes", "load_ms", "inference_ms", "encode_ms",
                            "gpu_copy_ms", "gpu_kernel_ms", "profiling") if k in metrics}
        for key in ("total_ms", "queue_ms", "peak_gpu_allocated_bytes"):
            check(math.isfinite(metrics[key]) and metrics[key] >= 0, "invalid_server_metrics")
        for key in ("umt5_ms", "clip_ms", "vae_encode_ms", "diffusion_ms", "vae_decode_ms"):
            if key in meta:
                report["server"][key] = meta[key]
        cuda = meta.get("sky_cuda", {})
        report["sky_cuda"] = {k: cuda[k] for k in ("effective_path", "gemm", "ffn_bits", "fuse", "qkv",
                              "kv_blocks", "cache_policy", "cache_capacity", "key_tile", "query_tile",
                              "residual_norm", "kv_hit", "kv_miss", "kv_bytes", "arena_bytes") if k in cuda}
        report["server"]["verification"] = metrics.get("verification", {})
        report["server"]["umt5"] = meta.get("umt5", {})
        check(cuda.get("ffn_bits", 32) == 32, "experimental_storage_not_allowed")
        return meta

    # Observe the real calls in this process only. The Worker still validates
    # the RGB bytes, launches both encoders, commits metadata and cleans up.
    try:
        with patch.object(worker, "run", observed_run), patch.object(engine, "_encode", encode):
            preview = engine.render(job, out, args.image, lambda: False, progress)
    finally:
        timing["worker"] = ms(start)
        engine.close()
    check(preview == out / "preview.mp4", "worker_render_incomplete")
    check(report["progress"][-1]["percent"] == 80 and not (out / "dumbrunner.rgb").exists(),
          "worker_cleanup")


def exercise(args, report, existing=None):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.worker))
    import ssulvideo_worker
    ssulvideo_worker.__path__.insert(0, str(ROOT / "integrations/worker"))
    from ssulvideo_worker import dr_client, dr_video, skyreels
    job = {"jobId": "local-check", "shotId": "shot", "shotRevision": 1, "schemaVersion": 1,
           "profile": dr_video.PROFILE, "kind": "image_to_video",
           "timeline": {"targetDurationMs": args.duration_ms, "aspectRatio": ASPECTS[args.size]},
           "inputs": {"firstFrameAssetId": "local", "seed": args.seed, "motionPrompt": PROMPTS[args.motion]}}
    settings = dr_video.inference_settings(job)
    report["profile"] = job["profile"]
    report["prompt_sha256"] = hashlib.sha256(settings["prompt"].encode()).hexdigest()
    files = dict(image=args.image, worker=Path(skyreels.__file__), client=Path(dr_client.__file__),
                 adapter=Path(dr_video.__file__), ffmpeg=args.ffmpeg, ffprobe=args.ffprobe)
    if not args.self_test:
        files.update(executable=args.exe, config=args.config)
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))["generators"]["video"]
        files.update(manifest=args.config.parent / cfg["manifest"])
    report["sha256"] = {name: digest(path) for name, path in files.items()}
    encoders = subprocess.check_output([args.ffmpeg, "-hide_banner", "-encoders"], timeout=20, stderr=subprocess.DEVNULL)
    check(b" libx264 " in encoders, "missing_libx264")
    subprocess.run([args.ffprobe, "-version"], timeout=20, check=True, capture_output=True)
    report["stage"] = "startup"
    save(args.out, report)
    with isolated(args, dr_client, report, existing):
        report["stage"] = "worker"
        save(args.out, report)
        render(args, dr_video, settings, job, report)
    report["stage"] = "output_validation"
    save(args.out, report)
    for name in ("original", "preview"):
        report[name] = inspect(args.ffprobe, args.out / f"{name}.mp4", settings, dr_video.MAX_MP4_BYTES)
    metadata = json.loads((args.out / "preview.meta.json").read_text(encoding="utf-8"))
    server = report["server"]
    check(metadata["original"] == {k: report["original"][k] for k in ("bytes", "sha256")}
          and metadata["precision"] == "fp32" and metadata["modelRevision"] == dr_video.PIN
          and metadata["outputFrames"] == settings["frames"] and metadata["steps"] == 30
          and metadata["inferenceFrames"] == settings["inference_frames"]
          and metadata["device"] == report["rgb"]["device"]
          and metadata["peakVramMiB"] == math.ceil(server["peak_gpu_allocated_bytes"] / 1024**2)
          and metadata["inferenceMs"] == round(server["total_ms"]), "worker_metadata")
    if not args.self_test:
        report["server_within_budget"] = server["total_ms"] <= BUDGETS["server_ms"]
        report["worker_within_budget"] = report["timing_ms"]["worker"] <= BUDGETS["worker_ms"]
        report["meets_time_targets"] = report["server_within_budget"] and report["worker_within_budget"]


def main(argv=None, existing=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exe", type=Path)
    mode.add_argument("--self-test", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/generation.json")
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--ffprobe", type=Path, default=ROOT / ".tools/ffmpeg/bin/ffprobe.exe")
    parser.add_argument("--size", choices=ASPECTS, default="544x544")
    parser.add_argument("--motion", choices=PROMPTS, default="right")
    parser.add_argument("--duration-ms", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-rgb", action="store_true")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(mode="synthetic" if args.self_test else "worker", status="running", stage="preflight",
                  budgets=BUDGETS, seed=args.seed, size=args.size, duration_ms=args.duration_ms,
                  timing_ms={}, progress=[], meets_time_targets=None)
    with DeviceSamples(not args.self_test) as sampler:
        sampler.begin()
        try:
            exercise(args, report, existing)
            report.update(status="complete", stage="complete")
        except (Exception, KeyboardInterrupt) as exc:
            # Do not persist raw exception messages, input paths, prompts or job IDs.
            code = exc.args[0] if isinstance(exc, CheckFailed) else type(exc).__name__
            if getattr(exc, "code", None) in ("UNSUPPORTED_INPUT", "DISK_FULL", "RENDER_ERROR", "GENERATION_RETRY"):
                code = exc.code
            report.update(status="failed", error=code)
        finally:
            report["device_samples"] = sampler.end()
            report["devices"] = sampler.devices
    save(args.out, report)
    print(json.dumps({k: report[k] for k in ("status", "stage", "error", "timing_ms",
                                           "meets_time_targets") if k in report}, indent=2))
    if report["status"] != "complete":
        raise SystemExit(2)
    if report["meets_time_targets"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
