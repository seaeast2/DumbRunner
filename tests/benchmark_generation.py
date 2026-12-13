"""Measure cold, warm-up and repeated native generations or run the fixed acceptance suites."""
import argparse
from contextlib import nullcontext, suppress
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import time
import wave

from device_samples import DeviceSamples
from generation_cases import SPEECH, IMAGE, VIDEO
from verify_http import ROOT, local_server, CHAT, PROMPT
from verify_generation import JOBS, binary, post_file

WORKER = "6aeb8cfc1a84fff060e2e73638ba8aad9d968316"


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=30,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment(config):
    # Record actual contents, not just the configured expected hashes. Source
    # revision is the checkout at benchmark time, not proof of how an exe was built.
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    manifests = {}
    for role, item in cfg.get("generators", {}).items():
        path = config.parent / item["manifest"]
        manifests[role] = dict(sha256=sha(path) if path.is_file() else None,
                               expected=item["manifest_sha256"], revision=item["revision"],
                               backend=item["backend"], timeout_s=item["timeout_seconds"])
    changed = git("status", "--porcelain", "--", "src", "apps", "CMakeLists.txt", "scripts", "tests")
    switches = ("DR_PROFILE", "DR_SKY_PATH", "DR_SKY_GEMM", "DR_SKY_KV_BLOCKS", "DR_SKY_JOINED",
                "DR_SKY_BLANK_CACHE", "DR_SKY_VERIFY_CACHE", "DR_SKY_CACHE_MIB", "DR_SKY_KEY_TILE",
                "DR_SKY_CACHE_POLICY", "DR_SKY_FUSE", "DR_SKY_QKV", "DR_SKY_PINNED",
                "DR_SKY_VERIFY_TTL_SECONDS", "DR_SKY_PREFETCH", "DR_SKY_RESIDUAL_NORM")
    return dict(checkout=git("rev-parse", "HEAD"), dirty=None if changed is None else bool(changed),
                python=platform.python_version(), platform=platform.platform(),
                options={k: os.environ[k] for k in switches if k in os.environ},
                threads=cfg.get("threads"), reserve_mib=cfg.get("reserve_mib"), manifests=manifests)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def cases(kind, suite):
    if kind == "speech":
        for i in range(len(SPEECH)) if suite else (args.prompt_index,):
            text = SPEECH[i]
            yield i, ["speak", "--model", "tts-ko", "--voice", "Sohee", "--input", text,
                      "--language", "ko", "--instructions", "차분하게 읽어 주세요."], "wav"
    if kind == "image":
        for i in range(2 * len(IMAGE)) if suite else (args.prompt_index,):
            pattern, *words = IMAGE[i // 2]
            yield i, ["image", "--model", "sd15-dev", "--size", "512x512" if suite else args.size or "512x512",
                      "--prompt", pattern.format(words[i % 2])], "png"
    if kind == "video":
        sizes = ["960x544", "544x960", "544x544"]
        matrix = [(size, ms, VIDEO[0]) for size in sizes for ms in [250, 1000, 2000, 4000]]
        matrix.extend((sizes[0], 1000, prompt) for prompt in VIDEO[1:])
        requests = enumerate(matrix) if suite else [(args.prompt_index,
                                                     (args.size or "544x544", args.duration_ms, VIDEO[args.prompt_index]))]
        for i, (size, ms, prompt) in requests:
            yield i, ["video", "--model", "skyreels-i2v", "--size", size, "--duration-ms", str(ms),
                      "--prompt", prompt, "--image", str(args.image)], "mp4"


def verify(path, meta):
    assert sha(path) == meta["sha256"] and path.stat().st_size == meta["bytes"]
    if path.suffix == ".wav":
        with wave.open(str(path), "rb") as wav:
            assert wav.getparams()[:4] == (1, 2, 24000, meta["samples"])
            return wav.getnframes()/24000
    if path.suffix == ".png":
        from PIL import Image
        with Image.open(path) as img:
            assert img.mode == "RGB" and img.size == (meta["width"], meta["height"])
            img.load()
        return None
    probe = subprocess.run([args.ffprobe, "-v", "error", "-show_streams", "-show_packets",
                            "-of", "json", path], capture_output=True, check=True)
    info = json.loads(probe.stdout)
    stream, = info["streams"]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p" and stream["avg_frame_rate"] == "24/1"
    assert (stream["width"], stream["height"]) == (meta["width"], meta["height"])
    assert len(info["packets"]) == meta["frames"]
    for i, packet in enumerate(info["packets"]):
        assert abs(float(packet["pts_time"])-i/24) < 1e-6
    return meta["frames"]/24


def generate_http(client, kind, opts, dest, row, save):
    # Reuse a single server across first, warm-up and measured requests.
    fields = {k[2:].replace("-", "_"): v for k, v in zip(opts[1::2], opts[2::2])}
    fields.update(kind=kind, seed=42)
    if kind == "video":
        png = Path(fields.pop("image")).read_bytes()
        ticket = post_file(client, JOBS, png, fields)
    else:
        ticket = client.request("POST", JOBS, 202, fields)
    path = JOBS + "/" + ticket["id"]
    job = ticket
    try:
        while True:
            job = client.request("GET", path)
            progress = [job["stage"], job["completed"], job["total"]]
            if row.get("progress") != progress:
                row["progress"] = progress
                save()
                print(*progress, flush=True)
            if job["status"] == "succeeded":
                break
            if job["status"] not in ("queued", "running"):
                raise RuntimeError(job.get("error", {}).get("code", job["status"]))
            time.sleep(1)
        mime = dict(speech="audio/wav", image="image/png", video="video/mp4")[kind]
        payload = binary(client, path+"/content", mime)
        assert hashlib.sha256(payload).hexdigest() == job["result"]["sha256"]
        dest.write_bytes(payload)
        return job["result"]
    finally:
        with suppress(OSError, AssertionError):
            client.request("DELETE", path, 200 if job["status"] not in ("queued", "running") else 202)


def requests_for_run():
    if args.kind == "demo":
        for kind, name in [("speech", "line.wav"), ("image", "station.png"), ("video", "shot.mp4")]:
            _, opts, _ = next(cases(kind, False))
            yield kind, 0, opts, name, "first"
        return
    for index, opts, ext in cases(args.kind, args.suite):
        for repeat in range(1 if args.suite or args.single else args.repeats+3):
            stage = "case" if args.suite else "first" if not repeat else "warmup" if repeat < 3 else "repeat"
            yield args.kind, index, opts, f"{index:02d}-{repeat:02d}.{ext}", stage
    if args.motion_check:
        # Keep A -> B -> A and the stationary control on this same server.
        # These are qualitative checks, never extra samples of the measured run.
        for index, name in ((1, "left"), (0, "right-again"), (2, "still")):
            changed = opts.copy()
            changed[changed.index("--prompt") + 1] = VIDEO[index]
            yield "video", index, changed, name + ".mp4", "motion"


def run(client, sampler):
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(executable=sha(args.exe), config=sha(args.config), worker_revision=WORKER,
                  kind=args.kind, transport="http" if client else "cli", cases=[],
                  input_sha256=sha(args.image) if args.kind == "video" else None,
                  environment=environment(args.config), devices=sampler.devices)
    target = args.out/"report.json"

    def save():
        report["devices"] = sampler.devices
        pending = target.with_suffix(".tmp")
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(target)

    def greedy():
        request = {"model": json.loads(args.config.read_text(encoding="utf-8"))["text"]["id"],
                   "messages": [{"role": "user", "content": PROMPT}], "temperature": 0, "max_tokens": 3}
        return client.request("POST", CHAT, body=request)["dr_ids"]

    if args.check_chat:
        report["greedy_before"] = greedy()
    for kind, index, opts, name, stage in requests_for_run():
        dest = args.out/name
        cmd = [args.exe, *opts, "--seed", "42", "--output", dest, "--config", args.config]
        row = dict(kind=kind, file=name, index=index, stage=stage,
                   input=hashlib.sha256(json.dumps(opts).encode()).hexdigest())
        if stage == "motion":
            report.setdefault("motion_cases", []).append(row)
        else:
            report["cases"].append(row)
        if kind == "video" and args.kind == "demo":
            report["input_sha256"] = sha(args.image)
        save()
        sampler.begin()
        start = time.perf_counter()
        phase = "request"
        try:
            if client:
                meta = generate_http(client, kind, opts, dest, row, save)
            else:
                proc = subprocess.run(cmd, capture_output=True)
                if proc.returncode:
                    raise RuntimeError(f"generation process exited with {proc.returncode}")
                meta = json.loads(proc.stdout)
            row["wall_s"] = time.perf_counter()-start
            row["device_samples"] = sampler.end()
            row["result"] = meta
            save()
            phase = "file_verification"
            duration = verify(dest, meta)
            if stage == "motion":
                first = report["cases"][0]["result"]
                assert meta["input_sha256"] == first["input_sha256"] == report["input_sha256"]
                assert meta["prompt_sha256"] == hashlib.sha256(VIDEO[index].encode()).hexdigest()
                if index == 0:
                    report["right_reproduced"] = meta["sha256"] == first["sha256"]
                    assert report["right_reproduced"], "A-B-A produced different MP4 bytes"
            row["seconds"] = meta["metrics"]["total_ms"]/1000
            if duration:
                row["rtf"] = row["seconds"]/duration
            if args.transcribe and kind == "speech":
                phase = "transcription"
                read = subprocess.run([args.exe, "transcribe", "--config", args.config, "--input", dest,
                                       "--language", "ko"], capture_output=True)
                if read.returncode:
                    raise RuntimeError(f"transcription process exited with {read.returncode}")
                row["transcription"] = json.loads(read.stdout)["text"]
        except Exception as error:
            row.setdefault("wall_s", time.perf_counter()-start)
            if "device_samples" not in row:
                row["device_samples"] = sampler.end()
            row["failure_stage"] = row.get("progress", [phase])[0] if phase == "request" else phase
            row["failure"] = f"{type(error).__name__}: {error}"[-512:]
            save()
            if not args.suite and stage != "motion":
                raise
        save()
    worker_exit = 0
    if args.worker_after:
        # Only the test-owned loopback server is reused. A fresh Worker job
        # submits the actual input again, validates RGB24 and encodes both
        # outputs. Keep this request out of the native MP4 timing samples.
        from verify_sky_worker import main as render_worker
        worker_out = args.out / "worker"
        try:
            render_worker(["--exe", str(args.exe), "--config", str(args.config),
                           "--worker", str(args.worker_after), "--image", str(args.image),
                           "--ffmpeg", str(args.ffmpeg), "--ffprobe", str(args.ffprobe),
                           "--motion", ("right", "left", "still")[args.prompt_index],
                           "--size", args.size, "--duration-ms", str(args.duration_ms),
                           "--keep-rgb", "--out", str(worker_out)], existing=client)
        except SystemExit as error:
            worker_exit = error.code
        report["worker_after"] = dict(exit_code=worker_exit, report="worker/report.json")
        save()
    if args.check_chat:
        report["greedy_after"] = greedy()
        save()
        assert report["greedy_after"] == report["greedy_before"]
    rows = [r for r in report["cases"] if r["stage"] == "repeat"]
    if rows:
        report["repeat_summary"] = {}
        metrics = [{**r, **r["result"], **r["result"]["metrics"]} for r in rows]
        for key in ("wall_s", "seconds", "rtf", "queue_ms", "load_ms", "inference_ms", "encode_ms",
                    "process_peak_ram_bytes", "peak_gpu_allocated_bytes", "h2d_bytes", "d2h_bytes",
                    "gpu_kernel_ms", "gpu_copy_ms", "cache_hit_bytes", "cache_miss_bytes", "umt5_ms",
                    "clip_ms", "vae_encode_ms", "diffusion_ms", "vae_decode_ms", "gpu_init_ms"):
            values = [r[key] for r in metrics if key in r]
            if values:
                report["repeat_summary"][key] = dict(median=median(values), minimum=min(values), maximum=max(values))
    save()
    if any("failure" in r for r in report["cases"] + report.get("motion_cases", [])):
        raise SystemExit("Some cases failed, see report.json")
    if worker_exit:
        raise SystemExit(worker_exit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/generation.json")
    parser.add_argument("--kind", required=True, choices=["speech", "image", "video", "demo"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--http", action="store_true", help="reuse a loopback server and record phase progress")
    parser.add_argument("--sample-device", action="store_true", help="sample global VRAM via nvidia-smi once per second")
    parser.add_argument("--check-chat", action="store_true", help="check greedy token IDs across generation")
    parser.add_argument("--motion-check", action="store_true",
                        help="append left, right again and still prompts to a rightward HTTP video run")
    parser.add_argument("--size", help="image or video size for a single case")
    parser.add_argument("--duration-ms", type=int)
    parser.add_argument("--prompt-index", type=int, help="zero-based fixed prompt in generation_cases.py")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ffprobe", type=Path, default=ROOT/".tools/ffmpeg/bin/ffprobe.exe")
    parser.add_argument("--worker-after", type=Path, help="test a subsequent Worker render on this same HTTP server")
    parser.add_argument("--ffmpeg", type=Path, help="Worker verification requires a libx264-enabled executable")
    parser.add_argument("--transcribe", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--suite", action="store_true")
    mode.add_argument("--single", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.kind == "video" and not args.image:
        parser.error("--image required for video")
    if args.suite and (args.size or args.duration_ms is not None or args.prompt_index is not None):
        parser.error("the suite has fixed sizes, durations and prompts")
    if args.kind == "demo":
        if args.suite or args.image or args.size or args.duration_ms is not None or args.prompt_index is not None:
            parser.error("demo uses the fixed speech, image and 544x544 250 ms clip")
        args.image = args.out / "station.png"
    if args.kind != "video" and args.duration_ms is not None:
        parser.error("--duration-ms is only for video")
    args.duration_ms = 250 if args.duration_ms is None else args.duration_ms
    sizes = {"image": ("512x512", "1024x576"), "video": ("960x544", "544x960", "544x544")}
    if args.size and args.size not in sizes.get(args.kind, ()):
        parser.error(f"invalid --size for {args.kind}")
    args.size = args.size or sizes.get(args.kind, (None,))[0]
    args.prompt_index = args.prompt_index or 0
    if not 0 <= args.prompt_index < dict(speech=len(SPEECH), image=2*len(IMAGE), video=len(VIDEO), demo=1)[args.kind]:
        parser.error("prompt index outside the fixed input set")
    if args.repeats < 5:
        parser.error("at least five timed repeats required")
    if args.check_chat and not args.http:
        parser.error("--check-chat requires --http")
    if args.motion_check and (not args.http or args.kind != "video" or args.suite or args.prompt_index):
        parser.error("--motion-check requires HTTP video prompt 0 without --suite")
    if args.worker_after and (not args.http or args.kind != "video" or args.suite or
                              args.prompt_index > 2 or not args.ffmpeg):
        parser.error("--worker-after requires HTTP video, prompt 0..2, --ffmpeg and no --suite")
    with DeviceSamples(args.sample_device) as sampler, (local_server(args.exe, args.config) if args.http else nullcontext(None)) as client:
        run(client, sampler)
