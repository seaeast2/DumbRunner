"""Measure cold, warm-up and repeated native generations or run the fixed acceptance suites."""
import argparse
from contextlib import nullcontext, suppress
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import time
import wave

from generation_cases import SPEECH, IMAGE, VIDEO
from verify_http import ROOT, local_server, CHAT, PROMPT
from verify_generation import JOBS, binary, post_file

WORKER = "6aeb8cfc1a84fff060e2e73638ba8aad9d968316"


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
                raise RuntimeError(str(job.get("error", job["status"])))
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


def run(client):
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(executable=sha(args.exe), config=sha(args.config), worker_revision=WORKER,
                  kind=args.kind, transport="http" if client else "cli", cases=[],
                  input_sha256=sha(args.image) if args.kind == "video" else None)
    target = args.out/"report.json"

    def save():
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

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
        report["cases"].append(row)
        if kind == "video" and args.kind == "demo":
            report["input_sha256"] = sha(args.image)
        start = time.perf_counter()
        save()
        try:
            if client:
                meta = generate_http(client, kind, opts, dest, row, save)
            else:
                proc = subprocess.run(cmd, capture_output=True)
                if proc.returncode:
                    raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-512:])
                meta = json.loads(proc.stdout)
            row["wall_s"] = time.perf_counter()-start
            row["result"] = meta
            save()
            duration = verify(dest, meta)
            row["seconds"] = meta["metrics"]["total_ms"]/1000
            if duration:
                row["rtf"] = row["seconds"]/duration
            if args.transcribe and kind == "speech":
                read = subprocess.run([args.exe, "transcribe", "--config", args.config, "--input", dest,
                                       "--language", "ko"], capture_output=True, check=True)
                row["transcription"] = json.loads(read.stdout)["text"]
        except Exception as error:
            row.setdefault("wall_s", time.perf_counter()-start)
            row["failure"] = f"{type(error).__name__}: {error}"[-512:]
            save()
            if not args.suite:
                raise
        save()
    if args.check_chat:
        report["greedy_after"] = greedy()
        save()
        assert report["greedy_after"] == report["greedy_before"]
    rows = [r for r in report["cases"] if r["stage"] == "repeat"]
    if rows:
        report["repeat_summary"] = {}
        metrics = [{**r, **r["result"]["metrics"]} for r in rows]
        for key in ("wall_s", "seconds", "rtf", "queue_ms", "load_ms", "inference_ms", "encode_ms",
                    "process_peak_ram_bytes", "peak_gpu_allocated_bytes", "h2d_bytes", "d2h_bytes"):
            values = [r[key] for r in metrics if key in r]
            if values:
                report["repeat_summary"][key] = dict(median=median(values), minimum=min(values), maximum=max(values))
    save()
    if any("failure" in r for r in report["cases"]):
        raise SystemExit("Some cases failed, see report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/generation.json")
    parser.add_argument("--kind", required=True, choices=["speech", "image", "video", "demo"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--http", action="store_true", help="reuse a loopback server and record phase progress")
    parser.add_argument("--check-chat", action="store_true", help="check greedy token IDs across generation")
    parser.add_argument("--size", help="image or video size for a single case")
    parser.add_argument("--duration-ms", type=int)
    parser.add_argument("--prompt-index", type=int, help="zero-based fixed prompt in generation_cases.py")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ffprobe", type=Path, default=ROOT/".tools/ffmpeg/bin/ffprobe.exe")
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
    with local_server(args.exe, args.config) if args.http else nullcontext(None) as client:
        run(client)
