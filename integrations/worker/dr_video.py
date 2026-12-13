"""Opt-in FP32 I2V adapter. Install beside the Worker's skyreels.py.

Only advertise PROFILE after the backend supports this profile and its
manifest. It is incompatible with the existing BF16 assignment.
"""
from errno import ENOSPC
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess
from time import monotonic

from .bundle import MAX_MP4_BYTES, identifier, integer, sha256_file
from .dr_client import run
from .encoder import video_encoder
from .skyreels import DIMENSIONS, EngineError, FPS, REVISION, STEPS

PROFILE = {"id": "skyreels-v2-i2v-540p-fp32", "version": 1}
PIN = "2ebddae5eaa54f0902c00656b5f705d9aa8c47f4"
MODEL = "skyreels-i2v"


def inference_settings(job):
    try:
        timeline = job["timeline"]
        inputs = job["inputs"]
        length = timeline["targetDurationMs"]
        width, height = DIMENSIONS[timeline["aspectRatio"]]
        if (REVISION != PIN or STEPS != 30 or FPS != 24 or job["profile"] != PROFILE
                or job["schemaVersion"] != 1 or job["kind"] != "image_to_video"
                or not identifier(job["jobId"]) or not identifier(job["shotId"])
                or not integer(job["shotRevision"], 0, 2**53 - 1)
                or not integer(length, 250, 4000) or not identifier(inputs["firstFrameAssetId"])
                or not integer(inputs["seed"], 0, 2**31 - 1)
                or not isinstance(inputs["motionPrompt"], str)
                or not 1 <= len(inputs["motionPrompt"].strip()) <= 8000):
            raise ValueError
        return {"width": width, "height": height, "duration_ms": length,
                "frames": round(length * FPS / 1000),
                "inference_frames": max(9, 4 * ((ceil(length * FPS / 1000) + 2) // 4) + 1),
                "seed": inputs["seed"], "prompt": inputs["motionPrompt"].strip()}
    except (ValueError, KeyError, TypeError):
        raise EngineError("UNSUPPORTED_INPUT") from None


def _verify(meta, settings, rgb):
    expected = {key: settings[key] for key in ("width", "height", "frames", "inference_frames", "seed")}
    size = settings["width"] * settings["height"] * settings["frames"] * 3
    expected.update({"revision": PIN, "precision": "fp32", "format": "rgb24", "steps": 30, "fps": 24,
                     "flow_shift": 5, "guidance": 5, "bytes": size})
    if (any(meta.get(k) != v for k, v in expected.items())
            or meta.get("device") not in ("cpu", "cuda", "hybrid")
            or rgb.stat().st_size != size or sha256_file(rgb) != meta["sha256"]):
        raise EngineError("RENDER_ERROR")
    metrics = meta["metrics"]
    for key in ("total_ms", "peak_gpu_allocated_bytes"):
        if not isfinite(metrics[key]) or metrics[key] < 0:
            raise EngineError("RENDER_ERROR")


def _json(path, value):
    partial = path.with_suffix(".partial.json")
    try:
        partial.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _resume(state, original, signature):
    try:
        record = json.loads(state.read_text(encoding="utf-8"))
        if record["request"] != signature:
            return None
        report = record["report"]
        info = report["original"]
        if (report["modelRevision"] == PIN and report["precision"] == "fp32"
                and 0 < original.stat().st_size == info["bytes"] <= MAX_MP4_BYTES
                and sha256_file(original) == info["sha256"]):
            return report
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        pass
    return None


class _Stopped(Exception):
    pass


class DumbRunnerVideoEngine:
    def __init__(self, slot, ffmpeg):
        self.slot = slot["id"] if isinstance(slot, dict) else slot
        self.ffmpeg = ffmpeg
        self.model_load_ms = None

    def close(self):
        # dr_client owns each HTTP operation. No subprocess persists between jobs.
        pass

    def _encode(self, source_flags, destination, check, preview=False):
        profile = ("24", "4M", "8M") if preview else ("16", "20M", "20M")
        # Match the native MP4 writer. Convert full-range RGB only once.
        # For previews let the decoder supply the master's range and matrix.
        convert = "scale=out_range=tv:out_color_matrix=bt709"
        if not preview:
            convert += ":in_range=full"
        command = [self.ffmpeg, "-nostdin", "-v", "error", "-y", *source_flags,
                   "-vf", convert, "-color_range", "tv", "-colorspace", "bt709",
                   "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-an", "-c:v", "libx264", "-threads", "1", "-crf", profile[0],
                   "-maxrate", profile[1], "-bufsize", profile[2], "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(destination)]
        timeout = monotonic() + 60
        with video_encoder(command) as process:
            while process.poll() is None:
                check()
                if monotonic() >= timeout:
                    raise EngineError("RENDER_ERROR")
                try:
                    process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
        if not 0 < destination.stat().st_size <= MAX_MP4_BYTES:
            raise EngineError("RENDER_ERROR")

    def render(self, job, directory, image, should_stop, report_progress):
        from PIL import Image

        settings = inference_settings(job)
        started = monotonic()
        deadline = started + 3600
        directory = Path(directory)
        rgb = directory / "dumbrunner.rgb"
        master = directory / "original.partial.mp4"
        original = directory / "original.mp4"
        preview = directory / "preview.mp4"
        partial = directory / "preview.partial.mp4"
        state = directory / "dumbrunner.original.json"

        def check():
            if should_stop():
                raise _Stopped
            if monotonic() >= deadline:
                raise EngineError("RENDER_ERROR")

        reported = 30
        frames = settings["inference_frames"]
        stages = {"umt5": (30, 34, 24), "clip": (34, 36, 31), "vae_encode": (36, 40, frames),
                  "diffusion": (40, 70, STEPS), "vae_decode": (70, 75, frames)}

        def progress(status):
            nonlocal reported
            stage = status.get("stage")
            done, total = status.get("completed", 0), status.get("total", 0)
            if stage not in stages:
                return
            start, end, expected = stages[stage]
            # Older servers may briefly report the preceding stage's
            # counters, e.g. diffusion 9/9 before the first of 30 steps.
            if total != expected or not 0 <= done <= total:
                return
            value = start + round((end - start) * done / total)
            if value > reported:
                report_progress(value)
                reported = value

        try:
            check()
            width, height = settings["width"], settings["height"]
            size = f"{width}x{height}"
            fields = {key: settings[key] for key in ("prompt", "duration_ms", "seed")}
            fields.update(model=MODEL, output_format="rgb24", size=size)
            # Preserve the aspect ratio and original dimensions. The C++ pipeline pads once.
            with Image.open(image) as source, BytesIO() as stream:
                source.convert("RGB").save(stream, format="PNG")
                png = stream.getvalue()
            signature = sha256(PIN.encode() + png + json.dumps(fields, sort_keys=True).encode()).hexdigest()
            report = _resume(state, original, signature)
            if report is None:
                check()
                meta = run("video", fields, rgb, should_stop, png=png,
                           seconds=max(1, int(deadline - monotonic())), progress=progress)
                check()
                _verify(meta, settings, rgb)
                if reported < 75:
                    report_progress(75)
                self._encode(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", size,
                              "-framerate", str(FPS), "-i", str(rgb)], master, check)
                check()
                metrics = meta["metrics"]
                self.model_load_ms = metrics.get("load_ms")
                report = {"modelRevision": PIN, "inferenceFrames": settings["inference_frames"],
                          "outputFrames": settings["frames"], "steps": STEPS, "precision": "fp32",
                          "device": meta["device"], "slotId": self.slot,
                          "inferenceMs": round(metrics["total_ms"]),
                          "peakVramMiB": ceil(metrics["peak_gpu_allocated_bytes"] / 1024**2),
                          "original": {"sha256": sha256_file(master), "bytes": master.stat().st_size}}
                master.replace(original)
                _json(state, {"request": signature, "report": report})
            check()
            report_progress(80)
            self._encode(["-i", str(original)], partial, check, preview=True)
            check()
            report["elapsedMs"] = max(1, round((monotonic() - started) * 1000), report["inferenceMs"])
            _json(directory / "preview.meta.json", report)
            partial.replace(preview)
            rgb.unlink(missing_ok=True)
            return preview
        except (_Stopped, InterruptedError):
            return None
        except OSError as exc:
            raise EngineError("DISK_FULL" if exc.errno == ENOSPC else "RENDER_ERROR") from None
        except (KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError):
            if should_stop():
                return None
            raise EngineError("RENDER_ERROR") from None
        finally:
            master.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
