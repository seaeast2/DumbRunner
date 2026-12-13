"""Offline integration test with an actual Worker checkout and libx264 FFmpeg.

Only the generator call is replaced. The adapter receives packed RGB frames,
then invokes the Worker's encoder and writes recoverable original/preview files.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", type=Path, required=True, help="path to workers/video/src")
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--ffprobe", default="ffprobe")
    args = ap.parse_args()
    sys.path.insert(0, str(args.worker))
    import ssulvideo_worker
    ssulvideo_worker.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "integrations/worker"))
    from ssulvideo_worker import dr_video, skyreels

    job = {"jobId": "job", "shotId": "shot", "shotRevision": 1, "profile": dr_video.PROFILE,
           "schemaVersion": 1, "kind": "image_to_video",
           "timeline": {"targetDurationMs": 250, "aspectRatio": "1:1"},
           "inputs": {"firstFrameAssetId": "asset", "motionPrompt": "  Move right. ", "seed": 42}}
    try:
        dr_video.inference_settings({**job, "profile": skyreels.PROFILE})
    except skyreels.EngineError as err:
        assert err.code == "UNSUPPORTED_INPUT"
    else:
        raise AssertionError("Accepted incompatible Worker profile")
    for aspect in ("1:1", "16:9", "9:16"):
        for ms, target, expected in ((250, 6, 9), (1000, 24, 25), (2000, 48, 49), (4000, 96, 97)):
            case = {**job, "timeline": {"targetDurationMs": ms, "aspectRatio": aspect}}
            settings = dr_video.inference_settings(case)
            assert settings["frames"] == target and settings["inference_frames"] == expected
    calls = []

    def generate(kind, fields, destination, should_stop, *, png, seconds, progress):
        assert not should_stop() and kind == "video" and 3500 < seconds <= 3600
        assert fields["size"] == "544x544" and fields["output_format"] == "rgb24"
        assert fields["prompt"] == "Move right."
        with Image.open(BytesIO(png)) as image:
            assert image.mode == "RGB" and image.format == "PNG" and image.size == (71, 53)
        calls.append(kind)
        progress({"stage": "umt5", "completed": 24, "total": 24})
        progress({"stage": "clip", "completed": 24, "total": 24})
        progress({"stage": "vae_encode", "completed": 9, "total": 9})
        progress({"stage": "diffusion", "completed": 9, "total": 9})
        progress({"stage": "diffusion", "completed": 0, "total": 30})
        progress({"stage": "diffusion", "completed": 15, "total": 30})
        progress({"stage": "vae_decode", "completed": 30, "total": 30})
        progress({"stage": "vae_decode", "completed": 1, "total": 9})
        raw = b"".join(bytes([25*i, 50, 200])*(544*544) for i in range(6))
        destination.write_bytes(raw)
        return {"width": 544, "height": 544, "frames": 6, "inference_frames": 9, "seed": 42,
                "fps": 24, "format": "rgb24", "revision": dr_video.PIN, "precision": "fp32",
                "steps": 30, "guidance": 5, "flow_shift": 5, "bytes": len(raw),
                "sha256": sha256(raw).hexdigest(), "device": "cpu",
                "metrics": {"total_ms": 100, "peak_gpu_allocated_bytes": 0}}

    def inspect(path):
        cmd = [args.ffprobe, "-v", "error", "-show_streams", "-of", "json", str(path)]
        stream, = json.loads(subprocess.check_output(cmd))["streams"]
        assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
        assert stream["color_range"] == "tv" and stream["color_space"] == "bt709"
        assert stream["width"] == stream["height"] == 544
        assert stream["r_frame_rate"] == "24/1" and int(stream["nb_frames"]) == 6

    with tempfile.TemporaryDirectory() as temp, patch.object(dr_video, "run", generate):
        root = Path(temp)
        image = root / "start.webp"
        Image.new("RGB", (71, 53), color=(100, 150, 50)).save(image)
        engine = dr_video.DumbRunnerVideoEngine("cpu", args.ffmpeg)
        events = []
        assert engine.render(job, root, image, lambda: True, events.append) is None and not calls
        preview = engine.render(job, root, image, lambda: False, events.append)
        assert events == [34, 40, 55, 71, 75, 80]
        original = root / "original.mp4"
        for path in (original, preview):
            inspect(path)
        report = json.loads((root / "preview.meta.json").read_text(encoding="utf-8"))
        assert report["original"]["sha256"] == sha256(original.read_bytes()).hexdigest()
        assert report["precision"] == "fp32" and report["peakVramMiB"] == 0
        preview.unlink()
        inspect(engine.render(job, root, image, lambda: False, events.append))
        assert calls == ["video"], "lost preview caused duplicate generation"
        assert not list(root.glob("*.partial.*")) and not list(root.glob("*.rgb"))
        engine.close()
    print("Verified Worker RGB24, libx264 original, preview, cancellation and original recovery")


if __name__ == "__main__":
    main()
