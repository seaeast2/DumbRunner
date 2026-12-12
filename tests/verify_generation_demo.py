"""Local stage 5 smoke test using the Sseulvideo Worker's real one-shot export."""
import argparse
from array import array
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000),
                "Expected mono 24 kHz PCM16 WAV")
        count = wav.getnframes()
        samples = array("h", wav.readframes(count))
        require(len(samples) == count and count > 0, "Truncated or empty WAV")
        return samples


def prepare(worker, args, work, samples):
    streams = json.loads(worker.execute(args.ffprobe, [
        "-v", "error", "-protocol_whitelist", "file", "-show_streams", "-of", "json", str(args.video)
    ], work))["streams"]
    require(len(streams) == 1, "Expected a silent, single-stream input")
    video = streams[0]
    require(video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
            and Fraction(video["avg_frame_rate"]) == 24, "Expected 24 fps H.264 YUV420P")
    width, height = video["width"], video["height"]
    aspect = "1:1" if width == height else "16:9" if width > height else "9:16"
    source_frames = int(video["nb_frames"])
    require(source_frames > 0, "Empty video")
    fps = worker.FPS
    video_frames = math.ceil(source_frames * fps / 24)
    audio_frames = math.ceil(len(samples) * fps / 24000)
    count = max(audio_frames, video_frames)
    extra = count - video_frames

    cut, track = work / "cuts/1.mp4", work / "audio/1"
    cut.parent.mkdir()
    track.parent.mkdir()
    shutil.copyfile(args.wav, track)
    if extra or source_frames * fps % 24:
        # The Worker trims each source to its manifest cut. Supply enough frames
        # first, using a lossless intermediate to hold the final frame under speech.
        worker.execute(args.ffmpeg, [
            "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
            "-enable_drefs", "0", "-i", str(args.video), "-map", "0:v:0", "-an",
            "-vf", f"fps={fps}:round=up,tpad=stop_mode=clone:stop={extra}",
            "-frames:v", str(count), "-c:v", "libx264", "-threads", "1", "-preset", "veryfast",
            "-crf", "0", "-pix_fmt", "yuv420p", "-video_track_timescale", "48000", "cuts/1.mp4"
        ], work)
    else:
        shutil.copyfile(args.video, cut)
    data = {
        "schemaVersion": 1, "id": "dumbrunner-demo", "episodeId": "episode", "episodeRevision": 1,
        "title": "DumbRunner", "description": "", "aspectRatio": aspect, "fps": fps,
        "frameCount": count, "burnSubtitles": False,
        "cuts": [{"file": "cuts/1.mp4", "shotId": "shot", "takeId": "take", "startFrame": 0,
                  "endFrame": count, "caption": "", "source": "original",
                  "bytes": cut.stat().st_size, "sha256": worker.sha256_file(cut)}],
        "tracks": [{"file": "audio/1", "assetId": "speech", "startFrame": 0, "frameCount": audio_frames,
                    "gainPercent": 100, "fadeInFrames": 0, "fadeOutFrames": 0,
                    "bytes": track.stat().st_size, "sha256": worker.sha256_file(track)}],
    }
    worker.validate_manifest(data)
    worker.assemble(data, work, args.ffmpeg, args.ffprobe)
    return {"input_frames": source_frames, "frames": count, "extended_frames": extra,
            "fps": fps, "wav_samples": len(samples), "aspect": aspect}


def verify(worker, args, work, samples, report):
    fps, count = report["fps"], report["frames"]
    streams = json.loads(worker.execute(args.ffprobe, [
        "-v", "error", "-show_streams", "-of", "json", "video.mp4"
    ], work))["streams"]
    require(len(streams) == 2 and all(abs(float(s["duration"]) - count / fps) <= 1 / fps
                                      for s in streams), "Unexpected track duration")
    frames = json.loads(worker.execute(args.ffprobe, [
        "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
        "-of", "json", "video.mp4"
    ], work))["frames"]
    require(len(frames) == count and all(abs(float(f["pts_time"]) - i / fps) < 1e-5
                                         for i, f in enumerate(frames)), "Unexpected frame timing")
    decode = ["-nostdin", "-v", "error", "-threads", "2", "-i", "video.mp4"]
    if report["extended_frames"]:
        start = count - report["extended_frames"] - 1
        tail = worker.execute(args.ffmpeg, [
            *decode, "-an", "-vf", f"trim=start_frame={start},scale=32:32,format=gray",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-"
        ], work)
        require(len(tail) == 1024 * (count - start), "Missing held frames")
        reference = tail[:1024]
        error = max(sum(abs(a - b) for a, b in zip(reference, tail[i:i + 1024])) / 1024
                    for i in range(1024, len(tail), 1024))
        require(error < 3, "Final video frame was not held through the end of speech")
        report["hold_max_mean_error"] = round(error, 4)
    decoded = array("h", worker.execute(args.ffmpeg, [
        *decode, "-vn", "-ac", "1", "-ar", "24000", "-f", "s16le", "-"
    ], work))
    require(len(decoded) >= len(samples), "Audio ended early")
    del decoded[len(samples):]
    norm = math.sqrt(sum(x * x for x in samples) * sum(y * y for y in decoded))
    similarity = sum(x * y for x, y in zip(samples, decoded)) / norm if norm else 0
    require(similarity > 0.90, f"Speech missing or misaligned ({similarity:.4f})")
    report.update(speech_similarity=round(similarity, 5), sha256=worker.sha256_file(work / "video.mp4"))


def analyze(args, report):
    root = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output([str(args.exe), "analyze", "--config", "configs/multimodal.json",
                                   "--input", str(args.out), "--task", "summary"], cwd=root, timeout=1860)
    result = json.loads(raw)
    duration = result["duration_ms"]
    require(result["speech"] and result["frames"], "Analysis needs both speech and frames")
    require(abs(duration - report["frames"] * 1000 / report["fps"]) < 50
            and all(0 <= s["start_ms"] < s["end_ms"] <= duration for s in result["speech"])
            and all(0 <= f["pts_ms"] < duration for f in result["frames"]), "Invalid analysis timing")
    report.update(duration_ms=duration, speech=result["speech"], frames_analyzed=result["frames"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "wav", "video", "ffmpeg", "ffprobe", "out", "exe"):
        parser.add_argument("--" + name, type=Path, required=name != "exe")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if value:
            setattr(args, name, value.resolve(strict=name != "out"))
    require(args.out.suffix.lower() == ".mp4" and not args.out.exists(), "Use a new .mp4 output path")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.worker))
    from ssulvideo_worker import compose

    args.out.parent.mkdir(parents=True, exist_ok=True)
    samples = read_wav(args.wav)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        work = Path(directory)
        report = prepare(compose, args, work, samples)
        verify(compose, args, work, samples, report)
        (work / "video.mp4").rename(args.out)
    if args.exe:
        analyze(args, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
