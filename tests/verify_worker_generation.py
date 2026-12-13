"""Exercise patched radio paths with local DumbRunner only. No pairing, leases or uploads."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
import sys
import tempfile
import wave
from unittest.mock import patch

from PIL import Image
from verify_generation import fixture_config, speech
from verify_http import local_server, ROOT


def check(exe, worker, font, real, root):
    sys.path.insert(0, str(worker))
    from ssulvideo_worker import dr_client, radio_worker, radio_artwork
    cfg = ROOT / "configs/generation.json" if real else fixture_config(root)
    with local_server(exe, cfg) as client, patch.dict(os.environ, {
        "DR_GENERATION_URL": f"http://127.0.0.1:{client.port}", "DR_SPEECH_PROVIDER": "dumbrunner",
        "DR_IMAGE_PROVIDER": "dumbrunner", "RADIO_KOREAN_FONT": str(font), "RADIO_WORKER_ENABLED": "1"
    }):
        slot = {"id": "GPU-00000000-0000-0000-0000-000000000000"}
        assert "speech" not in radio_worker.capabilities(slot)
        source = dict(text=speech["input"], instruction=speech["instructions"], intensity=2, emotion="차분함",
                      voice={"speaker": "Sohee", "modelRevision": dr_client.MODELS["speech"][1],
                             "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "manner": ""})
        job = {"kind": "speech", "input": source}

        def produce():
            return radio_worker.produce(None, "", {}, job, slot["id"], root, "ffmpeg", lambda: False)[0]["audio"]

        audio = produce()
        with wave.open(str(audio)) as f:
            assert f.getparams()[:3] == (1, 2, 24000) and f.getnframes()
        digest = sha256(audio.read_bytes()).hexdigest()
        assert "speech" in radio_worker.capabilities(slot)
        with patch.object(dr_client, "_submit", side_effect=AssertionError("duplicate submit")):
            with patch.dict(os.environ, {"DR_SPEECH_PROVIDER": "python"}):
                assert sha256(produce().read_bytes()).hexdigest() == digest
        if real:
            print("Native Qwen3-TTS, validated Worker WAV and resume passed")
            return
        # Generate an RGB fixture with the native PNG writer, then run the
        # actual Korean layout / cover and thumbnail pipeline.
        cover = root/"cover.png"
        Image.new("RGB", (210, 320), "#4235af").save(cover)
        source = dict(novelTitle="작은 역", title="비가 그쳤어요", seed=42)
        for i in range(10):
            scene = root/f"title-{i}"
            scene.mkdir()
            result = radio_artwork.title_files({**source, "seed": i}, cover, scene, lambda: False)
            with Image.open(result["image"]) as frame, Image.open(result["thumbnail"]) as thumb:
                assert frame.size == (1920, 1080) and thumb.size == (1280, 720)
                assert frame.format == "PNG" and thumb.format == "JPEG"
            assert json.loads((scene/"background.png.dr.json").read_text())["provider"] == "dumbrunner"
            assert not (scene/"background.id").exists()
        assert "title" in radio_worker.capabilities(slot)
        print("Worker audio validation, resume and ten cover/thumbnail composites passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True, help="Patched workers/video/src directory")
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/malgun.ttf"))
    parser.add_argument("--real-speech", action="store_true", help="Use real model weights and normal runner")
    args = parser.parse_args()
    # The fixture checkpoint needs lockable ancestors, as in verify_generation.
    with tempfile.TemporaryDirectory(prefix="dr-worker-", dir=args.exe.resolve().parent) as temp:
        check(args.exe.resolve(), args.worker.resolve(), args.font, args.real_speech, Path(temp))
