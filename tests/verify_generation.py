"""Generation contract tests. --fixture is the special test binary, never a production runner."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
import wave
from verify_http import local_server, ROOT

JOBS = "/dr/v1/generations"
VIDEOS = "/v1/videos"
SPEECH = "/v1/audio/speech"
IMAGES = "/v1/images/generations"
TEXT = "비가 그쳤어요. 이제 출발합니다."
speech = dict(model="tts-ko", input=TEXT, language="ko", voice="Sohee", instructions="차분하게 읽어 주세요.")
image = dict(model="sd15-dev", prompt="Yellow train at a station", size="512x512", seed=42)
video = dict(model="skyreels-i2v", prompt="The train starts moving.", size="960x544", duration_ms=250, seed=42)


def post_file(client, path, png, fields, status=202):
    boundary = "DumbRunner_test_3"
    data = bytearray()
    for key, val in fields.items():
        data += (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{val}\r\n').encode()
    data += (f'--{boundary}\r\nContent-Disposition: form-data; name="input_reference"; filename="scene.png"'
             '\r\nContent-Type: image/png\r\n\r\n').encode() + png + f'\r\n--{boundary}--\r\n'.encode()
    return client.request("POST", path, status, bytes(data), {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def binary(client, path, mime, body=None):
    data = json.dumps(body).encode() if body else None
    req = Request(f"http://127.0.0.1:{client.port}" + path, data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as res:
        assert res.headers.get_content_type() == mime
        result = res.read()
        assert len(result) == int(res.headers["Content-Length"])
        return result


def fixture_config(root):
    cfg = json.loads((ROOT/"configs/generation.json").read_text())
    result = dict(generators=cfg["generators"], max_waiting=1, result_ttl_seconds=3)
    for role, entry in result["generators"].items():
        manifest = json.loads((ROOT/"configs"/entry["manifest"]).read_text())
        content = role.encode()
        (root/role).write_bytes(content)
        manifest["files"] = [{"path": role, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}]
        (root/(role+".json")).write_text(json.dumps(manifest))
        entry.update(path=".", manifest=role+".json", backend="cpu", timeout_seconds=10)
        entry["manifest_sha256"] = hashlib.sha256((root/entry["manifest"]).read_bytes()).hexdigest()
    config = root/"test.json"
    config.write_text(json.dumps(result))
    return config


def exercise(exe, root):
    config = fixture_config(root)

    def cli(cmd, output, args, fail=False, overwrite=False):
        options = [s for k, v in args.items() for s in ("--"+k.replace("_", "-"), str(v))]
        if overwrite:
            options.append("--overwrite")
        run = subprocess.run([exe, cmd, "--config", config, "--output", root/output, *options],
                             capture_output=True, timeout=90)
        assert (run.returncode != 0) == fail, run.stderr
        if not fail:
            meta = json.loads(run.stdout)
            data = (root/output).read_bytes()
            assert len(data) == meta["bytes"] and hashlib.sha256(data).hexdigest() == meta["sha256"]
            return data

    wav = cli("speak", "한글.wav", speech)
    with wave.open(io.BytesIO(wav), "rb") as audio:
        assert audio.getparams()[:4] == (1, 2, 24000, 24000)
    cli("speak", "한글.wav", speech, fail=True)
    assert cli("speak", "한글.wav", speech, overwrite=True) == wav
    png = cli("image", "scene.png", image)
    assert png.startswith(b"\x89PNG")
    cli("video", "shot.mp4", dict(video, image_prompt="station", first_output=root/"start.png"))
    assert (root/"start.png").is_file()
    cli("video", "scene.png", dict(video, image=root/"scene.png"), fail=True, overwrite=True)
    assert (root/"scene.png").read_bytes() == png
    cli("video", "repeat.png", dict(video, image_prompt="station", first_output=root/"repeat.png"), fail=True)
    assert not (root/"repeat.png").exists()
    with local_server(exe, config, scratch=root) as c:
        models = c.request("GET", "/v1/models")["data"]
        assert len(models) == 3 and all(m["files_present"] and not m["execution_verified"] for m in models)
        spaces = "\x1c\x1f\v\f\u0085\u00a0\u1680\u2000\u200a\u2028\u2029\u202f\u205f\u3000"
        for path, body, status in [
            (SPEECH, dict(speech, voice="unknown"), 422),
            (SPEECH, dict(speech, language="en"), 422),
            (SPEECH, dict(speech, input=" \n "), 400),
            (SPEECH, dict(speech, input=spaces), 400),
            (SPEECH, dict(speech, model="bad"), 404),
            (IMAGES, dict(image, prompt=spaces), 400),
            (IMAGES, dict(image, seed=-1), 400),
            (IMAGES, dict(image, n=2), 422),
            (IMAGES, dict(image, size="10000x10000"), 422),
            (IMAGES, dict(image, checkpoint="x"), 400),
            (JOBS, dict(image, kind="image", timeout_ms=0), 400),
            (JOBS, dict(video, kind="video", input_reference="http://example.org"), 400),
        ]:
            c.request("POST", path, status, body)
        c.request("POST", SPEECH, 400, b'{"model":"x","model":"y"}', {"Content-Type": "application/json"})
        post_file(c, VIDEOS, b"Not an image", video, 415)
        post_file(c, VIDEOS, png, dict(video, prompt=spaces), 400)
        # The limit is applied after Python-style stripping and counts a non-BMP
        # character once. U+200B is not stripped, even at the start of a prompt.
        boundary = spaces + "\u200b" + "기" * 7998 + "🚆" + spaces
        post_file(c, VIDEOS, png, dict(video, prompt=boundary.rstrip() + "x" + spaces), 413)
        post_file(c, VIDEOS, png, dict(video, duration_ms=4001), 400)
        post_file(c, VIDEOS, png, dict(video, output_format="rgb24"), 400)
        expired = c.request("POST", JOBS, 202, dict(image, kind="image", prompt="slow", timeout_ms=750))
        error = c.poll(JOBS+"/"+expired["id"], "failed")["error"]
        assert error["status"] == 504 and error["retryable"]
        assert binary(c, SPEECH, "audio/wav", speech) == wav
        assert base64.b64decode(c.request("POST", IMAGES, body=image)["data"][0]["b64_json"]) == png

        def submit(kind, body):
            return JOBS + "/" + c.request("POST", JOBS, 202, dict(body, kind=kind))["id"]

        for kind, fields, data, mime in [("speech", speech, wav, "audio/wav"), ("image", image, png, "image/png")]:
            job = submit(kind, fields)
            result = c.poll(job, "succeeded")["result"]
            assert binary(c, job+"/content", mime) == data
            assert result["sha256"] == hashlib.sha256(data).hexdigest()
            c.request("GET", job.replace(JOBS, VIDEOS), 404)
            c.request("GET", job.replace(JOBS, "/dr/v1/analyses"), 404)
            assert c.request("DELETE", job)["deleted"]
            c.request("GET", job, 404)
        for raw in [False, True]:
            base = JOBS if raw else VIDEOS
            fields = dict(video, prompt=boundary, kind="video", output_format="rgb24", timeout_ms=9000) if raw else video
            job = post_file(c, base, png, fields)["id"]
            result = c.poll(VIDEOS+"/"+job, "succeeded")["result"]
            data = binary(c, JOBS+"/"+job+"/content", "application/octet-stream" if raw else "video/mp4")
            assert result["frames"] == 6 and result["inference_frames"] == 9
            assert result["duration_ms"] == fields["duration_ms"]
            assert result["input_sha256"] == hashlib.sha256(png).hexdigest()
            assert result["prompt_sha256"] == hashlib.sha256(fields["prompt"].strip().encode()).hexdigest()
            assert len(data) == result["bytes"] and hashlib.sha256(data).hexdigest() == result["sha256"]
            if raw:
                assert len(data) == 960*544*3*6 and data[0] != data[-1]
            else:
                assert data[4:8] == b"ftyp"
            c.request("DELETE", VIDEOS+"/"+job)

        slow = submit("image", dict(image, prompt="slow"))
        c.poll(slow, "running")
        c.request("GET", slow+"/content", 409)
        queued = submit("speech", speech)
        c.request("POST", JOBS, 429, dict(image, kind="image"))
        for job in [queued, slow]:
            c.request("DELETE", job, 202)
            error = c.poll(job, "cancelled")["error"]
            assert error["status"] == 409 and error["stage"] and not error["retryable"]
        (root/"tts").write_bytes(b"bad")
        failed = submit("speech", speech)
        assert c.poll(failed, "failed")["error"]["code"] == "hash_mismatch"
        (root/"tts").write_bytes(b"tts")
        for _ in range(20):
            job = submit("speech", speech)
            c.poll(job, "succeeded")
            c.request("DELETE", job)
        job = submit("speech", speech)
        c.poll(job, "succeeded")
        time.sleep(3.1)
        c.request("GET", job, 404)
        assert not list(root.rglob("*.partial"))
        assert binary(c, SPEECH, "audio/wav", speech) == wav
    # An altered profile disables only the affected generator.
    with (root/"image.json").open("ab") as out:
        out.write(b" ")
    with local_server(exe, config, scratch=root) as c:
        models = {m["id"]: m for m in c.request("GET", "/v1/models")["data"]}
        assert models["sd15-dev"]["reason"] == "invalid_manifest"
        c.request("POST", IMAGES, 503, image)
        assert binary(c, SPEECH, "audio/wav", speech) == wav
    print("Generation CLI, HTTP, queue, expiry and file integrity passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dr-generation-") as folder:
        exercise(args.fixture.resolve(), Path(folder))
