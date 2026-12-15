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
from unittest.mock import patch
import wave
from verify_http import CHAT, PROMPT, local_server, ROOT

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
    (root/"manifests").mkdir()
    for role, entry in result["generators"].items():
        manifest = json.loads((ROOT/"configs"/entry["manifest"]).read_text())
        content = role.encode()
        (root/role).write_bytes(content)
        manifest["files"] = [{"path": role, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}]
        entry.update(path=".", manifest="manifests/"+role+".json", backend="cpu", timeout_seconds=10)
        (root/entry["manifest"]).write_text(json.dumps(manifest))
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
    with patch.dict(os.environ, DR_PROFILE="1", DR_SKY_VERIFY_CACHE="1",
                    DR_SKY_VERIFY_TTL_SECONDS="3600", DR_SKY_PATH="resident",
                    DR_SKY_KEY_TILE="4097", DR_SKY_KV_BLOCKS="3",
                    DR_SKY_CACHE_MIB="17"), local_server(exe, config, scratch=root) as c:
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
        def submit(kind, body):
            return JOBS + "/" + c.request("POST", JOBS, 202, dict(body, kind=kind))["id"]

        def successful(kind, fields, data, mime, warm):
            job = submit(kind, fields)
            result = c.poll(job, "succeeded")["result"]
            metrics = result["metrics"]
            lease = metrics["verification"]
            assert lease["enabled"] and lease["reusable"] and lease["hit"] == warm, lease
            assert lease["identity_pinned"] and lease["idle_ttl_seconds"] == 3600
            assert lease["file_count"] == 2 and (lease["read_bytes"] == 0) == warm
            assert lease["read_ms"] >= 0 and lease["hash_ms"] >= 0
            assert metrics["profiling"] and not metrics["timer_errors"]
            assert metrics["profile_mode"] == "stage_summary"
            assert metrics["gpu_live_bytes"] == 0 and metrics["gpu_allocations"] == metrics["gpu_frees"]
            assert metrics["profile"][-1]["stage"] == kind and metrics["profile"][-1]["wall_ms"] >= 0
            assert metrics["queue_ms"] >= 0 and metrics["output_verify_ms"] >= 0
            assert set(metrics["copies"]) == {"weight", "bias", "activation", "condition_kv", "result"}
            assert fields.get("prompt", fields.get("input")) not in json.dumps(metrics, ensure_ascii=False)
            assert binary(c, job+"/content", mime) == data
            assert result["sha256"] == hashlib.sha256(data).hexdigest()
            return job

        (root/"tts").write_bytes(b"bad")
        failed = submit("speech", speech)
        assert c.poll(failed, "failed")["error"]["code"] == "hash_mismatch"
        (root/"tts").write_bytes(b"tts")
        for kind, fields, data, mime in [("speech", speech, wav, "audio/wav"), ("image", image, png, "image/png")]:
            job = successful(kind, fields, data, mime, False)
            c.request("GET", job.replace(JOBS, VIDEOS), 404)
            c.request("GET", job.replace(JOBS, "/dr/v1/analyses"), 404)
            assert c.request("DELETE", job)["deleted"]
            c.request("GET", job, 404)
            role = "tts" if kind == "speech" else kind
            # The exact component and manifest stay pinned between requests.
            for path in [root/role, root/"manifests"/(role+".json")]:
                try:
                    with path.open("r+b"):
                        raise AssertionError("cached file admitted a writer")
                except PermissionError:
                    pass
            try:
                (root/"manifests").rename(root/"renamed-manifests")
                raise AssertionError("cached manifest directory was renamed")
            except PermissionError:
                pass
            c.request("DELETE", successful(kind, fields, data, mime, True))
        assert binary(c, SPEECH, "audio/wav", speech) == wav
        assert base64.b64decode(c.request("POST", IMAGES, body=image)["data"][0]["b64_json"]) == png
        c.request("DELETE", successful("speech", speech, wav, "audio/wav", True))
        for raw in [False, True]:
            base = JOBS if raw else VIDEOS
            fields = dict(video, prompt=boundary, kind="video", output_format="rgb24", timeout_ms=9000) if raw else video
            job = post_file(c, base, png, fields)["id"]
            result = c.poll(VIDEOS+"/"+job, "succeeded")["result"]
            data = binary(c, JOBS+"/"+job+"/content", "application/octet-stream" if raw else "video/mp4")
            assert result["frames"] == 6 and result["inference_frames"] == 9
            assert result["metrics"]["verification"]["hit"] == raw
            encoding = next(s for s in result["metrics"]["profile"] if s["stage"] == "encoding")
            assert encoding["count"] == 7 and "block" not in encoding
            assert len(json.dumps(result).encode()) < 1_000_000
            plan = result["plan"]
            stages = plan["stages"]
            assert plan["tokens"] == 6120
            assert plan["estimated_ram_bytes"] == plan["mapped_window_bytes"] + max(
                stage["ram_bytes"] for stage in stages.values())
            di = stages["diffusion"]
            d, tokens, keys, mib = 1536, 6120, 4097, 1 << 20
            q = 64*mib//(4*12*keys)
            assert di["key_tile"] == keys and di["query_tile"] == q
            assert di["components"]["qkv_bytes"] == 3*tokens*d*4
            assert di["components"]["condition_cache_bytes"] == 3*1281*2*d*4
            assert di["gpu_matrix_cap_bytes"] == 17*mib
            slots = [tokens*d]*5 + [6*d, 128*tokens, 30*(18*d+8960), 1024*8960]
            slots += [d*8960]*2 + [512*d]*4 + [257*d, 3*1281*2*d, q*12*keys, q*d, q*4*12, 1]
            arena = sum((words+63)//64*256 for words in slots)
            assert di["gpu_arena_bytes"] == arena and di["gpu_workspace_bytes"] == arena+112*mib
            assert stages["vae_decode"]["history_bytes"] > 0
            assert result["duration_ms"] == fields["duration_ms"]
            assert result["input_sha256"] == hashlib.sha256(png).hexdigest()
            assert result["prompt_sha256"] == hashlib.sha256(fields["prompt"].strip().encode()).hexdigest()
            assert len(data) == result["bytes"] and hashlib.sha256(data).hexdigest() == result["sha256"]
            if raw:
                assert len(data) == 960*544*3*6 and data[0] != data[-1]
            else:
                assert data[4:8] == b"ftyp"
            c.request("DELETE", VIDEOS+"/"+job)

        pipelines = "/dr/v1/pipelines"
        first = dict(id="still", kind="image", fields=image)
        last = dict(id="clip", kind="video", file="still", fields=video)
        for bad in ([last, first], [first, first], [first, dict(last, file="/etc/file")],
                    [first, dict(last, fields=dict(video, prompt={"$from": "still"}))]):
            c.request("POST", pipelines, 400, dict(steps=bad))
        for uploaded in (False, True):
            if uploaded:
                body = dict(steps=[dict(last, file="$upload")])
                ticket = c.upload(pipelines, png, {"pipeline": json.dumps(body)})
            else:
                ticket = c.request("POST", pipelines, 202, dict(steps=[first, last]))
            path = pipelines + "/" + ticket["id"]
            response = c.poll(path, "succeeded")
            assert response["step"] == (1 if uploaded else 2)
            assert response["result"]["input_sha256"] == hashlib.sha256(png).hexdigest()
            assert binary(c, path+"/content", "video/mp4")[4:8] == b"ftyp"
            c.request("GET", JOBS+"/"+ticket["id"], 404)
            c.request("DELETE", path)
            c.request("GET", path, 404)

        # The pipeline owns only its own intermediate artifacts. A failed
        # second stage must not expose the first result through /content.
        failed = c.request("POST", pipelines, 202, dict(steps=[
            first, dict(last, fields=dict(video, model="missing"))]))
        path = pipelines+"/"+failed["id"]
        error = c.poll(path, "failed")
        assert error["step"] == 2 and error["error"]["code"] == "model_not_found"
        c.request("GET", path+"/content", 409)
        c.request("DELETE", path)

        def ready():
            return {m["kind"] for m in c.request("GET", "/v1/models")["data"]
                    if m["ready"] and m["sha256_verified"] and m["execution_verified"]}

        assert ready() == {"speech", "image", "video"}
        # This fixture has no text model. Exercise the chat dispatch/cleanup
        # path without installing weights, including its unknown-alias error.
        c.request("POST", "/v1/chat/completions", 404,
                  dict(model="unknown", messages=[dict(role="user", content="ping")]))
        assert ready() == {"speech", "image", "video"}
        c.request("DELETE", successful("speech", speech, wav, "audio/wav", True))
        slow = submit("image", dict(image, prompt="slow"))
        # Cancel inside inference, after the cached model has been acquired.
        while (state := c.poll(slow, "running"))["stage"] != "diffusion":
            time.sleep(0.01)
        assert state["total"] == 4 and 0 <= state["completed"] < state["total"]
        c.request("GET", slow+"/content", 409)
        queued = submit("speech", speech)
        c.request("POST", JOBS, 429, dict(image, kind="image"))
        for job in [queued, slow]:
            c.request("DELETE", job, 202)
            error = c.poll(job, "cancelled")["error"]
            assert error["status"] == 409 and error["stage"] and not error["retryable"]
        assert ready() == {"speech", "video"}
        # Failure releases only the failed generator. A same-length replacement
        # with the same timestamp must still fail authentication.
        original = (root/"image").stat()
        replacement = root/"alternate"
        replacement.write_bytes(b"wrong")
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(root/"image")
        tampered = submit("image", image)
        assert c.poll(tampered, "failed")["error"]["code"] == "hash_mismatch"
        assert ready() == {"speech", "video"}
        (root/"image").write_bytes(b"image")
        c.request("DELETE", successful("image", image, png, "image/png", False))
        assert ready() == {"speech", "image", "video"}
        for _ in range(20):
            job = submit("speech", speech)
            metrics = c.poll(job, "succeeded")["result"]["metrics"]
            assert metrics["verification"]["hit"]
            assert metrics["gpu_live_bytes"] == 0 and not metrics["cache_used_bytes"]
            c.request("DELETE", job)
        job = submit("speech", speech)
        c.poll(job, "succeeded")
        time.sleep(3.1)
        c.request("GET", job, 404)
        assert not list(root.rglob("*.partial"))
        assert binary(c, SPEECH, "audio/wav", speech) == wav
    with patch.dict(os.environ, DR_SKY_VERIFY_CACHE="1",
                    DR_SKY_VERIFY_TTL_SECONDS="1"), local_server(exe, config, scratch=root) as c:
        assert not ready()
        first = c.poll(submit("speech", speech), "succeeded")["result"]
        assert not first["metrics"]["verification"]["hit"] and ready() == {"speech"}
        # The idle timer must drop the writer lock even with no client polling.
        deadline = time.monotonic() + 10
        while True:
            try:
                (root/"tts").write_bytes(b"tts")
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        assert not ready()
        second = c.poll(submit("speech", speech), "succeeded")["result"]
        assert not second["metrics"]["verification"]["hit"]
    # Always re-hash while preserving authenticated Worker readiness.
    with patch.dict(os.environ, DR_PROFILE="0", DR_SKY_VERIFY_CACHE="0",
                    DR_SKY_VERIFY_TTL_SECONDS="3600"), local_server(exe, config, scratch=root) as c:
        assert not ready()
        for _ in range(2):
            job = submit("speech", speech)
            metrics = c.poll(job, "succeeded")["result"]["metrics"]
            assert not metrics["profile"] and not metrics["profiling"]
            lease = metrics["verification"]
            assert not lease["enabled"] and not lease["hit"] and lease["read_bytes"] > 0
            assert not lease["reusable"] and lease["identity_pinned"] and ready() == {"speech"}
            c.request("DELETE", job)
    # TTL zero restores post-request replacement without advertising an
    # unprovable identity, even if reuse was requested.
    with patch.dict(os.environ, DR_SKY_VERIFY_CACHE="1",
                    DR_SKY_VERIFY_TTL_SECONDS="0"), local_server(exe, config, scratch=root) as c:
        for _ in range(2):
            job = submit("speech", speech)
            metrics = c.poll(job, "succeeded")["result"]["metrics"]
            lease = metrics["verification"]
            assert not lease["identity_pinned"] and not lease["hit"] and lease["read_bytes"] > 0
            models = {m["kind"]: m for m in c.request("GET", "/v1/models")["data"]}
            assert not ready() and models["speech"]["reason"] == "verification_not_pinned"
            c.request("DELETE", job)
            (root/"tts").write_bytes(b"tts")
        # The registration itself has not changed. Changes on disk still force
        # revalidation against the original trusted manifest digest.
        manifest = root/"manifests"/"tts.json"
        original = manifest.read_bytes()
        manifest.write_bytes(original+b" ")
        bad_manifest = submit("speech", speech)
        assert c.poll(bad_manifest, "failed")["error"]["code"] == "hash_mismatch"
        manifest.write_bytes(original)
        assert binary(c, SPEECH, "audio/wav", speech) == wav
    # An altered profile disables only the affected generator.
    with (root/"manifests"/"image.json").open("ab") as out:
        out.write(b" ")
    with local_server(exe, config, scratch=root) as c:
        models = {m["id"]: m for m in c.request("GET", "/v1/models")["data"]}
        assert models["sd15-dev"]["reason"] == "invalid_manifest"
        c.request("POST", IMAGES, 503, image)
        assert binary(c, SPEECH, "audio/wav", speech) == wav
    print("Generation CLI, HTTP, queue, expiry and file integrity passed")


def exercise_gpu(exe, root):
    """Small CUDA projections in the fixture, real small-model HTTP chat."""
    config = fixture_config(root)
    cfg = json.loads(config.read_text())
    model = json.loads((ROOT/"configs/generation.json").read_text())["text"]
    model["path"] = str((ROOT/"configs"/model["path"]).resolve())
    cfg.update(text=model, result_ttl_seconds=60)
    cfg["generators"]["tts"].update(backend="cuda", timeout_seconds=60)
    config.write_text(json.dumps(cfg))
    scratch = root/"scratch"
    scratch.mkdir()
    with local_server(exe, config, scratch=scratch) as c:
        def chat():
            return c.request("POST", CHAT, body={"model": model["id"], "temperature": 0, "max_tokens": 3,
                                                 "messages": [{"role": "user", "content": PROMPT}]})["dr_ids"]

        tokens = chat()
        assert tokens
        # The running server keeps a spool directory and its owner.lock.
        initial = set(scratch.rglob("*"))
        peak, free, audio = [], [], {}
        # An extra A after the 20 alternating inputs checks the next generation.
        for value in "AB"*10 + "A":
            path = JOBS + "/" + c.request("POST", JOBS, 202, dict(speech, kind="speech", input=value))["id"]
            result = c.poll(path, "succeeded")["result"]
            m = result["metrics"]
            assert m["gpu_linear"] == 1 and m["cpu_linear"] == 0
            assert m["gpu_allocations"] == m["gpu_frees"] > 0
            assert m["gpu_allocated_bytes"] == m["gpu_freed_bytes"] > 0
            assert not m["gpu_live_bytes"] and not m["cache_used_bytes"]
            peak.append(m["peak_gpu_allocated_bytes"])
            free.append(result["plan"]["available_gpu_bytes"])
            data = binary(c, path+"/content", "audio/wav")
            assert hashlib.sha256(data).hexdigest() == result["sha256"]
            assert audio.setdefault(value, data) == data
            c.request("DELETE", path)
            assert set(scratch.rglob("*")) == initial, "temporary output retained"
        assert audio["A"] != audio["B"] and len(set(peak)) == 1
        assert chat() == tokens
        assert set(scratch.rglob("*")) == initial
    print(f"21 CUDA fixture requests, peak {peak[0]} B, device free {min(free)}..{max(free)} B, chat recovered")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--gpu-chat", action="store_true",
                        help="instead exercise CUDA stability with the configured small chat model")
    args = parser.parse_args()
    exe = args.fixture.resolve()
    # Exercise the positive identity-lease path on the local build volume.
    # Isolated Windows accounts may lack directory access above %TEMP%.
    with tempfile.TemporaryDirectory(prefix="dr-generation-", dir=exe.parent) as folder:
        (exercise_gpu if args.gpu_chat else exercise)(exe, Path(folder))
