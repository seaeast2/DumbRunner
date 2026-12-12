"""Loopback-only DumbRunner provider. No remote job or upload API calls here."""
from contextlib import suppress
import hashlib
from http.client import HTTPException, IncompleteRead
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4
import wave

from .radio_direction import local_origin
from .transport import NoRedirects, RequestFailed

MODELS = {
    "speech": ("tts-ko", "0c0e3051f131929182e2c023b9537f8b1c68adfe", "BF16/FP32"),
    "image": ("sd15-dev", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14", "fp32"),
    "video": ("skyreels-i2v", "2ebddae5eaa54f0902c00656b5f705d9aa8c47f4", "fp32"),
}
JOBS = "/dr/v1/generations"
LIMIT = {"speech": 128 * 1024**2, "image": 12_000_000, "video": 960 * 544 * 3 * 96}


class UnconfirmedSubmission(RequestFailed):
    """The POST might have succeeded. Stop before resubmitting or dropping its journal."""
    def __str__(self):
        return "Unconfirmed DumbRunner submission. Inspect the original attempt before retrying."


class WorkerStop:
    """Keep the Worker's regular stop check, with a separate shutdown signal."""
    def __init__(self, should_stop, shutdown):
        self.should_stop = should_stop
        self.shutdown = shutdown

    def __call__(self):
        return self.should_stop()


class _Paused(InterruptedError):
    pass


class _Deadline(TimeoutError):
    pass


def enabled(kind):
    return os.getenv("DR_" + kind.upper() + "_PROVIDER") == "dumbrunner"


def _open(path, method="GET", body=None, mime="application/json", timeout=15):
    origin = local_origin(os.getenv("DR_GENERATION_URL", "http://127.0.0.1:1234"))
    req = Request(origin + path, body, {"Content-Type": mime}, method=method)
    return build_opener(ProxyHandler({}), NoRedirects()).open(req, timeout=timeout)


def _json(*args, **kwargs):
    with _open(*args, **kwargs) as response:
        raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise ValueError("Invalid generation response size")
        if len(raw) < int(response.headers.get("Content-Length", 0)):
            raise IncompleteRead(raw)
        return json.loads(raw)


def ready(kind):
    alias, revision, precision = MODELS[kind]
    try:
        models = _json("/v1/models", timeout=3)["data"]
        return any(m.get("id") == alias and m.get("kind") == kind and m.get("ready")
                   and m.get("execution_verified") and m.get("revision") == revision
                   and m.get("precision") == precision
                   and (kind != "speech" or "Sohee" in m.get("speakers", []))
                   and (kind != "image" or "1024x576" in m.get("sizes", []))
                   and (kind != "video" or set(m.get("sizes", [])) == {"960x544", "544x960", "544x544"})
                   for m in models)
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return False


def _submit(data, png):
    if png is None:
        return _json(JOBS, "POST", json.dumps(data).encode())
    boundary = uuid4().hex
    body = bytearray()
    for key, value in data.items():
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode()
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="input_reference"; filename="start.png"'
             '\r\nContent-Type: image/png\r\n\r\n').encode()
    body += png
    body += f"\r\n--{boundary}--\r\n".encode()
    return _json(JOBS, "POST", bytes(body), f"multipart/form-data; boundary={boundary}")


def _verify(path, kind, meta, data):
    alias, revision, precision = MODELS[kind]
    if (meta["model"], meta["revision"], meta["precision"], meta["kind"]) != (alias, revision, precision, kind):
        raise ValueError("Generation profile mismatch")
    if not 0 < path.stat().st_size == meta["bytes"] <= LIMIT[kind]:
        raise ValueError("Invalid result length")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("Generation digest mismatch")
    if meta["seed"] != data.get("seed", 42):
        raise ValueError("Unexpected generation seed")
    if kind == "speech":
        with wave.open(str(path), "rb") as audio:
            if (meta["format"] != "wav" or audio.getparams()[:4] != (1, 2, 24000, meta["samples"])
                    or not audio.getnframes() or meta["bytes"] != 44 + 2 * audio.getnframes()):
                raise ValueError("Expected mono 24 kHz PCM16")
    elif kind == "image":
        from PIL import Image
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (1024, 576) or image.mode != "RGB":
                raise ValueError("Invalid title background")
            image.verify()
    else:
        w, h = map(int, data["size"].split("x"))
        frames = round(24 * data["duration_ms"] / 1000)
        if (meta["format"] != "rgb24" or (meta["width"], meta["height"], meta["frames"], meta["fps"]) !=
                (w, h, frames, 24) or meta["bytes"] != w*h*3*frames):
            raise ValueError("Invalid RGB24 frame bundle")


def run(kind, fields, destination, should_stop, *, png=None, seconds=900, progress=None):
    """Retry a known job by ID. Never duplicate a pending submission after a network timeout."""
    deadline = time.monotonic() + seconds
    destination = Path(destination)
    journal = destination.with_suffix(destination.suffix + ".dr.json")
    data = {**fields, "model": MODELS[kind][0], "kind": kind}
    if kind == "video":
        data["output_format"] = "rgb24"
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
    digest.update(png or b"")
    key = digest.hexdigest()
    state = json.loads(journal.read_text()) if journal.exists() else None

    def save():
        tmp = journal.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(journal)

    def check():
        if should_stop():
            if isinstance(should_stop, WorkerStop) and should_stop.shutdown and should_stop.shutdown.is_set():
                raise _Paused()
            raise InterruptedError()
        if time.monotonic() >= deadline:
            raise _Deadline("Generation deadline exceeded")

    if state:
        if state["provider"] != "dumbrunner" or state["request"] != key:
            raise ValueError("A different request owns this generation attempt")
        if state.get("result") and destination.is_file():
            _verify(destination, kind, state["result"], data)
            return state["result"]
        if not state.get("id"):
            raise UnconfirmedSubmission()
        if "expires" in state:
            deadline = min(deadline, time.monotonic() + state["expires"] - time.time())
    else:
        state = {"provider": "dumbrunner", "request": key, "attempt": 1, "previous": [],
                 "expires": time.time() + seconds}

    while True:
        if not state.get("id"):
            check()
            save()
            try:
                reply = _submit({**data, "timeout_ms": max(1, int((deadline-time.monotonic())*1000))}, png)
                state["id"] = reply["id"]
                if not re.fullmatch("[0-9a-f]{32}", state["id"]):
                    raise UnconfirmedSubmission()
                save()
            except HTTPError:
                raise
            except (OSError, HTTPException, ValueError, KeyError, TypeError):
                raise UnconfirmedSubmission() from None
        if not isinstance(state["id"], str) or not re.fullmatch("[0-9a-f]{32}", state["id"]):
            raise UnconfirmedSubmission()
        path = JOBS + "/" + state["id"]
        partial = destination.with_suffix(destination.suffix + ".partial")
        try:
            while True:
                check()
                job = _json(path)
                if job["id"] != state["id"]:
                    raise ValueError("Unexpected generation ID")
                if progress:
                    progress(job)
                if job["status"] == "succeeded":
                    break
                if job["status"] not in ("queued", "running"):
                    raise ValueError("Generation failed or cancelled")
                time.sleep(.25)
            meta = job["result"]
            if not 0 < meta["bytes"] <= LIMIT[kind]:
                raise ValueError("Result exceeds size limit")
            state["result"] = meta
            save()
            with _open(path + "/content") as response, partial.open("wb") as output:
                if int(response.headers["Content-Length"]) != meta["bytes"]:
                    raise ValueError("Content length mismatch")
                while chunk := response.read(1024**2):
                    check()
                    output.write(chunk)
                if output.tell() < meta["bytes"]:
                    raise IncompleteRead(b"", meta["bytes"] - output.tell())
            _verify(partial, kind, meta, data)
            check()
            partial.replace(destination)
            with suppress(OSError, HTTPException, ValueError):
                _json(path, "DELETE")
            return meta
        except HTTPError as error:
            if error.code in (408, 429) or 500 <= error.code < 600:
                raise RequestFailed(code="GENERATION_RETRY") from None
            if error.code != 404 or destination.exists() or state["attempt"] >= 2:
                raise
            state["previous"].append(state.pop("id"))
            state.pop("result", None)
            state["attempt"] += 1
        except _Paused:
            raise
        except (InterruptedError, _Deadline):
            with suppress(OSError, HTTPException, ValueError):
                _json(path, "DELETE")
            raise
        except (URLError, ConnectionError, TimeoutError, HTTPException):
            # Let the Worker's lease loop back off. The same ID is polled again
            # and an incomplete download starts at byte zero, without a POST.
            raise RequestFailed(code="GENERATION_RETRY") from None
        finally:
            partial.unlink(missing_ok=True)


def speak(source, path, should_stop):
    voice = source["voice"]
    if voice["speaker"] != "Sohee" or voice["modelRevision"] != MODELS["speech"][1]:
        raise ValueError("Unregistered speech voice")
    fields = {k: source[k] for k in ("text", "instruction", "emotion", "intensity") if k in source}
    fields["voice"] = {k: voice[k] for k in ("model", "modelRevision", "speaker", "manner") if k in voice}
    return run("speech", fields, path, should_stop)


def background(source, color, folder, should_stop):
    prompt = (f"Landscape editorial illustration, background for a Korean audiobook, {color} colour palette, "
              f"atmosphere of {source['novelTitle']} / {source['title']}, soft light, open space, no writing or letters.")
    output = folder / "background.png"
    run("image", {"prompt": prompt, "negative_prompt": "letters, subtitles, watermark",
                  "size": "1024x576", "seed": source["seed"]}, output, should_stop)
    return output.read_bytes()
