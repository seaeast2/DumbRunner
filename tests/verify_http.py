"""Exercise the local server on an ephemeral port, including real inference.

python tests/verify_http.py --exe build/ninja-cpu-media/DumbRunner.exe
Use --skip-models for protocol checks without model files. A text-only
-Server build automatically skips the multipart and analysis checks.
Use --memory-test with a CUDA build to exercise GPU budget refusal and recovery.
"""
import argparse
import binascii
from contextlib import contextmanager
import http.client
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import wave
import zlib

ROOT = Path(__file__).resolve().parents[1]
CHAT = "/v1/chat/completions"
STT = "/v1/audio/transcriptions"
JOBS = "/dr/v1/analyses"
PROMPT = "한국의 수도는?"
IMAGE_PROMPT = "이 이미지 전체를 채운 색은 무엇인가요? 색 이름 한 단어로만 답하세요."


class Client:
    def __init__(self, port):
        self.port = port

    def request(self, method, path, status=200, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=240)
        try:
            if isinstance(body, dict):
                body = json.dumps(body, ensure_ascii=False).encode()
                headers = {"Content-Type": "application/json"}
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            payload = json.loads(response.read())
            code = payload.get("error", {}).get("code")
            assert response.status == status, (path, status, response.status, code)
            assert response.getheader("Cache-Control") == "no-store"
            assert status < 400 or code, (path, status)
            return payload
        finally:
            conn.close()

    def upload(self, path, content, fields=None, status=202, duplicate=False):
        boundary = "dr_fixture_boundary_74f0b"
        line = f"--{boundary}\r\n".encode()
        data = bytearray()
        for name, text in (fields or {}).items():
            data += line + f'Content-Disposition: form-data; name="{name}"\r\n\r\n{text}\r\n'.encode()
        for _ in range(2 if duplicate else 1):
            data += line + b'Content-Disposition: form-data; name="file"; filename="fixture"\r\n'
            data += b"Content-Type: application/octet-stream\r\n\r\n" + content + b"\r\n"
        data += f"--{boundary}--\r\n".encode()
        return self.request("POST", path, status, bytes(data),
                            {"Content-Type": f"multipart/form-data; boundary={boundary}"})

    def poll(self, path, expected, seconds=120):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            job = self.request("GET", path)
            assert job["id"] == path.split("/")[-1]
            assert isinstance(job["completed"], int) and job["stage"]
            if job["status"] == expected:
                return job
            assert job["status"] in ("queued", "running"), (job["status"], expected)
            time.sleep(0.025)
        raise TimeoutError(f"analysis never reached {expected}")


@contextmanager
def local_server(exe, config, *, scratch=None):
    """Use an isolated loopback port and stop only the process started here."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    c = Client(port)
    cmd = [exe.resolve(), "serve", "--config", config.resolve(), "--port", str(port)]
    env = None if scratch is None else dict(os.environ, TEMP=str(scratch), TMP=str(scratch))
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, cwd=scratch, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(250):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with code {proc.returncode} at startup")
            try:
                c.request("GET", "/health")
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("local server did not start")
        yield c
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=15)


def silence():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(32000))
    return buf.getvalue()


def red_image():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", binascii.crc32(tag + data))
    header = struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)
    raw = (b"\x00" + b"\xff\x00\x00" * 256) * 256
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def check_image(c):
    png = red_image()

    def ask(prompt):
        ticket = c.upload(JOBS, png, {"task": "qa", "prompt": prompt})
        path = JOBS + "/" + ticket["id"]
        job = c.poll(path, "succeeded", seconds=240)
        assert "error" not in job and job["result"]["speech"] == []
        assert c.request("DELETE", path)["deleted"]
        return job["result"]

    result = ask(IMAGE_PROMPT)
    answer = result["answer"]
    assert isinstance(answer, str) and any(word in answer.lower() for word in ("빨", "붉", "적색", "레드", "red"))
    assert result["evidence_ids"] == ["f1"] and len(result["frames"]) == 1
    frame = result["frames"][0]
    assert frame["id"] == "f1" and frame["pts_ms"] == 0 and frame["observation"] == answer
    missing = ask("“출발”이라고 말할 때 화면에는 무엇이 보였나요?")
    assert missing["answer"] is None and missing["evidence_ids"] == []
    assert any(w["code"] == "insufficient_evidence" for w in missing["warnings"])
    print("HTTP image answer, frame evidence and missing speech abstention passed")
    return png, result


def compare_image_cli(exe, config, case):
    png, http_result = case
    image = config.parent / "red.png"
    report = config.parent / "image.json"
    image.write_bytes(png)
    subprocess.run([str(exe), "analyze", "--config", str(config), "--input", str(image),
                    "--task", "qa", "--prompt", IMAGE_PROMPT, "--json", str(report)],
                   check=True, timeout=240, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    cli_result = json.loads(report.read_text(encoding="utf-8"))
    for key in ("answer", "evidence_ids", "frames", "speech", "warnings", "duration_ms"):
        assert cli_result[key] == http_result[key], f"CLI/HTTP image mismatch in {key}"
    print("Image CLI/HTTP answer and evidence parity passed")


def check_routes(c, skip_models, cli_ids):
    assert c.request("GET", "/health")["ready"]
    c.request("GET", "/health", 403, headers={"Host": "untrusted.invalid"})
    c.request("GET", "/health", 403, headers={"Origin": "https://untrusted.invalid"})
    c.request("GET", "/missing", 404)
    models = {item["role"]: item for item in c.request("GET", "/v1/models")["data"]}
    assert "text" in models and all("path" not in m for m in models.values())
    model = models["text"]["id"]
    caps = c.request("GET", "/dr/v1/capabilities")
    assert caps["version"] == 1
    registered = {entry["id"]: entry for entry in caps["models"]}
    assert registered[model]["max_context"] == models["text"]["context"]
    assert registered[model]["stream_text"] and registered[model]["stream_format"] == "dr_ndjson_v1"
    assert registered[model]["structured_output"] == "agent_action_v1"
    assert registered[model]["multi_message"] and registered[model]["native_tools"]
    chat = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0, "max_tokens": 3}
    c.request("POST", CHAT, 400, b"{", {"Content-Type": "application/json"})
    c.request("POST", CHAT, 400, b"[" * 24 + b"]" * 24, {"Content-Type": "application/json"})
    c.request("POST", CHAT, 415, b"{}", {"Content-Type": "text/plain"})
    c.request("POST", CHAT, 413, b"", {"Content-Type": "application/json", "Content-Length": str(5 << 20)})
    c.request("POST", CHAT, 400, {**chat, "stream": True})
    c.request("POST", CHAT, 404, {**chat, "model": "unregistered"})
    c.request("POST", CHAT, 400, {**chat, "tools": []})
    c.request("POST", "/dr/v1/chat/stream", 400, {**chat, "response_format": {"type": "json_object"}})
    c.request("POST", CHAT, 400, {**chat, "response_format": {"type":"agent_action_v1","names":[]}})
    if not skip_models:
        ref = c.request("POST", CHAT, body=chat)
        stream = http.client.HTTPConnection("127.0.0.1", c.port, timeout=240)
        try:
            stream.request("POST", "/dr/v1/chat/stream", json.dumps(chat), {"Content-Type":"application/json"})
            r = stream.getresponse()
            assert r.status == 200 and r.getheader("Content-Type") == "application/x-ndjson"
            frames = [json.loads(line) for line in r]
            assert all(f["model"] == model and f["id"] == frames[0]["id"] and f["seq"] == i for i,f in enumerate(frames))
            assert "".join(f["delta"] for f in frames[:-1]) == ref["choices"][0]["message"]["content"]
            assert frames[-1]["finish_reason"] == ref["choices"][0]["finish_reason"]
            assert frames[-1]["usage"] == ref["usage"]
        finally:
            stream.close()
        if registered[model]["prefix_cache"]:
            for scope,hit in (("a",False),("a",True),("b",False),("a",False)):
                reply = c.request("POST", CHAT, body={**chat, "dr_session":scope})
                assert reply["dr_ids"] == ref["dr_ids"]
                if reply["dr_metrics"]["prefix_bytes"]:
                    assert (reply["dr_metrics"]["reused_tokens"] > 0) == hit
        assert ref["choices"][0]["message"]["role"] == "assistant" and ref["dr_ids"] == cli_ids
        alternate = {**chat, "messages": [{"role": "user", "content": "2+3=?"}]}
        c.request("POST", CHAT, body=alternate)
        sampled = {**chat, "temperature": 0.25, "seed": 42}
        left = c.request("POST", CHAT, body=sampled)
        right = c.request("POST", CHAT, body=sampled)
        assert left["dr_ids"] == right["dr_ids"]
        if left["dr_metrics"]["gpu_layers"]:
            assert left["dr_metrics"]["d2h_bytes"] > 4 * len(left["dr_ids"])
        for _ in range(20):
            result = c.request("POST", CHAT, body=chat)
            assert result["dr_ids"] == ref["dr_ids"] and result["choices"] == ref["choices"]
            assert result["dr_metrics"]["gpu_pool"] == ref["dr_metrics"]["gpu_pool"]
            assert result["dr_metrics"]["text_load_ms"] == 0
        c.request("POST", CHAT, 400, {**chat, "max_tokens": 32768})
        cut = c.request("POST", CHAT, body={**chat, "response_format": {"type": "json_object"}, "max_tokens": 1})
        assert cut["choices"][0]["finish_reason"] == "length"
        assert any(m["resident"] for m in c.request("GET", "/v1/models")["data"])
        print("Greedy CLI/HTTP parity, seeded sampling, A/B/A and 20 repeated chat requests passed")
    if "speech" not in models:
        if "vision" in models:
            return None if skip_models else check_image(c)
        c.request("POST", STT, 404, b"")
        print("Text-only server routes passed")
        return

    wav = silence()
    fields = {"model": models["speech"]["id"], "language": "ko", "response_format": "verbose_json"}
    c.upload(STT, b"not a media file", fields, 415)
    c.upload(STT, wav, fields, 400, duplicate=True)
    c.upload(STT, wav, {**fields, "url": "https://invalid.invalid"}, 400)
    c.upload(STT, wav, {**fields, "model": "unregistered"}, 404)
    c.upload(STT, red_image(), fields, 422)
    c.request("POST", JOBS, 415, {"file": "file:///not-opened"})
    c.upload(JOBS, wav, {"task": "qa"}, 400)
    c.upload(JOBS, wav, {"task": "unknown"}, 400)
    corrupt = b"\x89PNG\r\n\x1a\n" + bytes(32)
    path = JOBS + "/" + c.upload(JOBS, corrupt, {"language": "ko"})["id"]
    failed = c.poll(path, "failed")
    assert failed["error"]["status"] == 415 and "result" not in failed
    assert c.request("DELETE", path)["deleted"]
    c.request("GET", path, 404)
    if skip_models:
        print("Multipart validation and asynchronous failure cleanup passed")
        return

    assert c.upload(STT, wav, fields, 200)["segments"] == []
    assert c.upload(STT, wav, {"model": fields["model"]}, 200)["text"] == ""
    if "vision" in models:
        # Hold the single inference worker with real image input. A second
        # job stays queued while a third hits max_waiting=1.
        first = JOBS + "/" + c.upload(JOBS, red_image())["id"]
        c.poll(first, "running")
        second = JOBS + "/" + c.upload(JOBS, wav)["id"]
        assert c.request("GET", second)["status"] == "queued"
        c.upload(JOBS, wav, status=429)
        assert c.request("DELETE", second, 202)["cancel_requested"]
        c.poll(second, "cancelled")
        assert c.request("DELETE", first, 202)["cancel_requested"]
        c.poll(first, "cancelled")
        print("Bounded FIFO and queued/running cancellation passed")
    path = JOBS + "/" + c.upload(JOBS, wav, {"task": "voice_chat"})["id"]
    result = c.poll(path, "succeeded")["result"]
    assert result["answer"] is None and not result["speech"] and result["warnings"]
    time.sleep(2.2)
    c.request("GET", path, 404)
    print("Transcription, silent input, recovery, deletion and expiry passed")
    if "vision" in models:
        return check_image(c)


def check_memory_recovery(exe, cfg):
    # Reserve a larger budget than the device can provide without actually
    # allocating it. Both aliases point to the same small text checkpoint.
    text = dict(cfg["text"], backend="auto")
    radio = dict(text, id=text["id"] + "-cuda-only", backend="cuda")
    setup = dict(cfg, text=text, radio=radio, reserve_mib=1048576)
    chat = {"messages": [{"role": "user", "content": PROMPT}], "temperature": 0, "max_tokens": 3}
    with tempfile.TemporaryDirectory(prefix="dr_memory_") as tmp:
        config = Path(tmp) / "memory.json"
        config.write_text(json.dumps(setup), encoding="utf-8")
        scratch = Path(tmp) / "scratch"
        scratch.mkdir()
        with local_server(exe, config, scratch=scratch) as c:
            error = c.request("POST", CHAT, 503, {**chat, "model": radio["id"]})
            assert error["error"]["code"] == "out_of_memory"
            assert not any(scratch.iterdir()), "files left after GPU budget refusal"
            result = c.request("POST", CHAT, 200, {**chat, "model": text["id"]})
            assert result["dr_metrics"]["gpu_layers"] == 0 and result["dr_ids"]
            assert result["model"] == text["id"] and result["choices"][0]["message"]["role"] == "assistant"
            assert not any(scratch.iterdir()), "files left after CPU recovery"
        assert set(Path(tmp).rglob("*")) == {config, scratch}, "unexpected files after server shutdown"
    print("CUDA budget refusal and same-server CPU recovery passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/multimodal.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-models", action="store_true")
    mode.add_argument("--memory-test", action="store_true", help="Also check CUDA budget refusal and CPU fallback")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for role in ("text", "speech", "vision", "radio"):
        if role in cfg:
            cfg[role]["path"] = str((args.config.parent / cfg[role]["path"]).resolve())
    cfg.update(max_waiting=1, result_ttl_seconds=2)
    with tempfile.TemporaryDirectory(prefix="dr_http_") as tmp:
        config = Path(tmp) / "local.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        cli_ids = None
        if not args.skip_models:
            entry = cfg["text"]
            report = Path(tmp) / "cli.json"
            backend = entry.get("backend", "auto")
            subprocess.run([str(args.exe.resolve()), "run", entry["path"], "--chat", "--prompt", PROMPT,
                            "--backend", "avx2" if backend == "cpu" else backend, "--max-new", "3",
                            "--ctx", str(entry.get("context", 8192)), "--threads", str(cfg.get("threads", 4)),
                            "--json", str(report)], check=True, timeout=180,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            cli_ids = json.loads(report.read_text(encoding="utf-8"))["ids"]
        with local_server(args.exe, config) as client:
            image_case = check_routes(client, args.skip_models, cli_ids)
        # Release the resident server model before starting a fresh CLI session.
        if image_case is not None:
            compare_image_cli(args.exe.resolve(), config, image_case)
    if args.memory_test:
        check_memory_recovery(args.exe, cfg)


if __name__ == "__main__":
    main()
