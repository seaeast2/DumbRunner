"""Exercise the real HTTP service with an intentionally mismatched model digest."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def request(port, path, body=None, headers=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        client.request("POST" if body else "GET", path, json.dumps(body) if body else None,
                       headers or {"Content-Type": "application/json"})
        response = client.getresponse()
        return response.status, json.load(response)
    finally:
        client.close()


with tempfile.TemporaryDirectory(prefix="러너 시험 ") as directory:
    root = Path(directory)
    (root / "모델.gguf").write_bytes(b"invalid")
    config = root / "text.json"
    config.write_text(json.dumps({"text": {"id": "local", "path": "모델.gguf",
                                            "sha256": "0" * 64}}), encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen([sys.argv[1], "serve", "--config", str(config), "--port", str(port)],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert server.stdout.readline().strip() == f"DumbRunner listening on 127.0.0.1:{port}"
        assert request(port, "/health") == (200, {"status": "ok", "ready": True})
        assert request(port, "/health", headers={"Host": "example.org"})[0] == 403
        status, models = request(port, "/v1/models")
        assert status == 200 and models["data"][0]["id"] == "local"
        status, result = request(port, "/v1/chat/completions", {
            "model": "local", "messages": [{"role": "user", "content": "안녕하세요"}]})
        assert status == 503 and result["error"]["code"] == "hash_mismatch", (status, result)
    finally:
        server.kill()
        server.wait()
