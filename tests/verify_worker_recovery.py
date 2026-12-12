"""Offline disconnect/restart checks with the patched Worker's actual lease handlers."""
import argparse
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
from unittest.mock import patch
from urllib.error import HTTPError, URLError
import wave

from PIL import Image


JOB = "b" * 32
DEVICE = "device"
SLOT = "dumbrunner"


class Offline:
    """No real Worker, upload, network, model or FFmpeg calls."""
    def __init__(self):
        self.finished = []

    def post(self, path, body, **kwargs):
        if path.endswith("/pulse"):
            return {"state": "running"}
        if path == "/heartbeat":
            return {"leases": [{"jobId": "local", "state": "running", "sequence": 0}]}
        if path.endswith("/events"):
            return {"state": "running"}
        if path.endswith("/finish"):
            self.finished.append(body)
            return {"state": "succeeded"}
        raise AssertionError(path)

    def asset(self, *_):
        with BytesIO() as image:
            Image.new("RGB", (3, 5)).save(image, format="PNG")
            return image.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path, help="Patched workers/video/src directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.worker.resolve()))
    from ssulvideo_worker import dr_client, dr_video, radio_worker, runner
    from ssulvideo_worker.transport import RequestFailed

    alias, rev, precision = dr_client.MODELS["speech"]
    voice = {"speaker": "Sohee", "modelRevision": rev}
    fields = {"text": "한 줄", "voice": voice}
    speech = {"jobId": "local", "service": "radio", "kind": "speech", "input": fields}
    video = {"jobId": "local", "profile": dr_video.PROFILE, "kind": "image_to_video", "schemaVersion": 1,
             "shotId": "shot", "shotRevision": 1, "timeline": {"targetDurationMs": 250, "aspectRatio": "1:1"},
             "inputs": {"firstFrameAssetId": "asset", "seed": 42, "motionPrompt": "Move right"}}
    buf = BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * 48)
    wav = buf.getvalue()
    info = {"kind": "speech", "model": alias, "revision": rev, "precision": precision, "format": "wav",
            "seed": 42, "samples": 48, "bytes": len(wav), "sha256": sha256(wav).hexdigest()}

    def download(short=False):
        stream = BytesIO(wav[:10] if short else wav)
        stream.headers = {"Content-Length": str(len(wav))}
        return stream

    def check_lease(root, job, unknown=False):
        api = Offline()
        shutdown = Event()
        phase = "disconnect"
        deleted = []

        def status(path, method="GET"):
            assert path == dr_client.JOBS + "/" + JOB
            if method == "DELETE":
                deleted.append(path)
                return {}
            if phase == "disconnect":
                raise URLError("offline")
            if phase == "timeout":
                raise TimeoutError()
            if phase == "shutdown":
                shutdown.set()
                return {"status": "running", "id": JOB}
            return {"status": "succeeded", "id": JOB, "result": info}

        with (closing(runner.Journal(root, DEVICE)) as journal,
              patch.object(dr_client, "_submit", return_value={"id": JOB}) as post,
              patch.object(dr_client, "_json", side_effect=status),
              patch.object(dr_client, "_open", side_effect=lambda path: download(phase == "partial")),
              patch.object(radio_worker, "send_part") as send):
            journal.remember({"slotId": SLOT, "attempt": 1, "token": "unused", "job": job})
            if unknown:
                post.side_effect = TimeoutError()
            is_radio = job is speech

            def attempt():
                current = journal.current(SLOT)
                if is_radio:
                    radio_worker.run_attempt(api, journal, current, root, "unused", shutdown)
                else:
                    engine = dr_video.DumbRunnerVideoEngine(SLOT, "unused")
                    runner.process_attempt(api, journal, current, root, "unused",
                                           [{"id": SLOT, "available": True, "profiles": [dr_video.PROFILE]}],
                                           engine, shutdown)

            for phase in ("disconnect", "timeout", "shutdown", "partial"):
                if not is_radio and phase == "partial":
                    continue
                try:
                    attempt()
                except dr_client.UnconfirmedSubmission:
                    assert unknown
                except RequestFailed as error:
                    assert not unknown and error.code == "GENERATION_RETRY"
                else:
                    assert not unknown and phase == "shutdown"
                shutdown.clear()
                assert post.call_count == 1 and not deleted and not api.finished
                assert journal.current(SLOT)["phase"] == "claimed"
                record, = root.rglob("*.dr.json")
                state = json.loads(record.read_text())
                assert state.get("id") == (None if unknown else JOB)
                assert not list(root.rglob("*.partial"))

            if is_radio and not unknown:
                phase = "recovered"
                attempt()
                assert post.call_count == 1 and len(deleted) == 1
                assert journal.current(SLOT) is None and len(api.finished) == 1
                send.assert_called_once()
                assert send.call_args.args[-1] == wav

    def retry_policy(root):
        ids = [JOB, "a" * 32]
        removed = []

        def absent(path, method="GET"):
            if method == "DELETE":
                removed.append(path)
                return {}
            raise HTTPError(path, 404, "expired", {}, None)

        with (patch.object(dr_client, "_submit", side_effect=[{"id": i} for i in ids]) as post,
              patch.object(dr_client, "_json", side_effect=absent)):
            target = root / "retry.wav"
            try:
                dr_client.run("speech", fields, target, lambda: False)
            except HTTPError as error:
                assert error.code == 404
            else:
                raise AssertionError("Unbounded retry")
            assert post.call_count == 2
            state = json.loads((root / "retry.wav.dr.json").read_text())
            assert state["previous"] == [JOB] and state["id"] == ids[1]
            try:
                dr_client.run("speech", fields, target, lambda: True)
            except InterruptedError:
                pass
            else:
                raise AssertionError("Cancellation ignored")
            assert removed == [dr_client.JOBS + "/" + ids[1]]

    with (patch.dict("os.environ", {"DR_SPEECH_PROVIDER": "dumbrunner"}),
          patch("socket.create_connection", side_effect=AssertionError("network disabled"))):
        for job in (speech, video):
            for unknown in (False, True):
                with tempfile.TemporaryDirectory() as folder:
                    check_lease(Path(folder), job, unknown)
        with tempfile.TemporaryDirectory() as folder:
            retry_policy(Path(folder))
    print("Worker transport recovery, ambiguous submission, shutdown, expiration and cancellation passed")


if __name__ == "__main__":
    main()
