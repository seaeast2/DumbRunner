"""Offline registration and restart checks for the patched Worker. No server or credentials required."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

GPU = "GPU-00000000-0000-0000-0000-000000000000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True, help="Patched workers/video/src directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.worker.resolve()))
    from ssulvideo_worker import cli, dr_client, dr_video, radio_worker, runner, skyreels

    calls = []

    class Offline:
        def __init__(self, *_):
            pass

        def post(self, path, body, **kwargs):
            assert path in ("/heartbeat", "/claim", "/radio/claim"), path
            calls.append((path, body))
            if path == "/heartbeat":
                return {"paused": False}

    def reject(*args, **kwargs):
        raise AssertionError("Unexpected external call or BF16 probe")

    with (tempfile.TemporaryDirectory(prefix="dr-registration-") as directory,
          patch.object(runner, "read_credentials", return_value={"id": "device", "server": "unused", "token": ""}),
          patch.object(runner, "WorkerApi", Offline),
          patch.object(runner, "detect_slots", reject),
          patch.object(runner, "which", return_value="ffmpeg"),
          patch.object(radio_worker.shutil, "which", return_value=None),
          patch.object(runner.importlib.util, "find_spec", return_value=True),
          patch.object(dr_client, "_open", reject),
          patch.object(dr_client, "ready", side_effect=lambda kind: kind in ready)):
        root = Path(directory)
        ready = {"speech", "video"}
        radio = {"DR_RADIO_ONLY": "1", "RADIO_WORKER_ENABLED": "1",
                 "DR_SPEECH_PROVIDER": "dumbrunner", "DR_VIDEO_PROVIDER": "dumbrunner"}

        def run(env, ids=()):
            calls.clear()
            with patch.dict(os.environ, env, clear=True):
                assert runner.run(root, "ffmpeg", once=True, gpu_ids=ids) == 0
            assert calls[0][0] == "/heartbeat"
            return calls[0][1]["slots"][0]

        for ids, expected in (((), "dumbrunner"), ((GPU,), GPU)):
            slot = run(radio, ids)
            assert slot["id"] == expected and slot["profiles"] == []
            assert [path for path, _ in calls] == ["/heartbeat", "/radio/claim"]
            assert calls[-1][1] == {"slotId": expected, "kinds": ["speech"], "speechProvider": "dumbrunner",
                                    "modelRevision": dr_client.MODELS["speech"][1]}

        video = {"DR_VIDEO_PROVIDER": "dumbrunner"}
        # A successful local job must not advertise the whole FP32 profile.
        for ids in ((), (GPU,)):
            assert run(video, ids)["profiles"] == []
            assert [path for path, _ in calls] == ["/heartbeat"]
        assert run({**radio, "DR_RADIO_ONLY": "0"})["profiles"] == []
        assert [path for path, _ in calls] == ["/heartbeat", "/radio/claim"]
        with patch.dict(os.environ, video, clear=True), patch.object(sys, "argv", ["worker", "profiles"]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                assert cli.main() == 0
            profile = json.loads(output.getvalue())[-1]
            assert profile["id"] == dr_video.PROFILE["id"] and profile["precision"] == "fp32"
            assert profile["qualified"] is False and profile["ready"] is False

        # Exercise the existing claim path only in the offline simulation.
        with patch.object(runner, "DR_VIDEO_PROFILE_QUALIFIED", True):
            assert run(video)["profiles"] == [dr_video.PROFILE]
            assert [path for path, _ in calls] == ["/heartbeat", "/claim"]
            ready.clear()
            assert run(video)["profiles"] == [] and len(calls) == 1

        assert run(video)["profiles"] == [] and len(calls) == 1
        assert run(radio)["profiles"] == [] and len(calls) == 1
        assert run({})["profiles"] == [runner.FIXTURE_PROFILE]
        for ids in (("fixture",), (GPU, GPU)):
            try:
                run(video, ids)
            except ValueError:
                assert not calls
            else:
                raise AssertionError("Accepted invalid DumbRunner slot")

        with contextlib.closing(runner.Journal(root, "device")) as journal:
            journal.remember({"slotId": GPU, "attempt": 1, "job": {"jobId": "prior", "profile": skyreels.PROFILE}})
            for env in (radio, video):
                try:
                    run(env, (GPU,))
                except ValueError as error:
                    assert "original provider" in str(error) and not calls
                else:
                    raise AssertionError("Reclaimed a lease under the wrong profile")
                assert journal.current(GPU)["phase"] == "claimed"

    print("Worker registration, independent radio slots, FP32 profile and restart safeguards passed")


if __name__ == "__main__":
    main()
