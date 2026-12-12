"""Optional HTTP query checks using verify_multimodal.py and evaluate_speech.py fixtures.

python tests/verify_queries.py --exe build/multi/DumbRunner.exe --config configs/multimodal.json \
    --samples build/av-test-xiw88_ck --speech build/speech-fixtures
"""

import argparse
import json
from pathlib import Path
import re
import time

from verify_http import JOBS, ROOT, local_server
from verify_multimodal import matches


def cited(result):
    sources = result["speech"] + result["frames"]
    by_id = {item["id"]: item for item in sources}
    ids = result["evidence_ids"]
    assert len(by_id) == len(sources), "duplicate source IDs"
    assert len(set(ids)) == len(ids) and set(ids) <= by_id.keys(), "invalid evidence IDs"
    return [by_id[key] for key in ids]


def endpoints(result):
    first, last = cited(result)
    assert not result["speech"] and (first["pts_ms"], last["pts_ms"]) == (0, 5900), "endpoint timestamps"
    assert matches(first["observation"], ("red", "circle")), "wrong first frame"
    assert matches(last["observation"], ("blue", "square")), "wrong last frame"
    answer = result["answer"] or ""
    start, marker, end = answer.partition("마지막")
    assert marker and matches(start, ("red", "circle")) and matches(end, ("blue", "square")), "wrong change"


def at_time(result):
    frame, = cited(result)
    assert result["requested_ms"] == 4550 and frame["pts_ms"] == 4500, "wrong displayed timestamp"
    for text in (result["answer"], frame["observation"]):
        assert matches(text, ("blue", "square")), "wrong answer at 4.55 seconds"


def abstained(result):
    assert result["answer"] is None and not cited(result), "answered without evidence"
    assert any(w["code"] == "insufficient_evidence" for w in result["warnings"]), "no abstention warning"


def out_of_range(result):
    assert result["requested_ms"] == 7000 and result["duration_ms"] < 7000, "wrong requested time"
    abstained(result)


def missing_phrase(result):
    assert result["speech"] and result["frames"], "expected speech and video"
    assert all("종료" not in s["text"] for s in result["speech"]), "unexpected speech fixture"
    abstained(result)


def meeting(result):
    segment, = cited(result)
    assert not result["frames"] and segment["id"] == "s1", "missing speech citation"
    assert 0 <= segment["start_ms"] < segment["end_ms"] <= result["duration_ms"], "invalid speech interval"
    answer = re.sub(r"\s+", "", result["answer"] or "").lower()
    assert re.search(r"오후(?:세시|3시|3:00)|15(?:시|:00)|3(?::00)?pm", answer), "expected 3 PM"


def summary(result):
    refs = cited(result)
    assert (result["answer"] or "").strip() and refs, "empty or unsupported summary"
    assert not result["speech"] and all("pts_ms" in item for item in refs), "invalid summary citations"
    assert len(refs)>=2 and matches(refs[0]["observation"], ("red","circle"))
    assert matches(refs[-1]["observation"], ("blue","square"))


def voice_question(result):
    refs = cited(result)
    assert refs and result["speech"] and all("text" in source for source in refs)
    assert not result["frames"] and (result["answer"] or "").strip()
    assert result["evidence_scope"] == "question" and any(w["code"]=="unverified_answer" for w in result["warnings"])
    assert not re.search(r"(.{3,96})\1{5}",result["answer"]), "repeated voice reply"


def translation(result):
    voice_question(result)
    assert "영어" in "".join(s["text"] for s in result["speech"])
    answer=result["answer"].lower()
    assert "tomorrow" in answer and re.search(r"\b(see|meet)\b",answer), "missing spoken translation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "build/multi/DumbRunner.exe")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/multimodal.json")
    parser.add_argument("--samples", type=Path, required=True, help="folder containing v0.mp4 and v3.mp4")
    parser.add_argument("--speech", type=Path, default=ROOT / "build/speech-fixtures")
    args = parser.parse_args()
    silent = args.samples / "v3.mp4"
    cases = [
        (endpoints, silent, "처음과 마지막에 무엇이 달라졌어?"),
        (at_time, silent, "4.55초에 화면에는 무엇이 있었어?"),
        (out_of_range, silent, "7초에 화면에는 무엇이 있었어?"),
        (missing_phrase, args.samples / "v0.mp4", "종료라고 말할 때 화면에는 무엇이 있었어?"),
        (meeting, args.speech / "ko-09.wav", "회의 시간은 언제인가요?"),
        (summary, silent, None),
        (voice_question, args.speech / "ko-06.wav", None),
        (translation, args.speech / "voice-translate.wav", None),
    ]
    failed = []
    with local_server(args.exe, args.config) as client:
        for validate, path, prompt in cases:
            fields = {"task": "qa", "prompt": prompt} if prompt else {"task": "summary"}
            if validate in (voice_question, translation):
                fields = {"task": "voice_chat"}
            start = time.monotonic()
            job = JOBS + "/" + client.upload(JOBS, path.read_bytes(), fields)["id"]
            report = {"case": validate.__name__, "file": path.name}
            try:
                result = client.poll(job, "succeeded", seconds=600)["result"]
                report.update({k: result[k] for k in ("answer", "evidence_ids", "warnings", "requested_ms")
                               if k in result})
                report["cited_pts_ms"] = [item["pts_ms"] for item in cited(result) if "pts_ms" in item]
                validate(result)
                report["passed"] = True
            except (AssertionError, KeyError, ValueError, TypeError) as error:
                failed.append(validate.__name__)
                report.update(passed=False, error=str(error))
            finally:
                report["seconds"] = round(time.monotonic() - start, 2)
                print(json.dumps(report, ensure_ascii=False), flush=True)
                client.request("DELETE", job)
    if failed:
        raise SystemExit("Failed query checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
