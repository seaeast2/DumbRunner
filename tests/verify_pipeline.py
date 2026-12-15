"""Real GGUF multi-session and transfer checks. Run with --cuda to test VRAM budgets."""
import argparse
import json
from pathlib import Path
import tempfile

from verify_http import CHAT, ROOT, local_server

PIPE = "/dr/v1/pipelines"


def step(name, model, value):
    return dict(id=name, kind="chat", fields=dict(
        model=model, max_tokens=8, messages=[dict(role="user", content=value)]))


def submit(c, body):
    path = PIPE + "/" + c.request("POST", PIPE, 202, body)["id"]
    try:
        result = c.poll(path, "succeeded", 240)
    except AssertionError:
        raise AssertionError(c.request("GET", path)) from None
    c.request("DELETE", path)
    return result


def verify(exe, cuda, planner):
    text = json.loads((ROOT/"configs/multimodal.json").read_text())["text"]
    text.update(path=str((ROOT/"configs"/text["path"]).resolve()), context=4096,
                backend="cuda" if cuda else "cpu", id="A")
    cfg = dict(text=text, languages=[dict(text, id=name) for name in ("B", "C")],
               max_resident_models=2)
    first = step("one", "A", "What is 2+2? Reply with the number only.")
    second = step("two", "B", {"$from": "one"})
    third = step("three", "A", {"$from": "two"})
    with tempfile.TemporaryDirectory(dir=ROOT/"build") as tmp:
        config = Path(tmp)/"multi.json"
        config.write_text(json.dumps(cfg))
        with local_server(exe, config) as c:
            for bad in ([], [first, first], [second, first], [dict(first, file="X")]):
                c.request("POST", PIPE, 400, dict(steps=bad))
            c.request("POST", PIPE, 400, dict(planner="A", goal="test", steps=[]))
            unknown = c.request("POST", PIPE, 202, dict(planner="missing", goal="hello"))
            path = PIPE+"/"+unknown["id"]
            assert c.poll(path, "failed")["error"]["code"] == "model_not_found"
            c.request("DELETE", path)
            result = submit(c, dict(steps=[first, second, third]))
            assert result["step"] == 3 and result["result"]["dr_metrics"]["text_load_ms"] == 0
            models = c.request("GET", "/v1/models")
            loaded = [m for m in models["data"] if m["resident"]]
            assert {m["id"] for m in loaded} == {"A", "B"}
            total = sum(m["resident_gpu_bytes"] for m in loaded)
            assert total == models["memory"]["resident_gpu_bytes"]
            assert bool(total) == cuda
            print("A -> B -> A, two resident sessions, GPU bytes:", total, flush=True)
            c.request("POST", CHAT, body=step("last", "C", "Hi")["fields"])
            after = c.request("GET", "/v1/models")
            assert {m["id"] for m in after["data"] if m["resident"]} == {"A", "C"}
            assert after["memory"]["evictions"] == 1
            value = first["fields"]
            for model in ("A", "B", "A"):
                response = c.request("POST", CHAT, body=dict(value, model=model))
                value = step("next", "A", response["choices"][0]["message"]["content"])["fields"]
            assert response["dr_ids"] == result["result"]["dr_ids"]
            print("LRU and explicit handoff parity passed", flush=True)
            if planner:
                goal = "Create a two-step pipeline. First: A writes a short story. Second: B translates it into Korean. Use default parameters."
                request = dict(planner="A", goal=goal)
                preview = submit(c, dict(request, plan_only=True))
                print("preview:", preview["result"], flush=True)
                steps = preview["result"]["steps"]
                assert preview["step"] == 0 and [s["fields"]["model"] for s in steps] == ["A", "B"]
                assert steps[1]["fields"]["messages"][-1]["content"] == {"$from": steps[0]["id"]}
                planned = submit(c, request)
                assert planned["result"]["pipeline"] == preview["result"]
                assert planned["step"] == len(preview["result"]["steps"])
                print("planner execution passed", flush=True)
        if cuda:
            cfg["resident_vram_mib"] = (total // 2 + (1 << 20) - 1) >> 20
            config.write_text(json.dumps(cfg))
            with local_server(exe, config) as c:
                submit(c, dict(steps=[first, second]))
                status = c.request("GET", "/v1/models")
                assert status["memory"]["evictions"] == 1
                assert status["memory"]["resident_gpu_bytes"] <= cfg["resident_vram_mib"] << 20
                print("VRAM cap and eviction passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--planner", action="store_true")
    args = parser.parse_args()
    verify(args.exe, args.cuda, args.planner)
