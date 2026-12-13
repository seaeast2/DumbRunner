"""Compare finished skyreels_test replays offline. No model, network, or inferred quality ratings."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reference_video import MANIFEST, checked_raw, digest, errors

CONTROLS = {"text": (512, 4096), "blank": (512, 4096), "vision": (257, 1280)}
BLOCK_INPUTS = {"modulation": (6, 1536), "context": (512, 1536), "image_context": (257, 1536)}
METRICS = ("ms", "activation_bytes", "weight_bytes", "h2d_bytes", "d2h_bytes")


def summarize(report):
    expected = ["first"] + ["warmup"] * report["warmup"] + ["repeat"] * report["repeats"]
    runs = report["runs"]
    if [row["stage"] for row in runs] != expected:
        raise ValueError("Incomplete measurement sequence")
    for row in runs:
        if any(not math.isfinite(row[k]) or row[k] < 0 for k in METRICS) or row["ms"] == 0:
            raise ValueError("Invalid timing or byte count")
    measured = [row for row in runs if row["stage"] == "repeat"]
    result = {"first": {k: runs[0][k] for k in METRICS},
              "warmup": report["warmup"], "repeats": len(measured)}
    if measured:
        result["repeat"] = {}
        for key in METRICS:
            values = [r[key] for r in measured]
            result["repeat"][key] = {"median": median(values), "min": min(values), "max": max(values)}
    return result


def rgb_diagnostics(frames, output):
    if output:
        from PIL import Image
        output.mkdir(parents=True)
    adjacent = []
    for index, frame in enumerate(frames):
        if output:
            Image.fromarray(frame).save(output / f"{index:03d}.png")
        if index:
            adjacent.append(float(np.abs(frame.astype(np.int16) - frames[index-1]).mean()))
    return {"adjacent_mean_abs": adjacent, "identical_adjacent_pairs": adjacent.count(0.0)}


def load(folder, label, output=None):
    path = folder / "report.json"
    r = json.loads(path.read_text(encoding="utf-8-sig"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    required = {"status": "complete", "kind": "video", "precision": "fp32", "fps": 24, "steps": 30,
                "scheduler": "UniPC-bh2", "flow_shift": 5, "guidance": 5, "manifest_sha256": digest(MANIFEST),
                "revision": manifest["revision"]}
    for key, value in required.items():
        if r[key] != value:
            raise ValueError(f"{label}: unsupported {key}")
    w, h, ms = r["width"], r["height"], r["duration_ms"]
    n = (ms * 24 + 999) // 1000
    inference = max(9, 4 * ((n + 2) // 4) + 1)
    shape = [(inference-1)//4+1, h//8, w//8, 16]
    if ((w, h) not in ((544, 544), (960, 544), (544, 960)) or not 250 <= ms <= 4000
            or r["mode"] not in ("block", "step", "full") or r["latent_shape_thwc"] != shape
            or r["inference_frames"] != inference or r["tokens"] != math.prod(shape)//64
            or r["frames"] != round(ms*24/1000) or r["ffn_bits"] not in (8, 16, 32)
            or r["conditioning"] not in ("image", "synthetic")):
        raise ValueError(f"{label}: invalid replay geometry or profile")
    keys = ["mode", "config_sha256", "manifest_sha256", "duration_ms", "width", "height", "seed",
            "conditioning", "conditions", "all_steps", "device", "threads", "reserve_mib", "profiling"]
    if r["conditioning"] == "image":
        keys += ["input_sha256", "prompt_sha256", "padded_sha256"]
    tensors = {"initial": shape}
    if r["mode"] == "block":
        tensors.update(BLOCK_INPUTS, tokens=(r["tokens"], 1536), block=(r["tokens"], 1536))
    else:
        steps = [1] if r["mode"] == "step" else range(1, 31) if r["all_steps"] else (1, 15, 30)
        tensors.update({str(i): shape for i in steps})
    arrays = {}
    for field, shapes in (("conditions", dict(CONTROLS, first=shape)), ("tensors", tensors)):
        if r[field].keys() != shapes.keys():
            raise ValueError(f"{label}: incomplete {field}")
        for name, dimensions in shapes.items():
            info = r[field][name]
            if info["elements"] != math.prod(dimensions):
                raise ValueError(f"{label}: invalid shape for {name}")
            value = checked_raw(folder / f"{name}.f32", dimensions, "<f4", info["sha256"])
            if field == "tensors":
                arrays[name] = value
    summary = {k: r[k] for k in ("mode", "requested_path", "effective_path", "kv_blocks", "ffn_bits",
                                  "executable_sha256", "device", "profiling")}
    summary.update(label=label, report_sha256=digest(path), timings=summarize(r), sky_cuda=r.get("sky_cuda", {}))
    for field in ("ffn_storage_manifest", "ffn_storage_audit_ms"):
        if field in r:
            summary[field] = r[field]
    if output and "rgb" not in r:
        raise ValueError("--extract-frames requires full replays produced with --decode")
    if "rgb" in r:
        size = (r["frames"], h, w, 3)
        if r["mode"] != "full" or r["rgb"]["bytes"] != math.prod(size):
            raise ValueError("Invalid RGB replay metadata")
        arrays["rgb"] = checked_raw(folder / "video.rgb", size, "u1", r["rgb"]["sha256"])
        summary["rgb"] = rgb_diagnostics(arrays["rgb"], output / label if output else None)
    return {k: r[k] for k in keys}, arrays, summary


def compare(baseline, candidate):
    identity, ref, previous = baseline
    current, arrays, result = candidate
    for key in identity.keys() | current.keys():
        if identity.get(key) != current.get(key):
            raise ValueError(f"{result['label']}: incompatible {key}")
    if ref.keys() != arrays.keys():
        raise ValueError("Mismatched checkpoints or RGB output")
    result["errors"] = {}
    for name in ref:
        if name in BLOCK_INPUTS or name in ("initial", "tokens"):
            if not np.array_equal(arrays[name], ref[name]):
                raise ValueError(f"Nonidentical block input or initial noise: {name}")
            continue
        result["errors"][name] = errors(arrays[name], ref[name])
    a, b = previous["timings"], result["timings"]
    result["first_speedup"] = a["first"]["ms"] / b["first"]["ms"]
    if min(a["warmup"], b["warmup"]) >= 2 and min(a["repeats"], b["repeats"]) >= 5:
        result["repeat_speedup"] = a["repeat"]["ms"]["median"] / b["repeat"]["ms"]["median"]
        result["reductions"] = {k: 1 - b["repeat"][k]["median"] / a["repeat"][k]["median"]
                                for k in METRICS if a["repeat"][k]["median"] > 0}
    if result["mode"] == "block":
        result["within_unit_tolerance"] = result["errors"]["block"]["exceedances"] == 0
        reductions = result.get("reductions", {})
        if "activation_bytes" in reductions:
            result["block_performance_target"] = reductions["activation_bytes"] >= .5 and reductions["ms"] >= .2
    else:
        result["within_relative_l2"] = all(v["relative_l2"] <= .001
                                           for k, v in result["errors"].items() if k != "rgb")
    return result


def table(rows):
    lines = ["| Replay | Path | GEMM | Options | KV blocks | FFN bits | First ms | Warm-up + repeats | Median ms [range] | "
             "Activation MiB | Weight MiB | Speedup |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        t = r["timings"]
        stats = t.get("repeat", {})
        ms = stats.get("ms")
        duration = f"{ms['median']:.2f} [{ms['min']:.2f}, {ms['max']:.2f}]" if ms else "-"
        movement = [f"{stats[k]['median']/2**20:.2f}" if stats else "-"
                    for k in ("activation_bytes", "weight_bytes")]
        speed = f"{r['repeat_speedup']:.3f}x" if "repeat_speedup" in r else "-"
        cuda = r.get("sky_cuda", {})
        flags = [k for k in ("qkv", "residual_norm", "fuse") if cuda.get(k)]
        if cuda.get("pinned_host_bytes"):
            flags.append("pinned")
        if cuda.get("cache_policy"):
            flags.append(cuda["cache_policy"])
        if cuda.get("key_tile"):
            flags.append(f"key_tile={cuda['key_tile']}")
        lines.append(f"| {r['label']} | {r['effective_path']} | {cuda.get('gemm', '-')} | {', '.join(flags) or '-'} | "
                     f"{cuda.get('kv_blocks', 0)} | {r['ffn_bits']} | {t['first']['ms']:.2f} | "
                     f"{t['warmup']} + {t['repeats']} | {duration} | {movement[0]} | {movement[1]} | {speed} |")
    lines += ["", "| Replay | Tensor | Elements | Max abs | Relative L2 | Exceedances | First index |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        for name, e in r.get("errors", {}).items():
            first = e["first_excess_index"]
            lines.append(f"| {r['label']} | {name} | {e['elements']} | {e['max_abs']:.6g} | "
                         f"{e['relative_l2']:.6g} | {e['exceedances']} | {first if first is not None else '-'} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extract-frames", action="store_true", help="use Pillow to save lossless RGB frames")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "frames" if args.extract_frames else None
    baseline = load(args.baseline, "baseline", output)
    report = {"identity": baseline[0], "baseline": baseline[2], "candidates": []}
    for i, path in enumerate(args.candidate, 1):
        report["candidates"].append(compare(baseline, load(path, f"candidate-{i}", output)))
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    markdown = table([report["baseline"], *report["candidates"]])
    (args.out / "comparison.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
