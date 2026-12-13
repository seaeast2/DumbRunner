"""Offline SkyReels reference for the pinned video worker environment.

Use the worker's requirements-gpu.txt (torch 2.8.0, diffusers 0.36.0,
transformers 4.57.3) and a verified local skyreels-i2v snapshot.
--noise-only needs numpy only. --worker uses the Worker's CPU generator,
native BF16 and tiled FP32 VAE. The default comparison uses the C++ noise,
FP32 and full-frame spatial VAE; these are distinct profiles.
--native-replay DIR checks every saved THWC value from skyreels_test.
Use --reference DIR to compare previously saved Python outputs without
loading the model again. Pass --all-steps to both producers for all 30.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import warnings

import numpy as np

MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "manifests" / "skyreels-i2v.json"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def initial(seed, shape):
    rng = np.random.RandomState(seed)
    uniform = (rng.randint(0, 2 ** 32, size=np.prod(shape), dtype=np.uint32).astype(np.float64) + .5) / 2 ** 32
    radius = np.sqrt(-2 * np.log(uniform[::2]))
    angle = 2 * np.pi * uniform[1::2]
    return np.stack((radius*np.cos(angle), radius*np.sin(angle)), axis=1).astype("<f4").reshape(shape)


def sample(arr):
    return {"shape": list(arr.shape), "values": arr.reshape(-1)[:8].tolist(),
            "sha256": hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()}


def native_samples(path, report, keys=("initial", "1", "15", "30")):
    native = json.loads(path.read_text(encoding="utf-8-sig"))
    if "cases" in native:
        # Accept a single-clip benchmark or a speech → image → video demo.
        clips = [case["result"] for case in native["cases"]
                 if case.get("result", {}).get("kind") == "video" and "failure" not in case]
        if len(clips) != 1 or native.get("input_sha256") != report["input_sha256"]:
            raise ValueError("Expected one successful clip with the same source image")
        native = clips[0]
    w, h = report["size"]
    expected = {"kind": "video", "revision": report["revision"], "precision": "fp32",
                "width": w, "height": h, "seed": report["seed"], "fps": report["fps"],
                "frames": report["output_frames"], "inference_frames": report["inference_frames"],
                "latent_shape_thwc": report["initial"]["shape"], "steps": 30,
                "scheduler": "UniPC-bh2", "flow_shift": 5, "guidance": 5}
    identity = ("input_sha256", "prompt_sha256", "duration_ms")
    if any(key in native for key in identity):
        expected.update({key: report[key] for key in identity})
        report["native_identity"] = "settings_and_inputs"
    else:
        # Older native builds emitted the model parameters and latent samples only.
        warnings.warn("Legacy metadata lacks source and prompt hashes. Only settings can be verified.")
        report["native_identity"] = "settings_only"
    for key, value in expected.items():
        if native.get(key) != value:
            raise ValueError(f"Native metadata mismatch for {key}")
    samples = {}
    for key in keys:
        values = np.asarray(native["latent_samples"][key], dtype=np.float64)
        if values.shape != (8,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid native latent samples for {key}")
        samples[key] = values
    if not np.allclose(samples["initial"], report["initial"]["values"], atol=1e-7, rtol=1e-6):
        raise ValueError("Initial native noise differs")
    report["native_metadata_sha256"] = digest(path)
    return samples


def errors(actual, expected):
    """Bound temporary storage when comparing 4-second RGB or latent arrays."""
    if actual.shape != expected.shape or not actual.size:
        raise ValueError("Cannot compare arrays of different or empty shapes")
    left, right = actual.reshape(-1), expected.reshape(-1)
    maximum = absolute = squared = norm = 0.0
    failures = 0
    first = None
    chunk = 1 << 18
    for start in range(0, left.size, chunk):
        ref = right[start:start+chunk].astype(np.float64)
        delta = np.abs(left[start:start+chunk].astype(np.float64) - ref)
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite comparison")
        exceeds = delta > 1e-5 + 1e-4 * np.abs(ref)
        if first is None and exceeds.any():
            first = start + int(np.argmax(exceeds))
        failures += int(np.count_nonzero(exceeds))
        maximum = max(maximum, float(delta.max()))
        absolute += float(delta.sum())
        squared += float(np.sum(delta * delta))
        norm += float(np.sum(ref * ref))
    return {"max_abs": maximum, "mean_abs": absolute / left.size,
            "relative_l2": squared**.5 / max(1e-12, norm**.5), "elements": int(left.size),
            "exceedances": failures, "first_excess": first,
            "first_excess_index": None if first is None else list(map(int, np.unravel_index(first, actual.shape)))}


def checked_raw(path, shape, dtype, sha):
    if path.stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize or digest(path) != sha:
        raise ValueError(f"Invalid file size or SHA-256 for {path.name}")
    return np.memmap(path, mode="r", dtype=dtype, shape=tuple(shape))


def replay_metadata(folder, report, all_steps):
    path = folder / "report.json"
    meta = json.loads(path.read_text(encoding="utf-8-sig"))
    if (meta.get("status") != "complete" or meta.get("mode") not in ("step", "full")
            or meta.get("conditioning") != "image" or meta["manifest_sha256"] != digest(MANIFEST)):
        raise ValueError("Expected a completed image-conditioned step or full replay of the pinned model")
    if all_steps and not meta.get("all_steps"):
        raise ValueError("--all-steps requires matching native checkpoints")
    keys = ["initial", "1"]
    if meta["mode"] == "full":
        keys += list(map(str, range(2, 31))) if all_steps else ["15", "30"]
    native_samples(path, report, keys)
    if report["native_identity"] != "settings_and_inputs":
        raise ValueError("Replay needs source and prompt hashes")
    return meta, keys


def compare_replay(folder, reference, report, all_steps):
    if report["profile"] != "fp32" or report.get("noise_only"):
        raise ValueError("Expected the full FP32 Python reference")
    meta, keys = replay_metadata(folder, report, all_steps)
    shape = report["initial"]["shape"]
    comparison = {"mode": meta["mode"], "ffn_bits": meta["ffn_bits"], "latent_errors": {},
                  "same_padded_rgb": report["padded_sha256"] == meta["padded_sha256"]}
    for key in keys:
        info = meta["tensors"][key]
        if info["elements"] != int(np.prod(shape)) or report[key]["shape"] != shape:
            raise ValueError(f"Shape changed at {key}")
        actual = checked_raw(folder / f"{key}.f32", shape, "<f4", info["sha256"])
        filename = "initial.npy" if key == "initial" else f"latent-{key}.npy"
        expected = np.load(reference / filename, mmap_mode="r", allow_pickle=False)
        if (expected.dtype != np.dtype("<f4") or list(expected.shape) != shape
                or sample(expected)["sha256"] != report[key]["sha256"]):
            raise ValueError(f"Invalid Python checkpoint {key}")
        metric = errors(actual, expected)
        if key == "initial" and metric["exceedances"]:
            raise ValueError("Full initial noise differs")
        comparison["latent_errors"][key] = metric
    comparison["within_relative_l2"] = all(row["relative_l2"] <= .001
                                            for row in comparison["latent_errors"].values())
    if "rgb" in meta:
        width, height = report["size"]
        shape = (report["output_frames"], height, width, 3)
        actual = checked_raw(folder / "video.rgb", shape, "u1", meta["rgb"]["sha256"])
        expected = checked_raw(reference / "reference.rgb", shape, "u1", report["output_sha256"])
        comparison["rgb_errors"] = errors(actual, expected)
    return comparison


def generate(args, manifest, report, noise, count, native):
    import torch
    from PIL import Image, ImageOps
    from diffusers import AutoencoderKLWan, SkyReelsV2ImageToVideoPipeline, UniPCMultistepScheduler

    report["versions"] = {lib: importlib.metadata.version(lib) for lib in
                          ("torch", "diffusers", "transformers", "numpy", "pillow")}
    if report["versions"]["diffusers"] != "0.36.0":
        raise ValueError("Use Worker diffusers==0.36.0 for the same UniPC sigma sequence")
    if args.worker and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Worker comparison requires native CUDA BF16")
    if args.worker and args.device != "cuda":
        raise ValueError("--worker requires --device cuda")
    for item in manifest["files"]:
        path = args.model / item["path"]
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError("unverified SkyReels component " + item["path"])
    dtype = torch.bfloat16 if args.worker else torch.float32
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", local_files_only=True,
                                           use_safetensors=True, torch_dtype=torch.float32)
    if args.worker:
        vae.enable_tiling()
    pipe = SkyReelsV2ImageToVideoPipeline.from_pretrained(
        args.model, vae=vae, local_files_only=True, use_safetensors=True, torch_dtype=dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=5.)
    if args.device == "cuda":
        pipe.enable_sequential_cpu_offload()
        torch.cuda.reset_peak_memory_stats()
        report["gpu"] = torch.cuda.get_device_name()
    else:
        pipe.to("cpu")

    w, h = report["size"]
    with Image.open(args.image) as source:
        image = ImageOps.pad(source.convert("RGB"), (w, h))
    report["padded_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    report["embeddings"] = {}

    def inspect(key, array):
        report["embeddings"][key] = sample(array.detach().float().cpu().numpy())

    # Keep the original FP32 random sample. The transformer's pre-hook sees
    # the concatenated input after the Worker's BF16 cast.
    prepare_latents = pipe.prepare_latents

    def capture_latents(*positional, **named):
        latents, condition = prepare_latents(*positional, **named)
        actual = latents[0].permute(1, 2, 3, 0).detach().float().cpu().numpy()
        if args.worker:
            report["initial"] = sample(actual)
            np.save(args.out / "initial.npy", actual)
        elif not np.array_equal(actual, noise):
            raise ValueError("The pipeline changed the supplied initial noise")
        return latents, condition

    pipe.prepare_latents = capture_latents

    def trace(_module, _input, kw):
        if report["embeddings"]:
            return
        tensor = kw["hidden_states"]
        inspect("transformer_input", tensor[:, :16])
        inspect("condition", tensor[:, 16:])
        inspect("text", kw["encoder_hidden_states"])
        inspect("image", kw["encoder_hidden_states_image"])

    def step(_pipe, idx, _t, tensors):
        if args.all_steps or idx + 1 in (1, 15, 30):
            arr = tensors["latents"][0].permute(1, 2, 3, 0).detach().float().cpu().numpy()
            report[str(idx+1)] = sample(arr)
            np.save(args.out / f"latent-{idx+1}.npy", arr)
        return tensors

    hook = pipe.transformer.register_forward_pre_hook(trace, with_kwargs=True)
    start = time.perf_counter()
    latents = None if args.worker else torch.from_numpy(noise).permute(3, 0, 1, 2)[None].contiguous()
    try:
        with torch.inference_mode():
            frames = pipe(image=image, prompt=args.prompt, width=w, height=h,
                          num_frames=report["inference_frames"], num_inference_steps=30,
                          guidance_scale=5., generator=torch.Generator(device="cpu").manual_seed(args.seed),
                          latents=latents, output_type="np", callback_on_step_end=step).frames[0]
    finally:
        hook.remove()
        del pipe.prepare_latents
    report["inference_seconds"] = time.perf_counter() - start
    report["sigmas"] = pipe.scheduler.sigmas.tolist()
    report["timesteps"] = pipe.scheduler.timesteps.tolist()
    if args.device == "cuda":
        report["peak_vram"] = torch.cuda.max_memory_allocated()
    if len(frames) != report["inference_frames"]:
        raise ValueError("incorrect frame count")
    path = args.out / "reference.rgb"
    with path.open("wb") as stream:
        for frame in frames[:count]:
            if frame.shape != (h, w, 3) or not np.isfinite(frame).all():
                raise ValueError("invalid decoded frame")
            stream.write(np.rint(np.clip(frame, 0, 1)*255).astype(np.uint8).tobytes())
    report["output_sha256"] = digest(path)
    if native:
        errors = {}
        for key in ("initial", "1", "15", "30"):
            expected = np.array(report[key]["values"])
            delta = native[key] - expected
            errors[key] = {"max_abs": float(np.abs(delta).max()),
                           "relative_l2": float(np.linalg.norm(delta)/max(np.linalg.norm(expected), 1e-12))}
        report["sample_errors"] = errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--prompt", default="The train slowly moves to the right. Fixed camera.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", choices=("960x544", "544x960", "544x544"), default="544x544")
    ap.add_argument("--duration-ms", type=int, default=250)
    ap.add_argument("--noise-only", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--native-metadata", type=Path, help="DumbRunner CLI metadata or one-clip benchmark JSON")
    source.add_argument("--native-replay", type=Path, help="skyreels_test step/full replay directory")
    ap.add_argument("--reference", type=Path, help="existing Python FP32 reference directory for offline comparison")
    ap.add_argument("--all-steps", action="store_true", help="retain and compare every diffusion step")
    ap.add_argument("--worker-revision", help="Worker git commit used for this reference")
    args = ap.parse_args()
    if args.reference:
        if not args.native_replay or args.worker or args.noise_only or args.model or args.image:
            ap.error("--reference requires --native-replay and no model generation options")
        path = args.reference / "reference.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        comparison = compare_replay(args.native_replay, args.reference, report, args.all_steps)
        comparison["reference_sha256"] = digest(path)
        comparison["native_metadata_sha256"] = report["native_metadata_sha256"]
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "comparison.json").open("x", encoding="utf-8") as dest:
            json.dump(comparison, dest, indent=2)
        return
    if args.native_replay and (args.worker or args.noise_only):
        ap.error("--native-replay needs a full FP32 reference")
    args.prompt = args.prompt.strip()
    if not 1 <= len(args.prompt) <= 8000 or "\0" in args.prompt:
        ap.error("expected a nonblank motion prompt up to 8000 characters")
    if args.native_metadata and not args.image:
        ap.error("--native-metadata requires --image for checking the source")
    if not (250 <= args.duration_ms <= 4000 and 0 <= args.seed < 2**31):
        ap.error("duration or seed out of range")
    if not args.noise_only and not (args.image and args.model):
        ap.error("provide --image and --model or --noise-only")
    if args.worker and (args.noise_only or args.native_metadata):
        ap.error("Worker uses a different initial noise stream")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    w, h = map(int, args.size.split("x"))
    n = (args.duration_ms * 24 + 999) // 1000
    frames = max(9, 4*((n + 2)//4) + 1)
    count = round(args.duration_ms * 24 / 1000)
    report = {"model": manifest["repo"], "revision": manifest["revision"],
              "worker_revision": args.worker_revision, "size": [w, h], "fps": 24,
              "duration_ms": args.duration_ms,
              "inference_frames": frames, "output_frames": count, "seed": args.seed,
              "profile": "worker-bf16" if args.worker else "fp32", "noise_only": args.noise_only,
              "device": "cpu" if args.noise_only else args.device}
    noise = None
    if not args.worker:
        noise = initial(args.seed, ((frames - 1)//4 + 1, h//8, w//8, 16))
        report["initial"] = sample(noise)
        np.save(args.out / "initial.npy", noise)
    if args.image:
        report["input_sha256"] = digest(args.image)
        report["prompt_sha256"] = hashlib.sha256(args.prompt.encode()).hexdigest()
    if args.native_replay:
        replay_metadata(args.native_replay, report, args.all_steps)
    native = native_samples(args.native_metadata, report) if args.native_metadata else None
    if native:
        report["initial_sample_max_abs"] = float(np.abs(native["initial"] - report["initial"]["values"]).max())
    if not args.noise_only:
        generate(args, manifest, report, noise, count, native)
    if args.native_replay:
        report["full_comparison"] = compare_replay(args.native_replay, args.out, report, args.all_steps)
    (args.out / "reference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
