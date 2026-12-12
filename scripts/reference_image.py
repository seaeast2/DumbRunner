"""Offline FP32 SD1.5 comparison. Requires torch, transformers, diffusers, numpy and Pillow.

py scripts/reference_image.py --out build/sd-reference --exe build/ninja-cuda-generation/diffusion_test.exe --device cuda
Use --steps 24 --width 512 --height 512 for the complete development profile.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/manifests/sd15-dev.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    spec = json.loads(MANIFEST.read_text("utf-8-sig"))
    for file in spec["files"]:
        path = root / file["path"]
        if path.stat().st_size != file["bytes"] or digest(path) != file["sha256"]:
            raise ValueError(f"wrong SD1.5 component {path}")
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "models/sd15-dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exe", type=Path, help="Optional diffusion_test.exe for native comparison")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Native backend")
    parser.add_argument("--reference-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, choices=range(1, 25), default=1)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--vae-tile", type=int, choices=(0, 16, 32, 48, 64), default=0,
                        help="Optional native decode tile width in latent pixels, with 25%% overlap")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="A yellow train on the left, empty track to the right, small station after rain")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--noise", type=Path, help="Saved HWC little-endian float32 latent noise")
    args = parser.parse_args()
    if any(n < 64 or n % 64 or n > 1024 for n in [args.width, args.height]):
        parser.error("use multiples of 64 between 64 and 1024")
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTokenizer, CLIPTextModel
    from PIL import Image

    root, out = args.root, args.out
    spec = verify(root)
    out.mkdir(parents=True, exist_ok=True)
    device = args.reference_device
    torch.set_grad_enabled(False)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    report = {
        "repo": spec["repo"], "revision": spec["revision"], "manifest_sha256": digest(MANIFEST),
        "precision": "fp32", "reference_device": device,
        "libraries": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "diffusers")},
        "tensors": {},
    }
    request = {k: getattr(args, k) for k in
               ("prompt", "negative_prompt", "width", "height", "steps", "seed", "device", "vae_tile")}
    start = time.monotonic()

    def record(name, tensor):
        array = tensor[0].detach().cpu().numpy()
        if tensor.ndim == 4:
            array = array.transpose(1, 2, 0)
        else:
            array = array[None]
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite {name}")
        path = out / f"{name}.f32"
        array.astype("<f4").tofile(path)
        report["tensors"][name] = {
            "shape": list(array.shape), "sha256": digest(path), "first": array.flat[:8].tolist(),
        }

    model_args = {"local_files_only": True, "use_safetensors": True, "torch_dtype": torch.float32}
    tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(root / "text_encoder", **model_args).eval().to(device)
    request["tokens"] = {}
    contexts = []
    for name, key in (("negative", "negative_prompt"), ("positive", "prompt")):
        ids = tokenizer(request[key], return_tensors="pt", max_length=77, padding="max_length", truncation=True).input_ids
        request["tokens"][key] = ids[0].tolist()
        contexts.append(encoder(ids.to(device))[0])
        record(name, contexts[-1])
    del encoder
    (out / "request.json").write_text(json.dumps(request, indent=2), "utf-8")
    report["request_sha256"] = digest(out / "request.json")

    h, w = args.height // 8, args.width // 8
    if args.noise:
        noise = torch.from_numpy(np.fromfile(args.noise, dtype="<f4").reshape(1, h, w, 4)).permute(0, 3, 1, 2)
    else:
        noise = torch.randn((1, 4, h, w), generator=torch.Generator().manual_seed(args.seed))
    record("noise", noise)
    betas = torch.linspace(math.sqrt(0.00085), math.sqrt(0.012), 1000, dtype=torch.float64).square()
    ac = (1.0 - betas).cumprod(0)
    logs = ((1.0 - ac) / ac).sqrt().log().float()
    ts = torch.linspace(999, 0, args.steps)
    frac = ts - ts.floor()
    sigma = ((1 - frac) * logs[ts.floor().long()] + frac * logs[ts.ceil().long()]).exp()
    sigma = torch.cat((sigma, torch.zeros(1)))
    report["sigmas"] = sigma.tolist()
    report["timesteps"] = []
    x = noise.to(device) * (1.0 + sigma[0].square()).sqrt()
    unet = UNet2DConditionModel.from_pretrained(root / "unet", **model_args).eval().to(device)
    for i, s in enumerate(sigma[:-1]):
        timestep = int((logs - s.log()).abs().argmin())
        report["timesteps"].append(timestep)
        model_input = x / (1.0 + s.square()).sqrt()
        negative, positive = [unet(model_input, timestep, encoder_hidden_states=c).sample for c in contexts]
        if i == 0:
            record("eps_negative", negative)
            record("eps_positive", positive)
        x = x + (sigma[i + 1] - s) * (negative + 6.0 * (positive - negative))
        record(f"latent_{i + 1}", x)
    del unet
    vae = AutoencoderKL.from_pretrained(root / "vae", **model_args).eval().to(device)
    decoded = vae.decode(x / 0.18215).sample
    record("decoded", decoded)
    pixels = ((decoded[0] + 1.0) * 127.5).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()
    Image.fromarray(pixels).save(out / "reference.png")
    report["png_sha256"] = digest(out / "reference.png")
    report["reference_seconds"] = time.monotonic() - start
    del vae
    if device == "cuda":
        torch.cuda.empty_cache()
    (out / "reference.json").write_text(json.dumps(report, indent=2), "utf-8")

    if args.exe:
        start = time.monotonic()
        subprocess.run([args.exe, root, out], check=True)
        report["native_seconds"] = time.monotonic() - start
        report["native_exe_sha256"] = digest(args.exe)
        report["native"] = json.loads((out / "native.json").read_text("utf-8"))
        raw = np.fromfile(out / "native.rgb", dtype=np.uint8).reshape(pixels.shape)
        Image.fromarray(raw).save(out / "native.png")
        report["native_png_sha256"] = digest(out / "native.png")
        rgb_error = np.abs(raw.astype(float) - pixels)
        report["rgb_mae"] = float(rgb_error.mean())
        if args.vae_tile:
            stride = args.vae_tile * 6
            y, x = np.indices((h * 8, w * 8))
            overlap = ((x >= stride) & (x % stride < args.vae_tile * 2)) | ((y >= stride) & (y % stride < args.vae_tile * 2))
            if overlap.any():
                report["overlap_rgb_mae"] = float(rgb_error[overlap].mean())
        report["first_outside_unit_tolerance"] = None
        for name, data in report["tensors"].items():
            ref = np.fromfile(out / f"{name}.f32", dtype="<f4").astype(float)
            actual = np.fromfile(out / f"native_{name}.f32", dtype="<f4").astype(float)
            if actual.shape != ref.shape or not np.isfinite(actual).all():
                raise ValueError(f"invalid native output {name}")
            diff = np.abs(actual - ref)
            data["max_abs"] = float(diff.max())
            data["relative_l2"] = float(np.linalg.norm(diff) / max(1e-20, np.linalg.norm(ref)))
            if report["first_outside_unit_tolerance"] is None and np.any(diff > 1e-5 + 1e-4 * np.abs(ref)):
                report["first_outside_unit_tolerance"] = name
        (out / "comparison.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
