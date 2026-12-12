"""Record one fixed Korean line, raw logits, codec IDs and PCM from the Qwen3-TTS Python model."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import wave


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("models/tts-ko"))
    p.add_argument("--output", type=Path, default=Path("build/reference-tts"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="float32")
    p.add_argument("--worker-commit")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input", default="비가 그쳤어요. 이제 출발합니다.")
    p.add_argument("--instructions", default="차분하게 읽어 주세요.")
    args = p.parse_args()
    if not 0 < len(args.input.strip()) <= 420 or not 0 <= args.seed < 2**31:
        p.error("use a single 1..420 character segment and a nonnegative int32 seed")
    base = Path(__file__).resolve().parents[1]
    manifest = json.loads((base / "configs/manifests/tts-ko.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = args.root / entry["path"]
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Unverified file: {entry['path']}")

    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    if args.device.startswith("cuda") and dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        p.error("the BF16 reference needs a GPU with native BF16 support")
    model = Qwen3TTSModel.from_pretrained(str(args.root.resolve()), device_map=args.device, dtype=dtype,
                                         attn_implementation="sdpa", local_files_only=True)
    trace = []
    codes = []

    def record(module, inputs, output):
        # Talker and all 15 predictor heads run in temporal order. Keep only two fixed frames.
        if len(trace) < 32:
            trace.append(output[0, -1].detach().float().cpu().numpy())

    original = model.model.speech_tokenizer.decode

    def capture(audio, *xs, **kwargs):
        codes.extend(audio[0]["audio_codes"].detach().cpu().tolist())
        return original(audio, *xs, **kwargs)

    talker = model.model.talker
    handles = [layer.register_forward_hook(record)
               for layer in [talker.codec_head, *talker.code_predictor.lm_head]]
    model.model.speech_tokenizer.decode = capture
    try:
        waves, sr = model.generate_custom_voice(text=args.input, language="Korean", speaker="Sohee",
                                                instruct=args.instructions.strip())
    finally:
        model.model.speech_tokenizer.decode = original
        for handle in handles:
            handle.remove()
    signal = np.asarray(waves[0], dtype="<f4").reshape(-1)
    if sr != 24000 or len(signal) != len(codes) * 1920 or not np.isfinite(signal).all():
        raise ValueError("invalid Python TTS output")
    if [len(x) for x in trace] != ([3072] + [2048] * 15) * 2:
        raise ValueError("unexpected codec head order")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    np.concatenate(trace).astype("<f4").tofile(out / "scores.f32")
    signal.tofile(out / "wave.f32")
    with wave.open(str(out / "line.wav"), "wb") as f:
        f.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        f.writeframes((signal.clip(-1, 1) * 32767).astype("<i2").tobytes())
    fields = dict(input=args.input, instructions=args.instructions, voice="Sohee", language="ko", seed=args.seed)
    result = {
        "repo": manifest["repo"], "revision": manifest["revision"], "worker_commit": args.worker_commit,
        "fields": fields, "codes": codes, "device": args.device, "dtype": args.dtype,
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "qwen-tts", "transformers")},
        "python": platform.python_version(), "python_sha256": digest(Path(sys.executable)),
        "input_sha256": hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest(),
        "files": {key: digest(out / key) for key in ("line.wav", "scores.f32", "wave.f32")},
        "shapes": {"scores": [2, 3072 + 15 * 2048], "wave": [len(signal)]},
    }
    (out / "reference.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(signal), "frames": len(codes), "revision": manifest["revision"]}))


if __name__ == "__main__":
    main()
