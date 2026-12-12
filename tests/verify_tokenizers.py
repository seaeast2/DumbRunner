"""Offline tokenizer regression check using Python 3.10+ and tokenizers==0.23.3.

Place tokenizer.json from each official model repository in build/gguf-reference
under the short names below. The script downloads nothing, checks the input
hashes, and writes only temporary tokenizer-only GGUF files.

    python tests/verify_tokenizers.py build/ninja-cpu/gguf_test.exe

qwen2.json      https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer.json
qwen35.json     https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/tokenizer.json
ministral.json  https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/blob/main/tokenizer.json
"""

import argparse
import hashlib
import json
import random
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

HASHES = {
    "qwen2": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "qwen35": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "ministral": "99cf274236c60277fcfad861a5a1007518687ad06ba8938760f50b55ffa0b1ef",
}


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def strings(values):
    return struct.pack("<IIQ", 9, 8, len(values)) + b"".join(map(string, values))


def write_fixture(path, name, raw):
    # The C++ side reads only GGUF metadata. The independent reference engine
    # below runs the original JSON with its own normalization, regex and BPE.
    vocab = {index: text for text, index in raw["model"]["vocab"].items()}
    added = {item["id"]: item["content"] for item in raw["added_tokens"]}
    vocab.update(added)
    tokens = [vocab.get(i, f"UNUSED_{i}") for i in range(max(vocab) + 1)]
    kinds = [3 if i in added else 1 for i in range(len(tokens))]
    merges = [" ".join(p) if isinstance(p, list) else p for p in raw["model"]["merges"]]
    qwen = name.startswith("qwen")
    fields = {
        "general.architecture": struct.pack("<I", 8) + string(name if qwen else "mistral3"),
        "tokenizer.ggml.pre": struct.pack("<I", 8) + string(name if qwen else "tekken"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("gpt2"),
        "tokenizer.ggml.tokens": strings(tokens),
        "tokenizer.ggml.token_type": struct.pack(f"<IIQ{len(kinds)}i", 9, 5, len(kinds), *kinds),
        "tokenizer.ggml.merges": strings(merges),
        "tokenizer.ggml.bos_token_id": struct.pack("<II", 4, tokens.index("<|endoftext|>" if qwen else "<s>")),
        "tokenizer.ggml.eos_token_id": struct.pack("<II", 4, tokens.index("<|im_end|>" if qwen else "</s>")),
    }
    with path.open("wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields)))
        for key, value in fields.items():
            out.write(string(key) + value)


def cases(name, tokenizer, rng):
    corpus = [
        "안녕하세요! 오늘 기분은 어떤가요?", "가나다 ABCdefGHijklmn 1234567 123,456.00",
        "🙂 😘 \n©  o_O\n\n  \t\t", "Hello, world!", "Hello    World\r\nGreat   ",
        "日本語 こんにちは! Здравствуйте!", "I've been here. I'll be here. I'd be here.",
        "e\u0301 콩 가", "J\u0301l", "foo bar      ", "ABC123_abc  A2B", "it’s a shame",
    ]
    alphabet = "가나다라마바사!오늘은?첫번째 12345 한글 테스트\n\n\r\t카페! 🙂 🍳 ❤ :_.一二三 helloWORLDaAzZ \" I'm "
    corpus.extend("".join(rng.choices(alphabet, k=rng.randint(1, 60))) for _ in range(120))
    for text in corpus:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        mode = "p" if tokenizer.decode(ids, skip_special_tokens=False) == text else "n"
        yield mode, text, ids

    # Explicit system message. The test intentionally avoids tool calls and
    # vendor-specific default system messages that can depend on today's date.
    for user in ("안녕하세요", "Hello world!", "1 + 1 = ?"):
        if name == "ministral":
            chat = f"<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT][INST]{user}[/INST]"
        else:
            chat = ("<|im_start|>system\nYou are helpful.<|im_end|>\n"
                    f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
            if name == "qwen35":
                chat += "<think>\n\n</think>\n\n"
        ids = tokenizer.encode(chat, add_special_tokens=False).ids
        yield "c", user, ids
        yield "s", chat, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="built gguf_test.exe")
    parser.add_argument("--dir", type=Path, default=Path("build/gguf-reference"))
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    rng = random.Random(233)
    with TemporaryDirectory() as tmp:
        for name, expected in HASHES.items():
            source = args.dir / (name + ".json")
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"{source} differs from the pinned tokenizer fixture")
            print(f"{name}: ", end="", flush=True)
            write_fixture(Path(tmp) / "fixture.gguf", name, json.loads(data))
            tokenizer = Tokenizer.from_file(str(source))
            inputs = "".join(
                f"{mode} {text.encode().hex()} {' '.join(map(str, ids))}\n"
                for mode, text, ids in cases(name, tokenizer, rng)
            )
            subprocess.run([exe, "--check-tokenizer", "fixture.gguf"], cwd=tmp,
                           input=inputs.encode("ascii"), check=True)


if __name__ == "__main__":
    main()
