"""Explicit one-time caption model setup. Does not run during preparation."""
import hashlib
from pathlib import Path
import tempfile
import urllib.request
import shutil

BASE = "https://huggingface.co/Xenova/vit-gpt2-image-captioning/resolve/077550ae0729f9af280c9d885ea9b0380fc8e815/"
FILES = {
    "vocab.json": "3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7",
    "onnx/encoder_model_fp16.onnx": "f2197ca11cce09e3aca7bc3d83add32aa6757ab89fc51bd25c7dd106b9a0a38e",
    "onnx/decoder_model_quantized.onnx": "4cd3a527b1acd9893dec2ef8f02b5e759c0365e365976a2f44313c6095a8a256",
}
MODEL = Path(__file__).resolve().parent / "models" / "vit-gpt2"


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def download():
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = MODEL / Path(name).name
        if valid(path, digest):
            continue
        if path.exists():
            raise ValueError(f"Unexpected file, move it aside before retrying: {path}")
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=MODEL) as d:
            temp = Path(d) / path.name
            with urllib.request.urlopen(BASE + name, timeout=90) as source, temp.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if not valid(temp, digest):
                raise ValueError(f"Checksum failed: {name}")
            temp.replace(path)
    print("Caption model verified.")


if __name__ == "__main__":
    download()
