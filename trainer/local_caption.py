"""Optional, offline greedy ViT-GPT2 drafts. No implicit network requests."""
from functools import lru_cache
import json
import os
from threading import RLock

from PIL import Image

from download_caption_model import MODEL, FILES, valid


class LocalCaptioner:
    def __init__(self, device="auto", profile=None):
        import onnxruntime as ort
        if not all(valid(MODEL / name.split("/")[-1], digest) for name, digest in FILES.items()):
            raise ValueError("Run python download_caption_model.py first / 请先安装标注模型")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.log_severity_level = 3
        if profile:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile)
        providers = ["CPUExecutionProvider"]
        if device != "cpu":
            for provider in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if provider in ort.get_available_providers():
                    options.enable_mem_pattern = False
                    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    providers.insert(0, (provider, {"device_id": int(os.getenv("PHOTO_AGENT_GPU_ID", "0"))}))
                    break
        def session(name, backend):
            return ort.InferenceSession(str(MODEL / f"{name}.onnx"),
                                        sess_options=options, providers=backend)
        self.encoder = session("encoder_model_fp16", providers)
        self.decoder = session("decoder_model_quantized", ["CPUExecutionProvider"])
        self.provider = self.encoder.get_providers()[0]
        self.vocab = {v: k for k, v in json.loads((MODEL / "vocab.json").read_text("utf-8")).items()}
        # Reverse the byte-to-Unicode mapping used by the GPT-2 BPE vocabulary.
        direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
        extra = [b for b in range(256) if b not in direct]
        self.bytes = {chr(b): b for b in direct}
        self.bytes.update({chr(256 + i): b for i, b in enumerate(extra)})

    def __call__(self, path):
        import numpy as np
        with Image.open(path) as source:
            thumb = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        x = np.asarray(thumb, dtype=np.float32) / 127.5 - 1
        features = self.encoder.run(["last_hidden_state"], {"pixel_values": x.transpose(2, 0, 1)[None]})[0]
        ids = [50256]
        for _ in range(32):
            logits = self.decoder.run(["logits"], {"input_ids": np.array([ids], dtype=np.int64),
                                                    "encoder_hidden_states": features})[0]
            token = int(logits[0, -1].argmax())
            if token == 50256:
                break
            ids.append(token)
        text = "".join(self.vocab[i] for i in ids[1:])
        return " ".join(bytes(self.bytes[c] for c in text).decode("utf-8", "replace").split())


_LOCK = RLock()


@lru_cache(maxsize=1)
def _model(device):
    return LocalCaptioner(device)


def caption(path):
    with _LOCK:
        device = os.environ.get("PHOTO_AGENT_CAPTION_DEVICE", "auto")
        try:
            model = _model(device)
            return model(path), model.provider
        except (ValueError, ImportError):
            raise
        except Exception:
            if device == "cpu":
                raise
            model = _model("cpu")
            return model(path), model.provider


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        try:
            text, backend = caption(json.loads(line))
            print(json.dumps([text, backend]), flush=True)
        except Exception as error:
            print(json.dumps(["", str(error)[:250]]), flush=True)
