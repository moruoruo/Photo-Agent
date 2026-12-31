"""Generate caption drafts from exported pixels, after inheritance and cropping."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import memory


def warnings(body):
    flags = []
    if not body.strip() or "style photo" in body.lower():
        flags.append("模板 / template")
    if re.search(r"[\u3400-\u9fff]", body):
        flags.append("中文 / check tokenizer")
    if re.search(r"\b(cinematic|moody|teal and orange|color grading|masterpiece)\b", body, re.I):
        flags.append("风格词 / style term")
    return flags


def local(paths):
    # Isolate native drivers. A process crash retries only unfinished items on CPU.
    index = 0
    for device in (os.getenv("PHOTO_AGENT_CAPTION_DEVICE", "auto"), "cpu"):
        if index >= len(paths):
            break
        env = dict(os.environ, PHOTO_AGENT_CAPTION_DEVICE=device, PYTHONUTF8="1")
        with subprocess.Popen([sys.executable, "-m", "trainer.local_caption"], env=env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8", cwd=Path(__file__).resolve().parents[1]) as proc:
            try:
                while index < len(paths):
                    print(json.dumps(str(paths[index])), file=proc.stdin, flush=True)
                    line = proc.stdout.readline()
                    if not line:
                        break
                    text, backend = json.loads(line)
                    if not text:
                        raise ValueError(backend)
                    index += 1
                    yield text, backend
            except BrokenPipeError:
                pass
            finally:
                proc.terminate()
    if index < len(paths):
        raise RuntimeError("Local model could not start / 本地模型不可用")


def online(path, service):
    import httpx
    url = service.get("api_base", "https://api.deepseek.com/v1").rstrip("/")
    payload = base64.b64encode(path.read_bytes()).decode()
    result = httpx.post(url + "/chat/completions", timeout=60,
        headers={"Authorization": "Bearer " + service["api_key"]},
        json={"model": service.get("vision_model", "deepseek-vl2"), "max_tokens": 96,
              "messages": [{"role": "user", "content": [
                  {"type": "text", "text": "One concise English caption. Only visible subjects, objects and setting. No ratings or stylistic judgments."},
                  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + payload}}
              ]}]})
    result.raise_for_status()
    return " ".join(result.json()["choices"][0]["message"]["content"].split()), "online"


def online_limit(count):
    return min(count, 500, max(30, count // 10))


def prepare(items, trigger, method, service, notices, step):
    pending = []
    for item in items:
        src = item.pop("source_record")
        frame = item["framing"]
        prior = src.get("prior")
        item.update(digest=src.get("digest"), override=src.get("override", ""))
        frame.update(anchor=src["anchor"], status="unreviewed", caption_source="template")
        if method == "trigger":
            Path(item["txt_path"]).write_text(trigger, encoding="utf-8")
            frame["caption_source"] = "trigger"
        elif prior:
            box = memory.geometry(frame)
            versions = prior.get("versions", {})
            body = versions.get(box, prior["body"])
            frame["status"] = "clean" if box == prior["box"] or box in versions else "stale_crop"
            frame["caption_source"] = "history"
            Path(item["txt_path"]).write_text(f"{trigger}, {body}", encoding="utf-8")
        elif method != "template":
            pending.append(item)
    if method == "online":
        limit = online_limit(len(pending))
        if limit < len(pending):
            notices.append(f"Online sample / 在线抽样 {limit}/{len(pending)} · 未抽取 {len(pending)-limit} 张保留模板")
        pending = pending[:limit]
    if not pending:
        return
    paths = [Path(x["img_path"]).resolve() for x in pending]
    try:
        results = local(paths) if method == "local" else (online(path, service) for path in paths)
        for i, (item, (text, backend)) in enumerate(zip(pending, results)):
            if not text.strip():
                raise ValueError("Empty caption")
            Path(item["txt_path"]).write_text(f"{trigger}, {text}", encoding="utf-8")
            item["framing"].update(caption_source=method, provider=backend)
            step(f"Drafts / 标注 {i+1}/{len(paths)}", 90 + int(4*(i+1)/len(paths)))
    except Exception as exc:
        detail = str(exc)[:160] if method == "local" else type(exc).__name__
        notices.append(f"{method} drafts stopped. Remaining files use templates / 未处理项保留模板 · {detail}")
