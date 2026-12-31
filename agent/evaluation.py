"""Small controlled SDXL trials. No agent routing, prompt rewriting or preview fallbacks."""
from dataclasses import dataclass
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import random
import re
import time
from uuid import uuid4

import httpx
from PIL import Image
from agent.generator import Generator
from trainer.review import _local, _write


def _name(value):
    if not re.fullmatch(r"[\w .-]{1,150}\.safetensors", value):
        raise ValueError("Use a .safetensors filename, no directories / 仅填写模型文件名")
    return value


def _json(path, value):
    _write(_local(path), json.dumps(value, ensure_ascii=False, indent=2))


def _spec(checkpoint, adapter, second, trigger, prompts, seeds, weights, third="", grouped=False):
    scenes = list(dict.fromkeys(p.strip() for p in prompts.splitlines() if p.strip()))
    seeds = list(dict.fromkeys(int(s) for s in seeds.replace(",", " ").split()))
    weights = list(dict.fromkeys(float(w) for w in weights.replace(",", " ").split()))
    if (not scenes or not seeds or not weights or any(not 0 < w <= 2 for w in weights)
            or any(not 0 <= s < 2**32 for s in seeds) or any(len(p) > 500 for p in scenes)):
        raise ValueError("Check prompts, seeds and positive weights / 请检查提示词、种子、权重")
    models = [_name(adapter.strip())]
    for extra in (second.strip(), third.strip()):
        if extra:
            if extra.casefold() in {m.casefold() for m in models}:
                raise ValueError("Choose different LoRAs / 请用不同的 LoRA")
            models.append(_name(extra))
    size = 1 + len(models) * len(weights) + int(grouped and bool(trigger.strip()))
    if len(scenes) * len(seeds) * size > 240 or (grouped and size > 8):
        raise ValueError("Max 8 versions per group, 240 images total / 每组最多 8 版，合计最多 240 张")
    return dict(checkpoint=_name(checkpoint.strip()), trigger=trigger.strip(),
                models=models, scenes=scenes, seeds=seeds, weights=weights)


def _jobs(spec, grouped=False):
    jobs, pairs = {}, []
    template = Path(__file__).resolve().parents[1] / "config/workflows/sdxl_workflow.json"
    engine = Generator(None, {"comfyui": {"workflow_template": str(template)}})
    for scene, seed in product(spec["scenes"], spec["seeds"]):
        prompt = ", ".join(filter(None, [spec["trigger"], scene]))
        def add(model, weight, text=prompt):
            key = f"trial_{len(jobs):04}"
            params = dict(seed=seed, prompt=text, negative_prompt="", sampler="euler",
                          steps=30, cfg_scale=7.0, width=1024, height=1024, skill_weights={"test": weight})
            skills = [{"name": "test", "lora_path": model}] if model else []
            graph = engine._prepare_workflow(params, skills)
            graph["4"]["inputs"]["ckpt_name"] = spec["checkpoint"]
            graph["9"]["inputs"]["filename_prefix"] = key
            jobs[key] = dict(scene=scene, seed=seed, model=model, weight=weight, graph=graph)
            return key
        if grouped:
            group = [add("", 0, scene)]
            if spec["trigger"]:
                group.append(add("", 0))
            for model, weight in product(spec["models"], spec["weights"]):
                group.append(add(model, weight))
            pairs.append(group)
            continue
        baseline = add("", 0)
        for weight in spec["weights"]:
            first = add(spec["models"][0], weight)
            pairs.append([baseline, first])
            if len(spec["models"]) == 2:
                second = add(spec["models"][1], weight)
                pairs.extend(([baseline, second], [first, second]))
    return jobs, pairs


def _render(client, graph, timeout):
    response = client.post("/prompt", json={"prompt": graph})
    response.raise_for_status()
    uid = response.json()["prompt_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/history/{uid}")
        response.raise_for_status()
        item = response.json().get(uid, {})
        if item.get("status", {}).get("status_str") == "error":
            raise ValueError("ComfyUI failed / 请检查本机 ComfyUI 日志")
        images = item.get("outputs", {}).get("9", {}).get("images", [])
        if images:
            result = client.get("/view", params={k: images[0][k] for k in ("filename", "subfolder", "type")})
            result.raise_for_status()
            with Image.open(BytesIO(result.content)) as img:
                if img.size != (1024, 1024):
                    raise ValueError("Unexpected output dimensions / 生图尺寸不符")
                clean = img.convert("RGB")
                clean.info.clear()
                output = BytesIO()
                clean.save(output, format="PNG")
                return output.getvalue()
        time.sleep(1)
    raise ValueError("ComfyUI timeout / 本地生图超时，请检查队列")


@dataclass
class Trial:
    folder: Path
    jobs: dict
    pairs: list
    votes: list

    @classmethod
    def create(cls, root, *args):
        spec = _spec(*args)
        jobs, pairs = _jobs(spec)
        folder = _local(Path(root).absolute() / ("eval_" + uuid4().hex[:12]))
        folder.mkdir(parents=True)
        _json(folder / "plan.json", spec)
        for key, job in jobs.items():
            _json(folder / (key + ".json"), job["graph"])
        return cls(folder, jobs, pairs, [])

    def path(self, key):
        return _local(self.folder / (key + ".png"))

    def render(self, url, timeout=300, progress=lambda *args: None):
        url = url.rstrip("/")
        if not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]{1,5}", url):
            raise ValueError("Use local ComfyUI / 仅支持本机 ComfyUI")
        with httpx.Client(base_url=url, trust_env=False, timeout=60) as client:
            for n, (key, job) in enumerate(self.jobs.items()):
                progress(n, len(self.jobs))
                if not self.path(key).exists():
                    _write(self.path(key), _render(client, job["graph"], timeout))

    def begin(self):
        for key in self.jobs:
            if not self.path(key).is_file():
                raise ValueError(f"Missing / 等待补齐 {key}.png")
            with Image.open(self.path(key)) as img:
                if img.format != "PNG" or img.size != (1024, 1024):
                    raise ValueError(f"{key}.png requires 1024 × 1024 PNG")
                img.load()
        rng = random.SystemRandom()
        rng.shuffle(self.pairs)
        for pair in self.pairs:
            rng.shuffle(pair)
        self.votes = []

    def current(self):
        i = len(self.votes)
        if i >= len(self.pairs):
            raise ValueError("Trial complete / 本次评测已完成")
        pair = self.pairs[i]
        result = []
        for key in pair:
            with Image.open(self.path(key)) as source:
                image = source.convert("RGB")
                image.info.clear()
                result.append(image)
        return f"{i+1}/{len(self.pairs)} · {self.jobs[pair[0]]['scene']}", *result

    def vote(self, choice, leakage):
        if choice not in ("left", "right", "tie") or leakage not in ("left", "right", "both", "none"):
            raise ValueError("Invalid rating / 评分无效")
        index = len(self.votes)
        if index >= len(self.pairs):
            raise ValueError("Already complete / 已完成")
        left, right = self.pairs[index]
        winner = {"left": left, "right": right, "tie": None}[choice]
        leaks = [k for side, k in (("left", left), ("right", right)) if leakage in ("both", side)]
        votes = self.votes + [dict(left=left, right=right, winner=winner, leakage=leaks)]
        _json(self.folder / "votes.json", votes)
        self.votes = votes
        if len(votes) != len(self.pairs):
            return None
        summary = {}
        for vote in votes:
            for key in (vote["left"], vote["right"]):
                job = self.jobs[key]
                name = f'{job["model"]} × {job["weight"]}' if job["model"] else "Base / 底模"
                row = summary.setdefault(name, dict(shown=0, wins=0, ties=0, leakage=0))
                row["shown"] += 1
                row["wins"] += int(vote["winner"] == key)
                row["ties"] += int(vote["winner"] is None)
                row["leakage"] += int(key in vote["leakage"])
        _json(self.folder / "summary.json", summary)
        return summary
