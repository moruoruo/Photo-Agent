"""One anonymous panel per scene and seed. Saved order and ratings survive restarts."""
from collections import defaultdict
from dataclasses import dataclass, field
from io import BytesIO
import json
from pathlib import Path
import random
import re
from threading import RLock
from uuid import uuid4

from PIL import Image

from agent.evaluation import Trial, _spec, _jobs, _json
from trainer.framing import color_managed, save_jpeg
from trainer.memory import fingerprint
from trainer.review import _local, _write


LOCK = RLock()
ROOT = Path("data/evaluations")


def _read(path):
    return json.loads(_local(path).read_text("utf-8"))


def _validate(plan):
    models = plan["models"] + ["", ""]
    return _spec(plan["checkpoint"], models[0], models[1], plan["trigger"],
                 "\n".join(plan["scenes"]), " ".join(map(str, plan["seeds"])),
                 " ".join(map(str, plan["weights"])), models[2], grouped=True)


def _label(job):
    if "imported" in job:
        return job["imported"]
    if job["model"]:
        return f'{job["model"]} × {job["weight"]}'
    if job["scene"] == job["graph"]["6"]["inputs"]["text"]:
        return "Base"
    return "Base + trigger"


def _references(folder, path):
    if not path.strip():
        return []
    root = Path(path.strip().strip('"')).resolve()
    if not root.is_dir():
        raise ValueError("Missing reference directory / 请检查参照图目录")
    names = []
    for image in sorted(root.iterdir()):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        with Image.open(_local(image)) as source:
            thumb, _ = color_managed(source)
            thumb.thumbnail((480, 480))
            buffer = BytesIO()
            save_jpeg(thumb, buffer)
            name = f"ref_{len(names)}.jpg"
            _write(folder / name, buffer.getvalue())
            names.append(name)
        if len(names) == 8:
            break
    if not names:
        raise ValueError("No reference images / 参照目录没有图片")
    return names


@dataclass
class Study(Trial):
    refs: list = field(default_factory=list)
    hashes: dict = field(default_factory=dict)

    @classmethod
    def create(cls, root, *args, references=""):
        spec = _spec(*args, grouped=True)
        jobs, groups = _jobs(spec, grouped=True)
        folder = _local(Path(root).resolve() / ("study_" + uuid4().hex[:12]))
        folder.mkdir(parents=True)
        refs = _references(folder, references)
        for key, job in jobs.items():
            _json(folder / (key + ".json"), job["graph"])
        _json(folder / "plan.json", dict(spec, version=2, refs=refs))
        return cls(folder, jobs, groups, [], refs)

    @classmethod
    def from_folder(cls, root, source, references=""):
        """Import one pre-rendered panel. Treat filenames only as reveal labels."""
        if not source.strip():
            raise ValueError("请选择历史图目录")
        paths = sorted(p for p in Path(source.strip().strip('"')).resolve().iterdir()
                       if p.suffix.lower() == ".png" and p.is_file())
        if not 2 <= len(paths) <= 8:
            raise ValueError("Place 2–8 PNGs in one folder / 每次导入 2 至 8 张 PNG")
        for path in paths:
            with Image.open(_local(path)) as im:
                if im.format != "PNG" or im.size != (1024, 1024):
                    raise ValueError("Expected 1024 × 1024 PNG / 导入图片尺寸不符")
                im.load()
        folder = _local(Path(root).resolve() / ("study_" + uuid4().hex[:12]))
        folder.mkdir(parents=True)
        refs = _references(folder, references)
        for i, path in enumerate(paths):
            _write(folder / f"trial_{i:04}.png", path.read_bytes())
        _json(folder / "plan.json", dict(version=2, refs=refs, labels=[p.stem for p in paths]))
        return cls.load(root, folder.name)

    def render(self, *args, **kwargs):
        if "imported" in next(iter(self.jobs.values())):
            raise ValueError("Imported study / 历史图片无法自动补图")
        if self.hashes or (self.folder / "session.json").exists():
            raise ValueError("Already started / 评测已开始")
        super().render(*args, **kwargs)

    @classmethod
    def load(cls, root, name):
        if not isinstance(name, str) or not re.fullmatch("study_[0-9a-f]{12}", name):
            raise ValueError("Select a saved study / 请选择已有实验")
        folder = _local(Path(root).resolve() / name)
        spec = _read(folder / "plan.json")
        if spec.get("version") != 2 or spec["refs"] != [f"ref_{i}.jpg" for i in range(len(spec["refs"]))]:
            raise ValueError("Unsupported plan / 实验记录不兼容")
        if "labels" in spec:
            labels = spec["labels"]
            if (not isinstance(labels, list) or not 2 <= len(labels) <= 8
                    or not all(isinstance(x, str) for x in labels) or len(set(labels)) != len(labels)):
                raise ValueError("Invalid import / 导入记录无效")
            jobs = {f"trial_{i:04}": dict(imported=label, scene="历史导入 · 参数未经核实")
                    for i, label in enumerate(labels)}
            groups = [list(jobs)]
        else:
            jobs, groups = _jobs(_validate(spec), grouped=True)
        trial = cls(folder, jobs, groups, [], spec["refs"])
        if (folder / "session.json").exists():
            state = _read(folder / "session.json")
            def canonical(rows):
                return sorted(sorted(row) for row in rows)
            if (canonical(state["order"]) != canonical(groups)
                    or state["hashes"] != trial.manifest()
                    or len(state["votes"]) > len(groups)):
                raise ValueError("Study changed / 题序、图片或计划已变，无法恢复")
            trial.pairs, trial.hashes = state["order"], state["hashes"]
            for vote in state["votes"]:
                trial.validate(vote)
                trial.votes.append(vote)
        return trial

    def manifest(self):
        files = ["plan.json", *self.refs, *(key + ".png" for key in self.jobs)]
        return {name: fingerprint(_local(self.folder / name)) for name in files}

    def persist(self, votes):
        _json(self.folder / "session.json", dict(order=self.pairs, votes=votes, hashes=self.hashes))
        self.votes = votes

    def begin(self):
        with LOCK:
            if (self.folder / "session.json").exists():
                raise ValueError("Already started / 请恢复已有实验")
            super().begin()
            self.hashes = self.manifest()
            self.persist([])

    def vote(self, *args, **kwargs):
        raise ValueError("Use rate() for a grouped study")

    def references(self):
        result = []
        for name in self.refs:
            with Image.open(_local(self.folder / name)) as im:
                result.append(im.convert("RGB"))
        return result

    def current(self):
        if not self.hashes or len(self.votes) >= len(self.pairs):
            raise ValueError("No open panel / 没有待评组")
        group = self.pairs[len(self.votes)]
        images = []
        for i, key in enumerate(group):
            path = self.path(key)
            if self.hashes[path.name] != fingerprint(path):
                raise ValueError("Image changed / 评测图已替换")
            with Image.open(path) as im:
                clean = im.convert("RGB")
                clean.info.clear()
                images.append((clean, chr(65+i)))
        return f"{len(self.votes)+1}/{len(self.pairs)} · {self.jobs[group[0]]['scene']}", images

    def validate(self, vote):
        group = self.pairs[len(self.votes)]
        mapping = {chr(65+i): key for i, key in enumerate(group)}
        if (vote["group"] != group or vote["outcome"] not in (*mapping, "tie", "none")
                or vote["winner"] != mapping.get(vote["outcome"])):
            raise ValueError("Invalid rating / 评分与题序不一致")
        for key in ("leak", "miss", "defect"):
            if not set(vote[key]) <= set(group):
                raise ValueError("Invalid selection / 选择了无效编号")

    def rate(self, choice, leak, miss, defect):
        with LOCK:
            state = _read(self.folder / "session.json")
            if (state["votes"] != self.votes or state["order"] != self.pairs
                    or state["hashes"] != self.hashes or len(self.votes) >= len(self.pairs)):
                raise ValueError("Stale view / 进度已变化，请恢复实验")
            group = self.pairs[len(self.votes)]
            for name in ["plan.json", *self.refs, *(k + ".png" for k in group)]:
                if self.hashes[name] != fingerprint(_local(self.folder / name)):
                    raise ValueError("Files changed / 实验文件已改变")
            mapping = {chr(65+i): key for i, key in enumerate(group)}
            if choice not in (*mapping, "tie", "none"):
                raise ValueError("Rate style first / 请选择风格偏好")
            def selected(letters):
                if not set(letters) <= mapping.keys():
                    raise ValueError("Invalid selection / 请选择本组存在的编号")
                return [mapping[x] for x in sorted(set(letters))]
            vote = dict(group=group, winner=mapping.get(choice), outcome=choice,
                        leak=selected(leak), miss=selected(miss), defect=selected(defect))
            self.validate(vote)
            self.persist([*self.votes, vote])
            return self.summary()

    def summary(self):
        if len(self.votes) != len(self.pairs):
            return None
        stats, by_scene = {}, defaultdict(lambda: defaultdict(int))
        for v in self.votes:
            for key in v["group"]:
                name = _label(self.jobs[key])
                scene = self.jobs[key]["scene"]
                row = stats.setdefault(name, dict(images=0, preferred=0, leak=0, miss=0, defect=0,
                                                  usable=0, scene_wins=0))
                row["images"] += 1
                row["preferred"] += int(key == v["winner"])
                by_scene[scene][name] += int(key == v["winner"])
                for flag in ("leak", "miss", "defect"):
                    row[flag] += int(key in v[flag])
                row["usable"] += int(all(key not in v[f] for f in ("leak", "miss", "defect")))
        for scores in by_scene.values():
            best = [n for n in scores if scores[n] == max(scores.values())]
            if len(best) == 1:
                stats[best[0]]["scene_wins"] += 1
        report = dict(scenes=len(by_scene), groups=len(self.pairs), versions=stats,
                      source="imported" if "imported" in next(iter(self.jobs.values())) else "planned",
                      tied_groups=sum(v["outcome"] == "tie" for v in self.votes),
                      none_preferred=sum(v["outcome"] == "none" for v in self.votes),
                      reference_count=len(self.refs), scene_preferences=dict(by_scene),
                      note="Exploratory only / 仅描述本次偏好，每个场景下种子票数并列时不计胜场")
        _json(self.folder / "summary.json", report)
        return report
