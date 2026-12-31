"""Review only numbered image/text pairs in locally prepared training kits."""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import time
import tempfile
import sqlite3
from io import BytesIO
from uuid import uuid4

from . import memory, drafts
from .framing import ANCHORS, frame_image, save_jpeg
from threading import RLock

from PIL import Image


_WRITE_LOCK = RLock()
_FILTERS = {"all", "review", "upscaled", "needs_review", "similar", "issues"}
_MAX_BYTES = 65536


def _local(path):
    """Reject redirected entries, including symlinked ancestors and Windows junctions."""
    if path.resolve() != path:
        raise ValueError("Linked paths are not supported / 不支持链接目录或文件")
    return path


def _metadata(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"run_[a-zA-Z0-9_-]+", name):
        raise ValueError("Choose a local kit / 请选择本地数据包")
    kit = _local(Path(root).resolve() / name)
    report = json.loads(_local(kit / "report.json").read_text("utf-8"))
    if (not isinstance(report, dict) or report.get("stage") != "prepared"
            or not isinstance(report.get("trigger"), str) or not report["trigger"].strip()):
        raise ValueError("Invalid kit report / 数据包报告无效")
    return kit, report


def list_kits(root):
    """Newest completed export first. Incomplete runs never appear in the picker."""
    entries = []
    for folder in Path(root).glob("run_*"):
        try:
            kit, report = _metadata(root, folder.name)
            modified = (kit / "report.json").stat().st_mtime
            label = f'{report.get("style", "")} · {report.get("pairs", "?")} · {kit.name}'
            entries.append((modified, label, kit.name))
        except (OSError, ValueError, RuntimeError):
            continue
    return [(label, name) for _, label, name in sorted(entries, reverse=True)]


def _read(path):
    path = _local(path)
    if not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("Missing or oversized caption / 标注不存在或过大")
    return path.read_bytes().decode("utf-8-sig")


def _write(path, text):
    """Stage on the same filesystem so readers never see a partial caption."""
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text if isinstance(text, bytes) else text.encode("utf-8"))
        # Indexers on Windows sometimes keep a newly written file open briefly.
        for delay in (0.02, 0.05, 0.1, 0.2, None):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if delay is None or os.name != "nt":
                    raise
                time.sleep(delay)
    finally:
        temp.unlink(missing_ok=True)


def _body(text, trigger):
    text = text.strip()
    if text == trigger:
        return ""
    if text.startswith(trigger):
        rest = text[len(trigger):].lstrip()
        if rest.startswith((",", "，")):
            return rest[1:].strip()
    return text


def _records(kit, key=None):
    try:
        return memory.lookup(kit, key)
    except (OSError, ValueError, sqlite3.Error):
        return {}


def _status(row, text, image_hash):
    if not row:
        return "unlinked"
    if row["jpeg"] != image_hash:
        return "image_changed"
    if row["status"] == "stale_crop":
        return "stale_crop"
    return row["status"] if row["saved"] == text else "unreviewed"


@dataclass(frozen=True)
class Review:
    kit: Path
    folder: Path
    trigger: str
    frames: dict
    ids: tuple
    position: int
    snapshot: str
    image_hash: str = ""
    status: str = "unlinked"

    @classmethod
    def open(cls, root, name, mode="all", query=""):
        """Take a stable snapshot of matching IDs. Reopen to rerun the text search."""
        needle = (query or "").strip().casefold()
        if mode not in _FILTERS:
            raise ValueError("Unknown filter / 筛选条件无效")
        kit, report = _metadata(root, name)
        groups = [p for p in _local(kit / "kohya_format").iterdir()
                  if re.fullmatch(r"\d+_.+", p.name) and p.is_dir()]
        if len(groups) != 1:
            raise ValueError("Expected one training folder / 需要一个训练子目录")
        folder = _local(groups[0])
        record = _local(kit / "framing.json")
        frames = json.loads(record.read_text("utf-8")) if record.exists() else {}
        if not isinstance(frames, dict) or not all(isinstance(v, dict) for v in frames.values()):
            raise ValueError("Invalid framing.json / 裁剪记录无效")
        records = _records(kit) if mode == "needs_review" else {}
        ids = []
        for jpg in folder.glob("*.jpg"):
            if not re.fullmatch(r"[0-9]{4,}", jpg.stem) or not jpg.is_file():
                continue
            frame = frames.get(jpg.stem, {})
            if mode in ("review", "upscaled") and not frame.get(mode):
                continue
            if mode == "similar" and not frame.get("similar_to"):
                continue
            _local(jpg)
            caption = _local(jpg.with_suffix(".txt"))
            if not caption.is_file():
                continue
            if mode == "needs_review" and (_status(records.get(jpg.stem), _read(caption),
                                                   memory.fingerprint(jpg)) == "clean"):
                continue
            if mode == "issues":
                text = _read(caption)
                if text.strip() == report["trigger"] or not drafts.warnings(_body(text, report["trigger"])):
                    continue
            if needle and needle not in jpg.stem and needle not in _read(caption).casefold():
                continue
            ids.append(jpg.stem)
        if not ids:
            raise ValueError("No matches. Clear search and try All / 无匹配，请清空搜索并选择全部")
        return cls(kit, folder, report["trigger"], frames, tuple(sorted(ids, key=int)), 0, "").at(0)

    @property
    def key(self):
        return self.ids[self.position]

    @property
    def path(self):
        return _local(self.folder / f"{self.key}.txt")

    @property
    def backup(self):
        return _local(self.kit / "caption_backups" / f"{self.key}.txt")

    @property
    def description(self):
        return _body(self.snapshot, self.trigger)

    def at(self, position):
        if not 0 <= position < len(self.ids):
            raise ValueError("End of selection / 已到当前范围边界")
        page = replace(self, position=position)
        text = _read(page.path)
        record = _local(self.kit / "framing.json")
        frames = json.loads(record.read_text("utf-8")) if record.exists() else {}
        row = _records(self.kit, page.key).get(page.key)
        image_hash = memory.fingerprint(_local(page.path.with_suffix(".jpg")))
        return replace(page, snapshot=text, frames=frames, status=_status(row, text, image_hash),
                       image_hash=image_hash)

    def image(self):
        with Image.open(_local(self.folder / f"{self.key}.jpg")) as source:
            thumbnail = source.convert("RGB")
            thumbnail.thumbnail((680, 680))
            thumbnail.info.clear()
            return thumbnail

    def original(self):
        """Load the first backup as a draft, leaving the training file alone."""
        if not self.backup.is_file():
            raise ValueError("No backup yet / 尚未修改，无备份")
        return _body(_read(self.backup), self.trigger)

    def normalize(self, draft):
        """Validate one line and keep the current trigger exactly once."""
        body = draft.strip()
        while body:
            stripped = _body(body, self.trigger)
            if stripped == body:
                break
            body = stripped
        if not body or any(c in body for c in "\r\n\x00"):
            raise ValueError("Enter one nonempty line / 请填写非空的单行描述")
        text = f"{self.trigger}, {body}"
        if len(text.encode("utf-8")) > _MAX_BYTES:
            raise ValueError("Caption too long / 标注过长")
        return text

    def verify(self):
        if _read(self.path) != self.snapshot:
            raise ValueError("Caption changed on disk. Reload first / 文件已被改动，请先重新载入")
        jpg = _local(self.path.with_suffix(".jpg"))
        if not jpg.is_file() or memory.fingerprint(jpg) != self.image_hash:
            raise ValueError("Image changed or missing / 训练图已变化或缺失，请重新载入")

    def check_editable(self):
        if self.status == "image_changed":
            raise ValueError("Image replaced / 训练图与导出记录不符，请重新导出")
        if any(self.folder.glob("*.npz")):
            raise ValueError("Training cache exists / 已有训练缓存，请另建数据包")

    def backup_first(self):
        backup = self.backup
        backup.parent.mkdir(exist_ok=True)
        if backup.exists():
            _read(backup)
        else:
            _write(backup, self.snapshot)

    def save(self, draft):
        """Explicitly approve even an unchanged draft, when linked to a source."""
        if self.snapshot.strip() == self.trigger and draft.strip() in ("", self.trigger):
            self.verify()
            return self  # Pure-trigger experiments never promote an empty history entry.
        text = self.normalize(draft)
        with _WRITE_LOCK:
            self.verify()
            self.check_editable()
            if text != self.snapshot:
                self.backup_first()
                _write(self.path, text)
            if self.status == "unlinked":
                return self if text == self.snapshot else replace(self, snapshot=text)
            memory.record(self, text, _body(text, self.trigger))
            return self.at(self.position)

    def recrop(self, anchor):
        if anchor not in ANCHORS:
            raise ValueError("Choose a square anchor / 请选择方裁方向")
        with _WRITE_LOCK:
            row = _records(self.kit, self.key).get(self.key)
            if not row or self.frames[self.key].get("format") == "bucket":
                raise ValueError("Requires linked square kit / 仅支持已关联原片的方裁包")
            self.check_editable()
            source = _local(Path(row["source"]))
            if memory.fingerprint(source) != row["digest"]:
                raise ValueError("Source changed / 原片已改变，请重新导出")
            image, info = frame_image(source, anchor)
            content = BytesIO()
            save_jpeg(image, content)
            self.verify()
            jpg = _local(self.path.with_suffix(".jpg"))
            meta = _local(self.kit / "framing.json")
            report = _local(self.kit / "report.json")
            old = [p.read_bytes() for p in (jpg, meta, report)]
            frames, summary = json.loads(old[1]), json.loads(old[2])
            if frames[self.key] != self.frames[self.key]:
                raise ValueError("Framing changed / 构图已变化，请重新载入")
            frames[self.key].update(info, anchor=anchor, status="stale_crop")
            summary["review_crops"] = sum(f["review"] for f in frames.values())
            summary["upscaled_candidates"] = sum(f["upscaled"] for f in frames.values())
            changed = []
            try:
                for path, data, backup in zip((jpg, meta, report), (content.getvalue(),
                        json.dumps(frames, indent=2), json.dumps(summary, ensure_ascii=False, indent=2)), old):
                    _write(path, data)
                    changed.append((path, backup))
                memory.record(self, self.snapshot, self.description, "stale_crop", info, anchor)
            except Exception:
                for path, backup in reversed(changed):
                    _write(path, backup)
                raise
            return self.at(self.position)


@dataclass(frozen=True)
class Batch:
    kit: Path
    ids: tuple
    find: str
    replacement: str
    changes: tuple

    @classmethod
    def preview(cls, page, find, replacement):
        if not find or find == replacement:
            raise ValueError("Enter a change / 请填写要改动的文字")
        page.verify()
        changes = []
        for key in page.ids:
            path = _local(page.folder / f"{key}.txt")
            before = _read(path)
            body = _body(before, page.trigger)
            if find in body:
                after = page.normalize(body.replace(find, replacement))
                if before != after:
                    changes.append((key, before, after))
        if not changes:
            raise ValueError("No changes / 当前范围无匹配")
        return cls(page.kit, page.ids, find, replacement, tuple(changes))

    def summary(self):
        lines = [f"{len(self.changes)} changes / 将修改以下文件"]
        lines.extend(f"{k}   {a}  →  {b}" for k, a, b in self.changes)
        return "\n".join(lines)

    def apply(self, page, undo=False):
        """Preflight the whole selection before writing. Preserve a recovery manifest."""
        if self.kit != page.kit or self.ids != page.ids:
            raise ValueError("Selection changed / 请重新打开原来的范围")
        with _WRITE_LOCK:
            page.verify()
            page.check_editable()
            edits = []
            for key, a, b in self.changes:
                path = _local(page.folder / f"{key}.txt")
                before, after = (b, a) if undo else (a, b)
                if _read(path) != before:
                    raise ValueError(f"{key} changed / 标注已改变，操作取消")
                replace(page, position=self.ids.index(key), snapshot=before).backup_first()
                edits.append((path, before, after))
            backup = _local(page.kit / "caption_backups" / f"batch_{uuid4().hex}.json")
            _write(backup, json.dumps({p.stem: a for p, a, _ in edits}, ensure_ascii=False))
            done = []
            try:
                for path, before, after in edits:
                    _write(path, after)
                    done.append((path, before))
            except Exception:
                for path, before in reversed(done):
                    _write(path, before)
                raise
            # Only explicit single-image saves promote new descriptions into memory.
            return page.at(page.position)
