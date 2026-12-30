"""Review only numbered image/text pairs in locally prepared training kits."""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock

from PIL import Image


_WRITE_LOCK = RLock()
_FILTERS = {"all", "review", "upscaled"}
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
            stream.write(text.encode("utf-8"))
        os.replace(temp, path)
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


@dataclass(frozen=True)
class Review:
    kit: Path
    folder: Path
    trigger: str
    frames: dict
    ids: tuple
    position: int
    snapshot: str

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
        ids = []
        for jpg in folder.glob("*.jpg"):
            if not re.fullmatch(r"[0-9]{4,}", jpg.stem) or not jpg.is_file():
                continue
            if mode != "all" and not frames.get(jpg.stem, {}).get(mode):
                continue
            _local(jpg)
            caption = _local(jpg.with_suffix(".txt"))
            if not caption.is_file():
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
        return replace(page, snapshot=_read(page.path))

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

    def save(self, draft):
        """Save a one-line description with a single leading trigger and first-edit backup."""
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
        with _WRITE_LOCK:
            if _read(self.path) != self.snapshot:
                raise ValueError("Caption changed on disk. Reload first / 文件已被改动，请先重新载入")
            if not _local(self.path.with_suffix(".jpg")).is_file():
                raise ValueError("Image missing / 对应图片已不存在")
            if text == self.snapshot:
                return self
            backup = self.backup
            backup.parent.mkdir(exist_ok=True)
            if backup.exists():
                _read(backup)  # Do not overwrite a caption if its backup is unreadable.
            else:
                _write(backup, self.snapshot)
            _write(self.path, text)
        return replace(self, snapshot=text)
