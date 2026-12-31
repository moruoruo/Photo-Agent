"""Private local links between a source file, a numbered export and an approved caption."""
from contextlib import contextmanager, closing
import hashlib
import json
from pathlib import Path
import sqlite3

from PIL import Image, ImageOps


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry(frame):
    return json.dumps([frame["source_size"], list(map(float, frame["crop_box"])),
                       frame.get("format", "square")])


def safe(path):
    if path.resolve() != path:
        raise ValueError("Linked file refused / 不允许路径跳转")
    return path


@contextmanager
def ledger(root):
    db = safe(Path(root).resolve() / ".photoagent.sqlite3")
    with closing(sqlite3.connect(db, timeout=8)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS captions (
                style TEXT, digest TEXT, box TEXT, body TEXT, anchor TEXT,
                PRIMARY KEY(style, digest));
            CREATE TABLE IF NOT EXISTS versions (
                style TEXT, digest TEXT, box TEXT, body TEXT, PRIMARY KEY(style,digest,box));
            CREATE TABLE IF NOT EXISTS exports (
                run TEXT, pair TEXT, style TEXT, digest TEXT, source TEXT, box TEXT,
                status TEXT, saved TEXT, anchor TEXT, jpeg TEXT, PRIMARY KEY(run, pair));
        """)
        yield conn


def plan(items, root, style, framing, inherit, overrides):
    """Match original bytes, never names, positions or perceptual similarity."""
    for item in items:
        item["anchor"] = framing
        item.pop("digest", None)
        item["prior"] = None
        item["override"] = ""
    if not inherit:
        return
    with ledger(root) as db:
        for item in items:
            try:
                path = safe(Path(item["file_path"]).absolute())
                digest = fingerprint(path)
            except (OSError, ValueError):
                continue
            item["digest"] = digest
            row = db.execute("SELECT * FROM captions WHERE style=? AND digest=?",
                             (style, digest)).fetchone()
            if row:
                item["prior"] = dict(row)
                item["prior"]["versions"] = dict(db.execute(
                    "SELECT box,body FROM versions WHERE style=? AND digest=?", (style, digest)))
                if framing != "bucket" and overrides and row["anchor"]:
                    item["anchor"] = item["override"] = row["anchor"]


def register(run, style, items):
    with ledger(run.parent) as db:
        for item in items:
            if not item.get("digest"):
                continue
            frame = item["framing"]
            path = Path(item["txt_path"])
            db.execute("INSERT INTO exports VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (run.name, path.stem, style, item["digest"], str(Path(item["original"]).absolute()),
                        geometry(frame), frame["status"], path.read_text("utf-8"), item["override"],
                        fingerprint(item["img_path"])))


def lookup(kit, key=None):
    if not (kit.parent / ".photoagent.sqlite3").exists():
        return {}
    with ledger(kit.parent) as db:
        sql, args = "SELECT * FROM exports WHERE run=?", (kit.name,)
        if key is not None:
            sql, args = sql + " AND pair=?", args + (key,)
        return {r["pair"]: dict(r) for r in db.execute(sql, args)}


def record(page, text, body, status="clean", frame=None, override=None):
    """Disk writes happen first. A stale DB snapshot never counts as reviewed."""
    if not (page.kit.parent / ".photoagent.sqlite3").exists():
        return
    with ledger(page.kit.parent) as db:
        row = db.execute("SELECT * FROM exports WHERE run=? AND pair=?",
                         (page.kit.name, page.key)).fetchone()
        if row is None:
            return
        box = geometry(frame) if frame is not None else row["box"]
        anchor = override if override is not None else row["anchor"]
        jpeg = fingerprint(page.path.with_suffix(".jpg"))
        if frame is None and jpeg != row["jpeg"]:
            raise ValueError("Exported pixels changed / 训练图已更换，请重新导出")
        db.execute("UPDATE exports SET box=?,status=?,saved=?,anchor=?,jpeg=? WHERE run=? AND pair=?",
                   (box, status, text, anchor, jpeg, page.kit.name, page.key))
        if status == "clean":
            # Preserve any V7 approval and its square anchor before switching modes.
            old = db.execute("SELECT * FROM captions WHERE style=? AND digest=?",
                             (row["style"], row["digest"])).fetchone()
            if old:
                db.execute("INSERT OR IGNORE INTO versions VALUES(?,?,?,?)",
                           (old["style"], old["digest"], old["box"], old["body"]))
                if json.loads(box)[2] == "bucket":
                    anchor = old["anchor"]
            db.execute("INSERT OR REPLACE INTO versions VALUES(?,?,?,?)",
                       (row["style"], row["digest"], box, body))
            db.execute("INSERT OR REPLACE INTO captions VALUES(?,?,?,?,?)",
                       (row["style"], row["digest"], box, body, anchor))


def clear(root, confirmation):
    if confirmation != "CLEAR":
        raise ValueError("Type CLEAR to forget local links / 请输入 CLEAR")
    Path(root).mkdir(parents=True, exist_ok=True)
    with ledger(root) as db:
        db.execute("DELETE FROM exports")
        db.execute("DELETE FROM versions")
        db.execute("DELETE FROM captions")
    return "Local links cleared. Exported kits are unchanged. 已清空本机关联，保留训练包。"


def signature(path):
    """Small luminance gradient plus color check. Used only to suggest pairs."""
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        small = image.resize((9, 8), Image.Resampling.LANCZOS).convert("L")
        average = image.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
        bits = 0
        for y in range(8):
            for x in range(8):
                bits = bits * 2 + (small.getpixel((x, y)) < small.getpixel((x + 1, y)))
        return bits, average, image.width / image.height


def similar(items):
    """Five disjoint bit slices allow lookup of all candidates at distance <= 4."""
    seen, index = [], {}
    for item in items:
        try:
            bits, rgb, ratio = signature(item["original"])
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        key = Path(item["img_path"]).stem
        candidates = set()
        for offset in range(0, 64, 13):
            group = index.setdefault((offset, (bits >> offset) & 8191), [])
            candidates.update(group)
            group.append(len(seen))
        for i in sorted(candidates):
            prior, code, color, aspect = seen[i]
            if ((bits ^ code).bit_count() <= 4 and abs(ratio / aspect - 1) < 0.05
                    and max(abs(a-b) for a, b in zip(color, rgb)) < 28):
                item["framing"]["similar_to"] = prior
                break
        seen.append((key, bits, rgb, ratio))
