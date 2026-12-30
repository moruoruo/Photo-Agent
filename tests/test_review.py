"""Caption review operates on generated pairs only. No UI, network or models required."""
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from trainer.review import Review, list_kits


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.kit = self.root / "run_album"
        self.folder = self.kit / "kohya_format" / "5_街景"
        self.folder.mkdir(parents=True)
        report = {"stage": "prepared", "style": "街景", "pairs": 3, "trigger": "pa_night"}
        (self.kit / "report.json").write_text(json.dumps(report), encoding="utf-8")
        frames = {}
        for i, caption in enumerate(("Blue Sky", "街灯", "low light")):
            key = f"{i:04d}"
            frames[key] = {"review": i == 0, "upscaled": i == 1}
            Image.new("RGB", (50, 50), "#214a5d").save(self.folder / f"{key}.jpg")
            (self.folder / f"{key}.txt").write_text(f"pa_night, {caption}", encoding="utf-8")
        (self.kit / "framing.json").write_text(json.dumps(frames), encoding="utf-8")

    def open(self, mode="all", query=""):
        return Review.open(self.root, self.kit.name, mode, query)

    def test_filters_and_search_intersect(self):
        self.assertEqual(self.open("review", "blue SKY").ids, ("0000",))
        self.assertEqual(self.open("upscaled", "街灯").ids, ("0001",))
        self.assertEqual(self.open(query="0002").description, "low light")
        with self.assertRaises(ValueError):
            self.open("upscaled", "Blue")
        with self.assertRaises(ValueError):
            self.open().at(-1)

    def test_legacy_kit_has_all_pairs_without_geometry(self):
        (self.kit / "framing.json").unlink()
        self.assertEqual(len(self.open().ids), 3)
        with self.assertRaises(ValueError):
            self.open("review")

    def test_save_backup_restore_and_trigger(self):
        page = self.open("upscaled")
        original = page.path.read_bytes()
        jpg = page.path.with_suffix(".jpg").read_bytes()
        self.assertIs(page.save(page.description), page)
        self.assertFalse(page.backup.exists())
        edited = page.save("pa_night, pa_night，蓝调街景")
        self.assertEqual(edited.snapshot, "pa_night, 蓝调街景")
        edited = edited.save("night light")
        self.assertEqual(edited.backup.read_bytes(), original)
        draft = edited.original()
        self.assertEqual(draft, "街灯")
        self.assertEqual(edited.path.read_text("utf-8"), "pa_night, night light")
        edited.save(draft)
        self.assertEqual(page.path.read_bytes(), original)
        self.assertEqual(page.path.with_suffix(".jpg").read_bytes(), jpg)
        self.assertEqual(page.image().size, (50, 50))

    def test_invalid_drafts_leave_disk_untouched(self):
        page = self.open()
        for text in ("", "  ", "pa_night", "a\nb", "a\0b", "x" * 65536):
            with self.subTest(text=text[:8]), self.assertRaises(ValueError):
                page.save(text)
        self.assertEqual(page.path.read_text("utf-8"), page.snapshot)
        self.assertFalse(page.backup.exists())

    def test_external_edit_wins_over_stale_session(self):
        first = self.open()
        second = self.open()
        first.save("new caption")
        with self.assertRaisesRegex(ValueError, "changed"):
            second.save("stale draft")
        self.assertEqual(second.at(0).description, "new caption")

    def test_failed_replace_preserves_original_and_cleans_up(self):
        page = self.open().save("first edit")
        with patch("trainer.review.os.replace", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                page.save("second edit")
        self.assertEqual(page.path.read_text("utf-8"), page.snapshot)
        self.assertFalse(list(self.kit.rglob("*.tmp")))
        self.assertEqual(page.original(), "Blue Sky")

    def test_rejects_paths_and_incomplete_runs(self):
        (self.root / "run_empty").mkdir()
        self.assertEqual([key for _, key in list_kits(self.root)], [self.kit.name])
        for name in ("../outside", "run_../outside", str(self.kit), None):
            with self.assertRaises(ValueError):
                Review.open(self.root, name)
        page = self.open()
        page.path.with_suffix(".jpg").unlink()
        with self.assertRaises(ValueError):
            page.save("test")
        self.assertEqual(self.open().ids, ("0001", "0002"))

    def test_redirected_kit_cannot_edit_another_folder(self):
        link = self.root / "run_redirect"
        try:
            link.symlink_to(self.kit, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            # A Windows junction exercises the same boundary without developer mode.
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 "New-Item -ItemType Junction -Path run_redirect -Target run_album -ErrorAction Stop"],
                cwd=self.root, check=True, stdout=subprocess.DEVNULL,
            )
            self.addCleanup(link.rmdir)
        with self.assertRaises(ValueError):
            Review.open(self.root, link.name)
