"""Optional full-size replay. Run from the repository root with python tests/replay_album.py."""
from pathlib import Path
import sys
import unittest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_v7
from trainer import memory
from trainer.review import Review


class AlbumReplay(unittest.TestCase):
    setUp = test_v7.ExportTests.setUp
    export = test_v7.ExportTests.export

    def test_second_round(self):
        self.source_file.unlink()  # The temporary fixture from setUp.
        def add(index):
            size = (200, 310 if index < 5 else 200)
            Image.new("RGB", size, (index, 100, 99)).save(self.source / f"{index:03d}.png")
        for i in range(200):
            add(i)
        first, _ = self.export()
        links = memory.lookup(first.kit)
        for i in range(200):
            page = first.at(i)
            page.save("image " + Path(links[page.key]["source"]).stem)

        for i in (7, 20, 151):
            (self.source / f"{i:03d}.png").unlink()
        for i in range(200, 210):
            add(i)
        (self.source / "094.png").rename(self.source / "moved.png")
        # Five portrait crops change. The 192 remaining squares retain their pixels.
        later, report = self.export(trigger_word="pa_new", framing="top")
        self.assertEqual(report["export_status"], dict(clean=192, stale_crop=5, unreviewed=10))
        self.assertEqual(len(Review.open(self.kits, later.kit.name, "needs_review").ids), 15)
        links = memory.lookup(later.kit)
        for i in range(207):
            page = later.at(i)
            source = Path(links[page.key]["source"]).stem
            index = 94 if source == "moved" else int(source)
            if index >= 200:
                self.assertEqual(page.status, "unreviewed")
            else:
                self.assertEqual(page.snapshot, f"pa_new, image {index:03d}")
                self.assertEqual(page.status, "stale_crop" if index < 5 else "clean")
        print(report["export_status"])


if __name__ == "__main__":
    unittest.main()
