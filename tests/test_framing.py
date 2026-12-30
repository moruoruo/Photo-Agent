"""Small geometric fixtures make framing behavior independent of camera files."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

from trainer.framing import ANCHORS, frame_image, square_box


class FramingTests(unittest.TestCase):
    def test_axis_and_square_behavior(self):
        self.assertEqual(square_box((300, 100), "left"), (0, 0, 100, 100))
        self.assertEqual(square_box((300, 100), "right"), (200, 0, 300, 100))
        self.assertEqual(square_box((300, 100), "top"), (100, 0, 200, 100))
        self.assertEqual(square_box((100, 300), "right"), (0, 100, 100, 200))
        self.assertEqual(square_box((100, 300), "bottom"), (0, 200, 100, 300))
        for anchor in ANCHORS:
            self.assertEqual(square_box((80, 80), anchor), (0, 0, 80, 80))

    def test_top_uses_display_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rotated.png"
            image = Image.new("RGB", (80, 40), "red")
            image.paste("blue", (40, 0, 80, 40))
            exif = Image.Exif()
            exif[274] = 6  # View rotated 90 degrees clockwise
            exif[315] = "private"
            image.save(p, exif=exif)
            crop, info = frame_image(p, "top", target=40)
            self.assertEqual(info["source_size"], [40, 80])
            self.assertEqual(info["crop_box"], [0, 0, 40, 40])
            self.assertTrue(info["review"])
            self.assertFalse(info["upscaled"])
            self.assertEqual(crop.getpixel((20, 20)), (255, 0, 0))
            self.assertFalse(crop.getexif())
            self.assertFalse(frame_image(p, "top", preview=True)[0].getexif())

    def test_legacy_center_matches_pillow_on_odd_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.png"
            image = Image.linear_gradient("L").resize((80, 121)).convert("RGB")
            image.save(p)
            crop, info = frame_image(p, "center", target=48)
            reference = ImageOps.fit(image, (48, 48), Image.Resampling.LANCZOS)
            self.assertEqual(info["crop_box"][1], 20.5)
            self.assertEqual(crop.tobytes(), reference.tobytes())
