"""Temporary, non-photographic fixtures for the local walkthrough."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image


@contextmanager
def sample_folder():
    with TemporaryDirectory() as folder:
        samples = [((1440, 1024), "#be875b"), ((1024, 1440), "#496c76"), ((768, 768), "#c8b699")]
        for i, (size, color) in enumerate(samples):
            frame = Image.new("RGB", size, color)
            w, h = size
            frame.paste("#f0e7d3", (w // 3, h // 4, 2 * w // 3, 3 * h // 4))
            frame.paste("#243a3d", (0, 2 * h // 3, w, h))
            frame.save(Path(folder) / f"sample_{i}.png")
        yield folder


def run_demo(agent, progress=None, framing="center", **options):
    with sample_folder() as folder:
        return agent.train_from_folder(folder, "demo", on_step=progress, use_ai=False, framing=framing, inherit=False, **options)
