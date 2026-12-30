"""Square framing in EXIF-corrected pixel coordinates, shared by preview and export."""
from PIL import Image, ImageDraw, ImageOps


ANCHORS = {
    "center": (0.5, 0.5),
    "top": (0.5, 0.0),
    "bottom": (0.5, 1.0),
    "left": (0.0, 0.5),
    "right": (1.0, 0.5),
}


def square_box(size, framing="center"):
    """Return a Pillow resize box. Fractional offsets match ImageOps.fit on odd sizes."""
    if framing not in ANCHORS:
        raise ValueError("Unknown framing / 无效裁剪方向")
    width, height = size
    side = min(width, height)
    x, y = ANCHORS[framing]
    left, top = x * (width - side), y * (height - side)
    return left, top, left + side, top + side


def frame_image(path, framing, target=1024, preview=False):
    """Render one clean square or a side-by-side proof, plus geometry for the report."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    box = square_box(image.size, framing)
    pixels = 360 if preview else target
    crop = image.resize((pixels, pixels), Image.Resampling.LANCZOS, box=box)
    crop.info.clear()
    short, long = sorted(image.size)
    details = {
        "source_size": [width, height],
        "crop_box": list(box),
        "retained_percent": round(short / long * 100, 1),
        "upscaled": short < target,
        "review": 3 * short <= 2 * long,
    }
    if not preview:
        return crop, details

    # The overlay belongs only on the left proof, never on the exported JPEG.
    proof = Image.new("RGB", (2 * pixels + 12, pixels), "#181916")
    image.thumbnail((pixels, pixels), Image.Resampling.LANCZOS)
    sx, sy = image.width / width, image.height / height
    x0, y0, x1, y1 = box
    rect = (int(x0 * sx), int(y0 * sy), min(image.width - 1, round(x1 * sx) - 1),
            min(image.height - 1, round(y1 * sy) - 1))
    draw = ImageDraw.Draw(image)
    draw.rectangle(rect, outline="#151512", width=4)
    draw.rectangle(rect, outline="#ffda83", width=2)
    proof.paste(image, ((pixels - image.width) // 2, (pixels - image.height) // 2))
    proof.paste(crop, (pixels + 12, 0))
    return proof, details
