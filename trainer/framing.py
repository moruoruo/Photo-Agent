"""Frame photographs in EXIF-corrected pixel coordinates, shared by preview and export."""
from io import BytesIO
from PIL import Image, ImageCms, ImageDraw, ImageOps


def color_managed(source):
    """Apply orientation and embedded color transform before metadata removal."""
    profile = source.info.get("icc_profile")
    pixels = ImageOps.exif_transpose(source)
    if profile:
        try:
            src = ImageCms.ImageCmsProfile(BytesIO(profile))
            mode = pixels.mode if pixels.mode in ("CMYK", "L", "LAB") else "RGB"
            result = ImageCms.profileToProfile(pixels.convert(mode), src,
                                               ImageCms.createProfile("sRGB"), outputMode="RGB")
            result.info.clear()
            return result, "converted_srgb"
        except (ImageCms.PyCMSError, OSError, TypeError, ValueError, OverflowError):
            pass
    result = pixels.convert("RGB")
    result.info.clear()
    return result, "invalid_icc" if profile else "assumed_srgb"


def save_jpeg(image, output):
    image.save(output, format="JPEG", quality=95, subsampling=0)



ANCHORS = {
    "center": (0.5, 0.5),
    "top": (0.5, 0.0),
    "bottom": (0.5, 1.0),
    "left": (0.0, 0.5),
    "right": (1.0, 0.5),
}


MODES = (*ANCHORS, "bucket")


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
    """Render a training image or a framing proof, plus geometry for the report."""
    with Image.open(path) as source:
        image, color = color_managed(source)
    width, height = image.size
    if framing == "bucket":
        # Keep the source aspect ratio here. The external trainer decides the final bucket.
        copy = image.copy()
        copy.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        copy.info.clear()
        details = {"color": color, "format": "bucket", "source_size": [width, height],
                   "crop_box": [0, 0, width, height], "retained_percent": 100.0,
                   "upscaled": False, "review": False, "export_size": list(copy.size)}
        if preview:
            copy.thumbnail((720, 360))
        return copy, details
    box = square_box(image.size, framing)
    pixels = 360 if preview else target
    crop = image.resize((pixels, pixels), Image.Resampling.LANCZOS, box=box)
    crop.info.clear()
    short, long = sorted(image.size)
    details = {
        "color": color,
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
