"""
照片扫描器
- 递归扫描照片库
- 提取 EXIF 信息
- 按文件夹分类风格
- 入库存储
"""
import os
import time
from pathlib import Path
from PIL import Image
from datetime import datetime
from typing import Callable

from database.sqlite_manager import SQLiteManager

try:
    import exifread
    EXIFREAD_AVAILABLE = True
except ImportError:
    EXIFREAD_AVAILABLE = False


# 常见相机品牌关键词
CAMERA_BRANDS = ["Canon", "Nikon", "Sony", "Fujifilm", "Panasonic", "Leica",
                 "Olympus", "Pentax", "Sigma", "Hasselblad", "Phase One",
                 "DJI", "GoPro", "iPhone", "HUAWEI", "XIAOMI", "SAMSUNG"]

# 常见的"风格文件夹"命名关键词
STYLE_KEYWORDS = {
    "人像": ["人像", "portrait", "人物", "写真", "婚纱", "跟拍"],
    "风光": ["风光", "landscape", "风景", "自然", "山水", "星空", "延时"],
    "纪实": ["纪实", "documentary", "街拍", "street", "人文", "生活"],
    "商业": ["商业", "product", "产品", "静物", "美食", "food"],
    "建筑": ["建筑", "architecture", "室内", "interior"],
    "创意": ["创意", "creative", "艺术", "art", "实验"],
    "宠物": ["宠物", "pet", "动物", "animal"],
    "花卉": ["花卉", "flower", "植物", "macro"],
}


def image_paths(root, formats=None, recursive=True):
    """Walk once, including mixed-case extensions on every platform."""
    extensions = {s.lower() for s in (formats or
                  (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"))}
    root = Path(root).resolve()
    files = root.rglob("*") if recursive else root.glob("*")
    for p in sorted(files):
        if p.suffix.lower() in extensions and p.is_file() and p.resolve().is_relative_to(root):
            yield p


class PhotoScanner:
    def __init__(self, db: SQLiteManager, on_progress: Callable = None):
        self.db = db
        self.on_progress = on_progress

    def scan(self, root_path: str, supported_formats: list = None,
             min_resolution: tuple = None, recursive: bool = True):
        """扫描照片库"""
        if supported_formats is None:
            supported_formats = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
        if min_resolution is None:
            min_resolution = (512, 512)

        root = Path(root_path)
        if not root.exists():
            raise FileNotFoundError(f"照片库路径不存在: {root_path}")

        print(f"开始扫描: {root_path}")
        print(f"支持的格式: {supported_formats}")

        photo_files = list(image_paths(root, supported_formats, recursive))

        total = len(photo_files)
        print(f"找到 {total} 张照片")

        scanned = 0
        added = 0
        skipped = 0

        for i, file_path in enumerate(photo_files):
            try:
                rel_path = str(file_path)
                filename = file_path.name

                # 判断风格
                folder = file_path.parent.name
                style = self._detect_style(folder, str(file_path.parent))

                # 读取 EXIF
                width, height, file_size, taken_date, camera = \
                    self._read_exif(file_path, min_resolution)

                if width is None:
                    skipped += 1
                    continue

                # 入库
                self.db.add_photo(
                    file_path=rel_path,
                    filename=filename,
                    folder= folder,
                    style=style,
                    width=width,
                    height=height,
                    file_size=file_size,
                    taken_date=taken_date,
                    camera_model=camera
                )
                added += 1

            except Exception as e:
                skipped += 1

            scanned += 1
            if self.on_progress:
                self.on_progress(scanned, total)
            elif scanned % 500 == 0:
                print(f"  进度: {scanned}/{total}")

        print(f"\n扫描完成！共扫描 {total} 张，入库 {added} 张，跳过 {skipped} 张")
        return {"total": total, "added": added, "skipped": skipped}

    def _read_exif(self, file_path: Path, min_resolution: tuple):
        """读取 EXIF 信息"""
        try:
            # 文件大小
            file_size = file_path.stat().st_size

            # 用 Pillow 读尺寸（速度快）
            with Image.open(file_path) as img:
                width, height = img.size

            # 最小分辨率过滤
            if width < min_resolution[0] or height < min_resolution[1]:
                return None, None, None, None, None

            # EXIF 信息（用 exifread 更详细）
            taken_date = None
            camera_model = None

            if EXIFREAD_AVAILABLE:
                with open(file_path, "rb") as f:
                    tags = exifread.process_file(f, details=False)

                # 拍摄时间
                date_tag = tags.get("EXIF DateTimeOriginal") or \
                           tags.get("Image DateTime")
                if date_tag:
                    try:
                        dt = datetime.strptime(str(date_tag), "%Y:%m:%d %H:%M:%S")
                        taken_date = dt.isoformat()
                    except:
                        pass

                # 相机型号
                model_tag = tags.get("Image Model")
                if model_tag:
                    camera_model = str(model_tag).strip()

            return width, height, file_size, taken_date, camera_model

        except Exception:
            return None, None, None, None, None

    def _detect_style(self, folder_name: str, full_path: str = None) -> str:
        """根据文件夹名称判断风格类型"""
        folder_lower = folder_name.lower()

        for style, keywords in STYLE_KEYWORDS.items():
            for kw in keywords:
                if kw in folder_lower:
                    return style

        # 如果上级目录也分析一下
        if full_path:
            parent = Path(full_path).parent.name
            if parent != folder_name:
                return self._detect_style(parent)

        return "未分类"

    def get_style_summary(self) -> dict:
        """获取风格统计"""
        styles = self.db.get_all_styles()
        summary = {}
        for style in styles:
            photos = self.db.get_photos_by_style(style)
            summary[style] = len(photos)
        return summary
