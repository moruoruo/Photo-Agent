"""
训练数据准备器
- 图片统一裁剪为 1024x1024
- 按 Kohya_ss 格式组织文件夹
- 生成训练集
"""
import os
import shutil
from pathlib import Path
from typing import List, Callable
from PIL import Image, ImageOps


class DataPreparer:
    def __init__(self, on_progress: Callable = None):
        self.on_progress = on_progress

    def prepare_training_data(self, captioned_photos: List[dict],
                               style_name: str, output_dir: str,
                               target_size: int = 1024) -> dict:
        """
        准备训练数据
        - 裁剪图片为 target_size x target_size
        - 组织成 Kohya_ss 格式
        """
        img_dir = os.path.join(output_dir, "img")
        os.makedirs(img_dir, exist_ok=True)

        total = len(captioned_photos)
        prepared = []
        skipped = []

        for i, photo in enumerate(captioned_photos):
            try:
                src_img = photo.get("img_path") or photo["file_path"]
                txt_path = photo.get("txt_path", "")

                # 裁剪图片
                dst_img = os.path.join(img_dir, f"{i:05d}.jpg")
                self._crop_and_resize(src_img, dst_img, target_size)

                # 复制对应的 caption 文件
                if txt_path and os.path.exists(txt_path):
                    dst_txt = os.path.join(img_dir, f"{i:05d}.txt")
                    shutil.copy2(txt_path, dst_txt)
                else:
                    # 没有 caption 文件则创建一个
                    trigger = photo.get("trigger_word", "")
                    desc = photo.get("description", f"{style_name} style")
                    caption = photo.get("caption") or f"{trigger}, {desc}"
                    dst_txt = os.path.join(img_dir, f"{i:05d}.txt")
                    with open(dst_txt, "w", encoding="utf-8") as f:
                        f.write(caption)

                prepared.append({
                    "img_path": dst_img,
                    "txt_path": dst_txt,
                    "original": src_img
                })

            except Exception as e:
                skipped.append({"file_path": photo["file_path"], "error": str(e)})

            if self.on_progress:
                self.on_progress(i + 1, total)

        result = {
            "img_dir": img_dir,
            "total": total,
            "prepared": len(prepared),
            "skipped": len(skipped),
            "errors": skipped,
            "files": prepared
        }

        print(f"训练数据准备完成: {result['prepared']}/{total} 张成功, {result['skipped']} 张跳过")
        return result

    def _crop_and_resize(self, src: str, dst: str, target_size: int):
        """裁剪并缩放图片为正方形（先按 EXIF 摆正，否则竖拍照片会躺倒）"""
        with Image.open(src) as source:
            oriented = ImageOps.exif_transpose(source).convert("RGB")
            crop = ImageOps.fit(oriented, (target_size, target_size), Image.Resampling.LANCZOS)
            crop.info.clear()
            crop.save(dst, quality=95)

    def organize_for_kohya(self, prepared_data: dict, style_name: str,
                            trigger_word: str, output_dir: str,
                            repeat_count: int = 10, move_staged: bool = False) -> dict:
        """
        按 Kohya_ss 要求的格式组织
        全量照片时 repeat_count 应设小（1-2），精选照片可设大（5-10）
        """
        folder_name = f"{repeat_count}_{style_name}"
        kohya_root = os.path.join(output_dir, "kohya_format")
        train_dir = os.path.join(kohya_root, folder_name)
        os.makedirs(train_dir, exist_ok=True)

        transfer = shutil.move if move_staged else shutil.copy2
        for i, item in enumerate(prepared_data["files"]):
            # 重命名以保持顺序
            img_ext = Path(item["img_path"]).suffix
            new_name = f"{i:04d}{img_ext}"
            dst_img = os.path.join(train_dir, new_name)
            transfer(item["img_path"], dst_img)
            if move_staged:
                item["img_path"] = dst_img

            # caption 文件
            if os.path.exists(item["txt_path"]):
                dst_txt = os.path.join(train_dir, f"{i:04d}.txt")
                transfer(item["txt_path"], dst_txt)
                if move_staged:
                    item["txt_path"] = dst_txt

        if move_staged:
            staging = Path(prepared_data["img_dir"])
            if not any(staging.iterdir()):
                staging.rmdir()

        # NOTE: kohya 要求 train_data_dir 指向 {repeat}_{style} 的父目录，
        # 直接传 train_dir 会报 "No data found"。
        return {
            "train_dir": kohya_root,          # 传给 kohya 的 train_data_dir
            "image_folder": train_dir,        # 真正放图片/标注的目录
            "folder_name": folder_name,
            "file_count": len(prepared_data["files"]),
            "repeat_count": repeat_count,
            "effective_steps": len(prepared_data["files"]) * repeat_count
        }
