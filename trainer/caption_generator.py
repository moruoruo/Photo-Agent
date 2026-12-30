"""
描述生成器
- 调用 DeepSeek-VL 为精选照片生成描述
- 添加触发词（trigger word）
- 按 Kohya_ss 格式组织
"""
import os
import json
import base64
from pathlib import Path
from typing import List, Callable


class CaptionGenerator:
    def __init__(self, on_progress: Callable = None):
        self.on_progress = on_progress
        self.api_key = ""
        self.api_base = "https://api.deepseek.com/v1"

    def configure_api(self, api_key: str, api_base: str = None):
        self.api_key = api_key
        if api_base:
            self.api_base = api_base

    def generate_captions(self, photos: List[dict], trigger_word: str,
                          style: str, output_dir: str,
                          batch_callback: Callable = None) -> list:
        """
        为精选照片生成描述文本
        - photos: 精选照片列表
        - trigger_word: 如 "xw_portrait_style"
        - style: 风格名称
        - output_dir: 输出目录
        返回: [{"file_path": ..., "caption": ..., "txt_path": ...}, ...]
        """
        os.makedirs(output_dir, exist_ok=True)

        import httpx

        results = []
        total = len(photos)

        for i, photo in enumerate(photos):
            file_path = photo["file_path"]
            filename = Path(file_path).stem

            try:
                # 生成描述
                description = self._generate_single_caption(file_path, style)

                # 加上触发词
                full_caption = f"{trigger_word}, {description}"

                # 保存 .txt 文件
                txt_path = os.path.join(output_dir, f"{filename}.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(full_caption)

                # 复制/链接图片到输出目录（Kohya_ss 要求图 + txt 在同目录）
                import shutil
                img_dst = os.path.join(output_dir, Path(file_path).name)
                if not os.path.exists(img_dst):
                    shutil.copy2(file_path, img_dst)

                results.append({
                    "file_path": file_path,
                    "img_path": img_dst,
                    "txt_path": txt_path,
                    "caption": full_caption,
                    "description": description
                })

            except Exception as e:
                print(f"  [跳过] {filename}: {e}")
                # 生成一个基础描述
                fallback_caption = f"{trigger_word}, {style} style photo"
                txt_path = os.path.join(output_dir, f"{filename}.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(fallback_caption)

                img_dst = os.path.join(output_dir, Path(file_path).name)
                if not os.path.exists(img_dst):
                    try:
                        import shutil
                        shutil.copy2(file_path, img_dst)
                    except:
                        pass

                results.append({
                    "file_path": file_path,
                    "img_path": img_dst,
                    "txt_path": txt_path,
                    "caption": fallback_caption,
                    "description": description if 'description' in locals() else style
                })

            if self.on_progress:
                self.on_progress(i + 1, total)
            if batch_callback:
                batch_callback(i + 1, total)

        return results

    def _generate_single_caption(self, image_path: str, style: str) -> str:
        """调用 API 生成单张图片描述"""
        import httpx

        if not self.api_key:
            return f"{style} style photo"
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        prompt = f"""你是一位专业摄影描述师。请用中文描述这张{style}类照片。
要求：
- 描述画面内容（人物/景物/物体）
- 描述摄影技巧（构图、光线、色调）
- 描述氛围和情绪
- 长度 15-30 字
- 只输出描述文字，不要其他内容"""

        response = httpx.post(
            f"{self.api_base}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "deepseek-vl2",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{img_b64}"
                        }}
                    ]
                }],
                "temperature": 0.5,
                "max_tokens": 128
            },
            timeout=30
        )

        result = response.json()
        caption = result["choices"][0]["message"]["content"]

        # 清理：去掉多余空格、换行
        caption = caption.strip().replace("\n", " ").replace("\r", "")
        return caption

    def generate_batch_captions_local(self, photos: List[dict], trigger_word: str,
                                       output_dir: str) -> list:
        """
        不用 API 的本地批量生成（降级方案）
        使用文件名+风格生成简单描述
        """
        os.makedirs(output_dir, exist_ok=True)
        results = []

        for photo in photos:
            file_path = photo["file_path"]
            filename = Path(file_path).stem

            # 简单描述
            style = photo.get("style", "摄影")
            description = f"{style}风格照片，文件名{filename}"

            full_caption = f"{trigger_word}, {description}"

            txt_path = os.path.join(output_dir, f"{filename}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(full_caption)

            import shutil
            img_dst = os.path.join(output_dir, Path(file_path).name)
            if not os.path.exists(img_dst):
                shutil.copy2(file_path, img_dst)

            results.append({
                "file_path": file_path,
                "img_path": img_dst,
                "txt_path": txt_path,
                "caption": full_caption
            })

        return results
