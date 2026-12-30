"""
照片精选器
- 从照片库中按风格精选最佳作品
- 支持 DeepSeek-VL 评分
- 支持手动调整
"""
import os
import json
import base64
from pathlib import Path
from typing import List, Callable

from database.sqlite_manager import SQLiteManager


class PhotoSelector:
    def __init__(self, db: SQLiteManager, on_progress: Callable = None):
        self.db = db
        self.on_progress = on_progress
        self.api_key = ""
        self.api_base = "https://api.deepseek.com/v1"

    def configure_api(self, api_key: str, api_base: str = None):
        """配置 DeepSeek API"""
        self.api_key = api_key
        if api_base:
            self.api_base = api_base

    def select_by_style(self, style: str, count: int = 25, use_ai: bool = True) -> List[dict]:
        """精选某风格的照片"""
        print(f"精选风格 [{style}] 的最佳 {count} 张照片...")

        import sqlite3
        cursor = self.db.conn.cursor()
        # 先选已评分的
        cursor.execute("""
            SELECT file_path, filename, score, caption, width, height
            FROM photos WHERE style=? AND score>0
            ORDER BY score DESC, file_path LIMIT ?
        """, (style, count * 2))
        scored = cursor.fetchall()

        if len(scored) >= count:
            # 已有评分，直接取 top
            selected = [{
                "file_path": row[0],
                "filename": row[1],
                "score": row[2],
                "caption": row[3]
            } for row in scored[:count]]
            print(f"  使用已有评分结果，选取 top {count}")
            return selected

        # 不够则从所有照片中选
        cursor.execute("""
            SELECT file_path, filename, score, caption, width, height
            FROM photos WHERE style=? ORDER BY width * height DESC, file_path LIMIT 200
        """, (style,))
        candidates = cursor.fetchall()

        if not candidates:
            print(f"  风格 [{style}] 没有找到照片")
            return []

        # AI 评分
        if use_ai and self.api_key:
            scored_photos = self._ai_score_photos(candidates, style)
        else:
            # 默认用分辨率 + 文件大小作为简单评分
            scored_photos = self._simple_score(candidates)

        # 选 top
        selected = scored_photos[:count]

        # 更新数据库评分
        for photo in selected:
            self.db.update_photo_score(
                photo["file_path"],
                photo["score"],
                photo.get("caption", "")
            )

        print(f"  精选完成: {len(selected)} 张")
        return selected

    def _simple_score(self, candidates: List[tuple]) -> List[dict]:
        """简单评分：基于分辨率+文件大小"""
        scored = []
        for row in candidates:
            file_path, filename, old_score, caption, w, h = row
            w = w or 0
            h = h or 0
            # 分辨率越高分越高，面积百万像素归一化
            mp = (w * h) / 1_000_000
            score = min(10, mp * 2)  # 5MP=10分
            scored.append({
                "file_path": file_path,
                "filename": filename,
                "score": round(score, 1),
                "caption": caption or ""
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def _ai_score_photos(self, candidates: List[tuple], style: str) -> List[dict]:
        """AI 评分"""
        print(f"  使用 AI 评分 {len(candidates)} 张照片...")

        import httpx

        scored = []
        total = len(candidates)

        for i, row in enumerate(candidates):
            file_path, filename, _, _, _, _ = row

            try:
                score, caption = self._call_vision_api(file_path, style)
                scored.append({
                    "file_path": file_path,
                    "filename": filename,
                    "score": score,
                    "caption": caption
                })
            except Exception as e:
                scored.append({
                    "file_path": file_path,
                    "filename": filename,
                    "score": 5.0,
                    "caption": ""
                })

            if self.on_progress:
                self.on_progress(i + 1, total)

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    def _call_vision_api(self, image_path: str, style: str) -> tuple:
        """调用 DeepSeek-VL API 评分照片"""
        import httpx

        # 读取图片转base64
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        prompt = f"""你是一位专业摄影评委。这是一张{style}类别的摄影作品。
请从以下维度评分（1-10分）：
1. 构图
2. 光影
3. 色彩
4. 清晰度
5. 艺术性

同时给出一句简短的中文描述（10字以内）。

请用以下JSON格式回复：
{{"score": 8.5, "caption": "夕阳下的剪影"}}"""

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
                "temperature": 0.3,
                "max_tokens": 128
            },
            timeout=30
        )

        result = response.json()
        content = result["choices"][0]["message"]["content"]

        # 解析 JSON
        try:
            data = json.loads(content)
            score = float(data.get("score", 5.0))
            caption = data.get("caption", "")
        except:
            score = 5.0
            caption = ""

        return min(10.0, max(1.0, score)), caption

    def manual_select(self, photos: List[dict], selected_indices: List[int]) -> List[dict]:
        """人工选择"""
        return [photos[i] for i in selected_indices if i < len(photos)]
