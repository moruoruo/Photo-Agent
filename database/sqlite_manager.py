"""
SQLite 数据库管理器
- 照片元数据
- 生成历史
- 用户反馈
- Skill 记录
"""
import sqlite3
import json
import os
from datetime import datetime
from typing import Optional


class SQLiteManager:
    def __init__(self, db_path: str = "data/photo_agent.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        cursor = self.conn.cursor()

        # 照片元数据
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                folder TEXT,
                style TEXT,
                width INTEGER,
                height INTEGER,
                file_size INTEGER,
                taken_date TEXT,
                camera_model TEXT,
                score REAL DEFAULT 0,
                caption TEXT,
                feature_vector_id TEXT,
                is_selected INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # 风格类别
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS styles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT,
                trigger_word TEXT,
                photo_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # Skill 记录
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS skills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                style_name TEXT,
                trigger_word TEXT,
                model_type TEXT DEFAULT 'SDXL',
                lora_path TEXT,
                config_path TEXT,
                weight_min REAL DEFAULT 0.3,
                weight_max REAL DEFAULT 1.0,
                recommended_weight REAL DEFAULT 0.8,
                sample_image TEXT,
                is_active INTEGER DEFAULT 1,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # 生成历史
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS generation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prompt TEXT NOT NULL,
                negative_prompt TEXT,
                skill_used TEXT,
                skill_weights TEXT,
                cfg_scale REAL,
                steps INTEGER,
                resolution TEXT,
                sampler TEXT,
                seed INTEGER,
                mode TEXT,
                image_path TEXT,
                user_score INTEGER,
                user_feedback TEXT,
                generated_at TEXT DEFAULT (datetime('now'))
            )
        """)

        # 用户反馈
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER,
                score INTEGER CHECK(score >= 1 AND score <= 5),
                liked_aspects TEXT,
                disliked_aspects TEXT,
                comment TEXT,
                created_at TEXT DEFAULT (datetime('now')),
                FOREIGN KEY (history_id) REFERENCES generation_history(id)
            )
        """)

        # API 使用统计
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS api_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                model TEXT,
                tokens_input INTEGER DEFAULT 0,
                tokens_output INTEGER DEFAULT 0,
                cost REAL DEFAULT 0,
                endpoint TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)

        self.conn.commit()

    # ---- 照片操作 ----
    def add_photo(self, file_path: str, filename: str, folder: str = None,
                  style: str = None, width: int = None, height: int = None,
                  file_size: int = None, taken_date: str = None,
                  camera_model: str = None) -> int:
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO photos
            (file_path, filename, folder, style, width, height, file_size, taken_date, camera_model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (file_path, filename, folder, style, width, height, file_size, taken_date, camera_model))
        self.conn.commit()
        return cursor.lastrowid

    def update_photo_score(self, file_path: str, score: float, caption: str = None):
        cursor = self.conn.cursor()
        if caption:
            cursor.execute("UPDATE photos SET score=?, caption=? WHERE file_path=?",
                           (score, caption, file_path))
        else:
            cursor.execute("UPDATE photos SET score=? WHERE file_path=?", (score, file_path))
        self.conn.commit()

    def get_photos_by_style(self, style: str, min_score: float = 0):
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT file_path, filename, score, caption FROM photos
            WHERE style=? AND score>=?
            ORDER BY score DESC
        """, (style, min_score))
        return cursor.fetchall()

    def get_all_styles(self) -> list:
        cursor = self.conn.cursor()
        cursor.execute("SELECT DISTINCT style FROM photos WHERE style IS NOT NULL")
        return [row[0] for row in cursor.fetchall() if row[0]]

    # ---- Style操作 ----
    def add_style(self, name: str, description: str = "", trigger_word: str = "") -> int:
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO styles (name, description, trigger_word)
            VALUES (?, ?, ?)
        """, (name, description, trigger_word))
        self.conn.commit()
        return cursor.lastrowid

    # ---- Skill操作 ----
    def add_skill(self, name: str, style_name: str, trigger_word: str,
                  model_type: str = "SDXL", lora_path: str = "",
                  config_path: str = "", weight_min: float = 0.3,
                  weight_max: float = 1.0, recommended_weight: float = 0.8) -> int:
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO skills
            (name, style_name, trigger_word, model_type, lora_path, config_path,
             weight_min, weight_max, recommended_weight)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name, style_name, trigger_word, model_type, lora_path, config_path,
              weight_min, weight_max, recommended_weight))
        self.conn.commit()
        return cursor.lastrowid

    def get_active_skills(self) -> list:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, name, style_name, trigger_word, model_type,
                   lora_path, weight_min, weight_max, recommended_weight, sample_image
            FROM skills WHERE is_active=1
        """)
        return [dict(zip([desc[0] for desc in cursor.description], row)) for row in cursor.fetchall()]

    def get_all_skills(self) -> list:
        """获取所有 Skill（含已禁用的）"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, name, style_name, trigger_word, model_type,
                   lora_path, config_path, weight_min, weight_max,
                   recommended_weight, sample_image, is_active
            FROM skills ORDER BY created_at DESC
        """)
        return [dict(zip([desc[0] for desc in cursor.description], row)) for row in cursor.fetchall()]

    def update_skill_status(self, skill_id: int, is_active: bool):
        cursor = self.conn.cursor()
        cursor.execute("UPDATE skills SET is_active=? WHERE id=?", (int(is_active), skill_id))
        self.conn.commit()

    def delete_skill(self, skill_id: int):
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM skills WHERE id=?", (skill_id,))
        self.conn.commit()

    # ---- 生成历史 ----
    def add_generation(self, prompt: str, negative_prompt: str = "",
                       skill_used: str = "", skill_weights: str = "",
                       cfg_scale: float = 7.0, steps: int = 30,
                       resolution: str = "1024x1024", sampler: str = "Euler_a",
                       seed: int = None, mode: str = "local",
                       image_path: str = "") -> int:
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO generation_history
            (prompt, negative_prompt, skill_used, skill_weights, cfg_scale,
             steps, resolution, sampler, seed, mode, image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (prompt, negative_prompt, json.dumps(skill_used) if isinstance(skill_used, list) else skill_used,
              json.dumps(skill_weights) if isinstance(skill_weights, dict) else skill_weights,
              cfg_scale, steps, resolution, sampler, seed, mode, image_path))
        self.conn.commit()
        return cursor.lastrowid

    def get_generation_history(self, limit: int = 50) -> list:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM generation_history ORDER BY generated_at DESC LIMIT ?
        """, (limit,))
        return [dict(zip([desc[0] for desc in cursor.description], row)) for row in cursor.fetchall()]

    # ---- 反馈 ----
    def add_feedback(self, history_id: int, score: int,
                     liked: str = "", disliked: str = "", comment: str = ""):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO feedback (history_id, score, liked_aspects, disliked_aspects, comment)
            VALUES (?, ?, ?, ?, ?)
        """, (history_id, score, liked, disliked, comment))
        self.conn.commit()

    # ---- API统计 ----
    def log_api_usage(self, provider: str, model: str,
                      tokens_input: int = 0, tokens_output: int = 0,
                      cost: float = 0, endpoint: str = ""):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO api_usage (provider, model, tokens_input, tokens_output, cost, endpoint)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (provider, model, tokens_input, tokens_output, cost, endpoint))
        self.conn.commit()

    def get_api_usage_stats(self) -> dict:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT provider, SUM(tokens_input) as total_input,
                   SUM(tokens_output) as total_output, SUM(cost) as total_cost
            FROM api_usage GROUP BY provider
        """)
        return [dict(zip([desc[0] for desc in cursor.description], row)) for row in cursor.fetchall()]

    def close(self):
        self.conn.close()
