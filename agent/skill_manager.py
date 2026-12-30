"""
Skill 管理器
- 扫描加载所有可用 LoRA
- 根据意图匹配最佳 Skill
- 支持多 Skill 混合
"""
import os
import yaml
import json
from pathlib import Path
from typing import List, Optional

from database.sqlite_manager import SQLiteManager


class SkillManager:
    def __init__(self, db: SQLiteManager, skills_dir: str = "skills"):
        self.db = db
        self.skills_dir = skills_dir
        self._skills_cache = None

    def scan_skills(self, force: bool = False) -> List[dict]:
        """扫描 skills/ 目录下的所有 LoRA"""
        if self._skills_cache and not force:
            return self._skills_cache

        known = {s["name"] for s in self.db.get_all_skills()}
        if os.path.exists(self.skills_dir):
            for f in os.listdir(self.skills_dir):
                if f.endswith(".safetensors"):
                    name = Path(f).stem
                    config_path = os.path.join(self.skills_dir, f"{name}.yaml")

                    # 检查数据库里是否有
                    if name not in known:
                        skill_info = {
                            "id": None,
                            "name": name,
                            "style_name": name.replace("_", " ").title(),
                            "trigger_word": "",
                            "model_type": "SDXL",
                            "lora_path": os.path.join(self.skills_dir, f),
                            "config_path": config_path if os.path.exists(config_path) else "",
                            "weight_min": 0.3,
                            "weight_max": 1.0,
                            "recommended_weight": 0.8,
                            "sample_image": "",
                            "is_active": True
                        }

                        # 如果有 config 文件，读取更多信息
                        if os.path.exists(config_path):
                            with open(config_path, "r", encoding="utf-8") as cf:
                                config = yaml.safe_load(cf) or {}
                            fields = {"style_name", "trigger_word", "model_type",
                                      "weight_min", "weight_max", "recommended_weight"}
                            skill_info.update({k: v for k, v in config.items() if k in fields})

                        # 入库
                        self.db.add_skill(
                            name=name,
                            style_name=skill_info["style_name"],
                            trigger_word=skill_info["trigger_word"],
                            model_type=skill_info["model_type"],
                            lora_path=skill_info["lora_path"],
                            config_path=config_path,
                            weight_min=skill_info["weight_min"],
                            weight_max=skill_info["weight_max"],
                            recommended_weight=skill_info["recommended_weight"]
                        )

        skills = [s for s in self.db.get_active_skills() if os.path.isfile(s.get("lora_path") or "")]
        self._skills_cache = skills
        return skills

    def match_skills(self, intent: dict) -> List[dict]:
        """根据意图匹配合适的 Skill"""
        skills = self.scan_skills()
        if not skills:
            return []

        style = (intent.get("style") or "").lower()
        scene = (intent.get("scene") or "").lower()
        atmosphere = (intent.get("atmosphere") or "").lower()

        scored = []
        for skill in skills:
            score = 0.5  # 基础分
            skill_style = skill["style_name"].lower()
            trigger = skill.get("trigger_word", "").lower()

            # 风格匹配
            if style and (style in skill_style or style in trigger):
                score += 0.3

            # 场景匹配
            if scene and scene in skill_style:
                score += 0.1

            # 氛围匹配
            if atmosphere and atmosphere in skill_style:
                score += 0.1

            scored.append((score, skill))

        # 排序取最佳
        scored.sort(key=lambda x: x[0], reverse=True)
        best = [s[1] for s in scored if s[0] > 0.5]

        return best[:3]  # 最多返回 3 个

    def get_skill_by_name(self, name: str) -> Optional[dict]:
        """通过名称获取 Skill"""
        skills = self.scan_skills()
        for s in skills:
            if s["name"] == name:
                return s
        return None

    def get_skill_mix(self, skill_names: List[str],
                       weights: List[float] = None) -> List[dict]:
        """获取 Skill 混合配置"""
        if weights is None:
            weights = [1.0 / len(skill_names)] * len(skill_names)

        mix = []
        for name, weight in zip(skill_names, weights):
            skill = self.get_skill_by_name(name)
            if skill:
                mix.append({
                    "skill": skill,
                    "weight": weight
                })
        return mix

    def create_skill_config(self, name: str, style_name: str,
                             trigger_word: str, lora_path: str,
                             model_type: str = "SDXL",
                             weight_min: float = 0.3,
                             weight_max: float = 1.0,
                             recommended_weight: float = 0.8) -> str:
        """创建 Skill 配置文件"""
        config = {
            "name": name,
            "style_name": style_name,
            "trigger_word": trigger_word,
            "model_type": model_type,
            "lora_path": lora_path,
            "weight_min": weight_min,
            "weight_max": weight_max,
            "recommended_weight": recommended_weight,
            "applicable_scenes": [],    # 适用场景
            "applicable_atmospheres": [],  # 适用氛围
            "description": f"{style_name} 风格的 LoRA 模型"
        }

        config_path = os.path.join(self.skills_dir, f"{name}.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

        # 入库
        self.db.add_skill(
            name=name,
            style_name=style_name,
            trigger_word=trigger_word,
            model_type=model_type,
            lora_path=lora_path,
            config_path=config_path,
            weight_min=weight_min,
            weight_max=weight_max,
            recommended_weight=recommended_weight
        )

        return config_path

    def delete_skill(self, skill_id: int, delete_file: bool = False):
        """删除 Skill"""
        # 查所有 Skill（含禁用的）
        all_skills = self.db.get_all_skills()
        skill = next((s for s in all_skills if s["id"] == skill_id), None)
        if skill and delete_file:
            if skill.get("lora_path") and os.path.exists(skill["lora_path"]):
                os.remove(skill["lora_path"])
            if skill.get("config_path") and os.path.exists(skill["config_path"]):
                os.remove(skill["config_path"])

        self.db.delete_skill(skill_id)
        self._skills_cache = None
