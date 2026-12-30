"""
Prompt 构建器
- 组合基础描述 + Skill 触发词 + 风格修饰词
- 生成 Negative Prompt
- 推荐生成参数
"""
from typing import List, Optional


class PromptBuilder:
    """构建正向 Prompt 和 Negative Prompt"""

    # Negative Prompt 模板
    DEFAULT_NEGATIVE = (
        "nsfw, lowres, bad anatomy, bad hands, text, error, extra digit, "
        "fewer digits, cropped, worst quality, low quality, normal quality, "
        "jpeg artifacts, signature, watermark, username, blurry, "
        "bad proportions, extra limbs, ugly, deformed, distorted"
    )

    # 风格修饰词
    STYLE_MODIFIERS = {
        "人像": "portrait photography, professional lighting, sharp focus",
        "风光": "landscape photography, wide angle, depth of field, detailed scenery",
        "纪实": "documentary photography, candid, natural lighting, storytelling",
        "宠物": "animal photography, cute, detailed fur, sharp eyes",
        "静物": "still life photography, studio lighting, product photography",
        "建筑": "architecture photography, symmetrical, geometric lines",
    }

    # 色调修饰
    TONAL_MODIFIERS = {
        "暖色调": "warm tones, golden hour lighting, warm color palette",
        "冷色调": "cool tones, blue tint, cold color palette, teal and blue",
        "黑白": "black and white, monochrome, high contrast, grayscale",
        "复古": "vintage, retro, film grain, analog look, faded colors",
        "鲜艳": "vibrant colors, high saturation, vivid, colorful",
    }

    # 氛围修饰
    ATMOSPHERE_MODIFIERS = {
        "梦幻": "dreamy, soft focus, ethereal, romantic, mystical, magical",
        "情绪": "moody, emotional, melancholic, introspective, somber",
        "清新": "fresh, clean, airy, light, breezy, natural",
        "大气": "epic, grand, majestic, breathtaking, magnificent",
        "温馨": "cozy, warm, intimate, heartwarming, sweet",
        "暗黑": "dark, gothic, mysterious, shadowy, dramatic",
        "日系": "Japanese style, clean, minimalist, soft tones, airy",
    }

    # 摄影风格修饰
    PHOTO_STYLE_MODIFIERS = {
        "包豪斯": "bauhaus style, geometric composition, primary colors, bold abstract shapes, functional aesthetic, sharp lines",
        "剪影": "silhouette photography, backlit subject, dark foreground against bright background, dramatic contrast, rim lighting",
        "极简主义": "minimalist composition, clean lines, ample negative space, simplicity, less is more, uncluttered",
        "黑白": "black and white photography, monochrome, grayscale, no color, high contrast lighting, timeless",
        "高对比": "high contrast, dramatic lighting, deep shadows, bright highlights, chiaroscuro, punchy",
        "胶片": "film photography, film grain, analog aesthetic, natural texture, cinematic, photochemical look",
        "日系": "Japanese aesthetic, soft diffused light, airy, muted palette, clean composition, gentle tones",
        "复古": "vintage style, retro tones, warm color cast, nostalgic mood, faded colors, classic analog look",
        "低饱和": "desaturated, muted colors, subdued palette, soft tones, washed out, pastel like, gentle contrast",
        "蓝调": "cool blue tones, blue color palette, cyan tint, moody blue atmosphere, cold aesthetic",
        "黄金时刻": "golden hour, warm golden sunlight, sunset glow, warm tones, soft warm lighting, magic hour",
        "光影": "light and shadow play, dramatic lighting, strong contrast, chiaroscuro, sunlight beams, shadow patterns",
        "双重曝光": "double exposure, surreal overlay, ghostly translucent effect, multiple exposure blended, ethereal",
        "倒影": "reflection composition, mirror image, perfect symmetry, reflective surfaces, water reflection, mirrored",
        "航拍": "aerial photography, bird's eye view, top-down perspective, drone photography, elevated vantage point",
    }

    # 质量前缀
    QUALITY_PREFIX = "masterpiece, best quality, highres, extremely detailed"

    def build_prompt(self, intent: dict,
                      trigger_words: List[str] = None,
                      custom_prompt: str = "") -> str:
        """
        构建正向 Prompt
        Args:
            intent: 意图（来自 IntentParser）
            trigger_words: Skill 触发词列表
            custom_prompt: 用户自定义添加的描述
        """
        parts = []

        # 质量前缀
        parts.append(self.QUALITY_PREFIX)

        # 触发词（放在前面）
        if trigger_words:
            parts.extend(trigger_words)

        # ★ 摄影风格修饰提前 — 放在用户输入之前，SDXL 更关注开头
        photo_style = intent.get("photo_style")
        if photo_style and photo_style in self.PHOTO_STYLE_MODIFIERS:
            parts.append(f"({self.PHOTO_STYLE_MODIFIERS[photo_style]}:1.3)")

        # 用户原始输入（去除"生成/画/一张"等动词）
        raw = intent.get("raw_input", "")
        cleaned = self._clean_input(raw)
        if cleaned:
            parts.append(cleaned)

        # 自定义添加
        if custom_prompt:
            parts.append(custom_prompt)

        # 风格修饰
        style = intent.get("style")
        if style in self.STYLE_MODIFIERS:
            parts.append(self.STYLE_MODIFIERS[style])

        # 色调修饰
        tonal = intent.get("tonal")
        if tonal in self.TONAL_MODIFIERS:
            parts.append(self.TONAL_MODIFIERS[tonal])

        # 氛围修饰
        atmosphere = intent.get("atmosphere")
        if atmosphere in self.ATMOSPHERE_MODIFIERS:
            parts.append(self.ATMOSPHERE_MODIFIERS[atmosphere])

        # 性别
        gender = intent.get("gender")
        if gender:
            parts.append(f"1{gender}")

        return ", ".join(parts)

    def build_negative_prompt(self, intent: dict = None,
                               custom_negative: str = "") -> str:
        """构建 Negative Prompt"""
        parts = [self.DEFAULT_NEGATIVE]

        if custom_negative:
            parts.append(custom_negative)

        return ", ".join(parts)

    def recommend_params(self, intent: dict = None,
                          skill_config: dict = None) -> dict:
        """
        推荐生成参数
        """
        params = {
            "cfg_scale": 7.0,
            "steps": 24,
            "sampler": "dpmpp_2m_karras",
            "width": 1024,
            "height": 1024,
            "seed": -1,
        }

        # 根据氛围调整
        atmosphere = intent.get("atmosphere") if intent else None
        if atmosphere == "梦幻":
            params["cfg_scale"] = 6.0
            params["steps"] = 26
        elif atmosphere == "情绪":
            params["cfg_scale"] = 8.0
        elif atmosphere == "暗黑":
            params["cfg_scale"] = 8.5

        # 根据风格调整
        style = intent.get("style") if intent else None
        if style == "人像":
            params["cfg_scale"] = 6.5
        elif style == "风光":
            params["cfg_scale"] = 7.5
            params["steps"] = 26

        # 使用 Skill 推荐权重
        if skill_config:
            rec_w = skill_config.get("recommended_weight")
            if rec_w:
                params["lora_weight"] = rec_w

        return params

    def _clean_input(self, text: str) -> str:
        """清理用户输入"""
        import re
        # 去掉常见的开头动词（兼容中英文括号）
        text = re.sub(r"^(?:帮我|给我|请|生成|画|制作|创建|做|来|要)[（(]?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^(?:一张|一个|一副|一幅)[（(]?", "", text, flags=re.IGNORECASE)
        # 去掉结尾的标点
        text = re.sub(r"[。，！？,\.!?]+$", "", text)
        return text.strip()

    def build_full_prompt(self, intent: dict,
                           skills: List[dict] = None,
                           custom_prompt: str = "",
                           custom_negative: str = "") -> dict:
        """
        一站式构建完整 Prompt
        返回包含 prompt, negative_prompt, params 的 dict
        """
        trigger_words = [s.get("trigger_word", s["name"]) for s in skills] if skills else None

        prompt = self.build_prompt(intent, trigger_words, custom_prompt)
        negative = self.build_negative_prompt(intent, custom_negative)

        # 如果有多个 Skill，设置混合权重
        skill_weights = {}
        if skills:
            if len(skills) == 1:
                params = self.recommend_params(intent, skills[0])
                skill_weights[skills[0]["name"]] = params.get("lora_weight", 0.8)
            else:
                params = self.recommend_params(intent)
                # 均分权重
                w = 0.8 / len(skills)
                for s in skills:
                    skill_weights[s["name"]] = w
                # 主角 Skill 权重稍高
                if len(skills) >= 2:
                    skill_weights[skills[0]["name"]] = w * 1.5
        else:
            params = self.recommend_params(intent)

        return {
            "prompt": prompt,
            "negative_prompt": negative,
            "cfg_scale": params.get("cfg_scale", 7.0),
            "steps": params.get("steps", 24),
            "sampler": params.get("sampler", "dpmpp_2m_karras"),
            "width": params.get("width", 1024),
            "height": params.get("height", 1024),
            "seed": params.get("seed", -1),
            "skill_weights": skill_weights
        }
