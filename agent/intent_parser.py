"""
意图解析器
- 解析用户输入的文本
- 提取关键信息（风格、场景、色调、氛围）
- 支持多种输入格式
"""
import re
import json


# 关键词词典
STYLE_KEYWORDS = {
    "人像": ["人像", "portrait", "人物", "头像", "写真", "人体", "模特", "face", "全身", "半身"],
    "风光": ["风光", "landscape", "风景", "自然", "山水", "海", "日落", "日出", "天空", "森林", "山"],
    "纪实": ["纪实", "documentary", "街拍", "街头", "street", "人文", "纪实摄影"],
    "宠物": ["宠物", "cat", "dog", "猫咪", "狗狗", "动物"],
    "静物": ["静物", "still", "产品", "商品", "美食", "food", "物品"],
    "建筑": ["建筑", "architecture", "室内", "interior", "城市", "楼"],
}

SCENE_KEYWORDS = {
    "海边": ["海", "海滩", "沙滩", "海岸", "海洋", "海滨"],
    "城市": ["城市", "街道", "都市", " downtown", "夜景"],
    "森林": ["森林", "树林", "丛林", "树木"],
    "室内": ["室内", "房间", "屋内", "studio"],
    "日落": ["日落", "夕阳", "黄昏", "晚霞", "sunset"],
    "雪景": ["雪", "雪景", "雪山", "雪地"],
    "花海": ["花", "花园", "花海"],
}

TONAL_KEYWORDS = {
    "暖色调": ["暖", "温暖", "暖色", "金色", "黄昏", "日落", "暖黄"],
    "冷色调": ["冷", "冷色", "蓝色", "蓝调", "清冷", "阴天"],
    "黑白": ["黑白", "mono", "单色", "灰度"],
    "复古": ["复古", "怀旧", "胶片", "复古色", "旧照片", "日系"],
    "鲜艳": ["鲜艳", "高饱和", "饱和", "彩色", "活力"],
}

ATMOSPHERE_KEYWORDS = {
    "梦幻": ["梦幻", "朦胧", "柔焦", "唯美", "浪漫", "dreamy"],
    "情绪": ["情绪", "忧郁", "孤独", "伤感", "阴郁", "沉思"],
    "清新": ["清新", "清透", "自然", "清爽", "干净"],
    "大气": ["大气", "壮丽", "震撼", "宏伟", "磅礴"],
    "温馨": ["温馨", "温暖", "甜蜜", "幸福"],
    "暗黑": ["暗黑", "黑暗", "压抑", "神秘", "哥特"],
    "日系": ["日系", "日式", "小清新", "简约"],
}


class IntentParser:
    """解析用户生成意图"""

    def parse(self, user_input: str) -> dict:
        """
        解析用户输入
        Example:
            输入: "帮我生成一张海边日落人像，暖色调，梦幻感"
            输出: {
                "style": "人像",
                "scene": "海边日落",
                "tonal": "暖色调",
                "atmosphere": "梦幻",
                "raw_input": "帮我生成一张海边日落人像，暖色调，梦幻感"
            }
        """
        intent = {
            "style": None,
            "scene": None,
            "tonal": None,
            "atmosphere": None,
            "raw_input": user_input,
            "quality": "masterpiece, best quality",
        }

        text = user_input.lower()

        # 匹配风格
        intent["style"] = self._match_keywords(text, STYLE_KEYWORDS)

        # 匹配场景
        intent["scene"] = self._match_keywords(text, SCENE_KEYWORDS)

        # 匹配色调
        intent["tonal"] = self._match_keywords(text, TONAL_KEYWORDS)

        # 匹配氛围
        intent["atmosphere"] = self._match_keywords(text, ATMOSPHERE_KEYWORDS)

        # 检测性别
        if any(w in text for w in ["女", "女生", "女孩", "女人", "少女", "小姐姐"]):
            intent["gender"] = "female"
        elif any(w in text for w in ["男", "男生", "男孩", "男人", "帅哥"]):
            intent["gender"] = "male"

        return intent

    def _match_keywords(self, text: str, keyword_dict: dict) -> str:
        """匹配关键词"""
        for category, keywords in keyword_dict.items():
            for kw in keywords:
                if kw.lower() in text:
                    return category
        return None

    def _call_llm_with_retry(self, api_base: str, api_key: str, prompt: str,
                              model: str = "deepseek-chat",
                              max_retries: int = 3,
                              base_delay: float = 2.0) -> dict | None:
        """调用 LLM API 带指数退避重试，专治 peer closed connection"""
        import httpx
        import time

        for attempt in range(max_retries):
            try:
                response = httpx.post(
                    f"{api_base}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": "你是一个专业的摄影需求分析助手，只输出JSON。"},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": 0.1,
                        "max_tokens": 256
                    },
                    timeout=60
                )
                return response.json()

            except httpx.TimeoutException:
                print(f"[LLM] 超时 (attempt {attempt + 1}/{max_retries})")
            except httpx.NetworkError as e:
                print(f"[LLM] 网络错误 (attempt {attempt + 1}/{max_retries}): {e}")
            except Exception as e:
                print(f"[LLM] 未知错误 (attempt {attempt + 1}/{max_retries}): {e}")

            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"[LLM] {delay:.0f}s 后重试...")
                time.sleep(delay)

        return None

    def parse_with_llm(self, user_input: str, api_key: str = "", api_base: str = "https://api.deepseek.com/v1") -> dict:
        """用 LLM 解析（更准确）"""
        if not api_key:
            return self.parse(user_input)

        import json

        prompt = f"""请解析用户的图像生成需求，提取结构化信息。
用户输入: "{user_input}"

请输出为 JSON 格式，包含以下字段（没有则留空）：
- style: 摄影风格（人像/风光/纪实/宠物/建筑/静物/创意）
- scene: 场景描述（如海边、城市、森林、室内）
- tonal: 色调（暖色调/冷色调/黑白/复古/鲜艳）
- atmosphere: 氛围（梦幻/情绪/清新/大气/温馨/暗黑）
- details: 其他关键细节

示例输出：
{{"style": "人像", "scene": "海边日落", "tonal": "暖色调", "atmosphere": "梦幻", "details": ""}}"""

        result = self._call_llm_with_retry(api_base, api_key, prompt)
        if result:
            try:
                content = result["choices"][0]["message"]["content"]
                json_match = re.search(r"\{.*\}", content, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group())
                    parsed["raw_input"] = user_input
                    if "quality" not in parsed:
                        parsed["quality"] = "masterpiece, best quality"
                    return parsed
            except (KeyError, IndexError, json.JSONDecodeError) as e:
                print(f"LLM 响应解析失败: {e}")

        print("LLM 解析失败，使用规则解析")
        return self.parse(user_input)
