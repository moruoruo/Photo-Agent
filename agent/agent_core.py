"""
Agent 大脑核心
- 统筹调度所有模块
- 理解意图 → 匹配 Skill → 构建 Prompt → 调度生成 → 收集反馈
"""
import os
import yaml
import logging
from pathlib import Path
from typing import Optional
from PIL import Image
from trainer.framing import ANCHORS, frame_image

from database.sqlite_manager import SQLiteManager

logger = logging.getLogger("photo_agent")
from agent.intent_parser import IntentParser
from agent.skill_manager import SkillManager
from agent.prompt_builder import PromptBuilder
from agent.generator import Generator
from agent.feedback import FeedbackCollector


class AgentCore:
    def __init__(self, config_path: str = "config/config.yaml",
                 api_keys_path: str = "config/api_keys.yaml"):
        # 加载配置
        if config_path == "config/config.yaml" and not Path(config_path).exists():
            config_path = "config/config.example.yaml"
        self.config = self._load_config(config_path)
        self.api_keys = self._load_api_keys(api_keys_path)

        # 初始化数据库
        db_path = self.config.get("storage", {}).get("sqlite_db", "data/photo_agent.db")
        self.db = SQLiteManager(db_path)

        # 初始化各模块
        self.intent_parser = IntentParser()
        self.skill_manager = SkillManager(
            self.db,
            skills_dir=self.config.get("storage", {}).get("skills_dir", "skills")
        )
        self.prompt_builder = PromptBuilder()
        self.generator = Generator(self.db, self.config.get("generation", {}))
        self.feedback = FeedbackCollector(self.db)

        # 设置 API Key
        self._setup_api_keys()

    def _load_config(self, path: str) -> dict:
        """加载配置文件（含基本校验）"""
        if not os.path.exists(path):
            logger.warning("配置文件不存在: %s", path)
            return {}
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        # 基本校验
        required_keys = ["storage", "generation"]
        for k in required_keys:
            if k not in cfg:
                logger.warning("配置缺少 %s 段，使用默认值", k)
        return cfg

    def _load_api_keys(self, path: str) -> dict:
        """加载 API 密钥"""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _setup_api_keys(self):
        """配置各模块的 API Key"""
        # DeepSeek
        deepseek_key = self.api_keys.get("deepseek", {}).get("api_key", "")
        if deepseek_key:
            self.generator.configure_api(deepseek_key)

    # ---- 对外接口 ----

    def chat(self, user_input: str, skill_names: list = None,
             custom_prompt: str = "", custom_negative: str = "",
             output_dir: str = None,
             photo_style: str = None,
             width: int = None, height: int = None,
             cfg_scale: float = None, steps: int = None,
             seed: int = None, sampler: str = None) -> dict:
        """
        完整对话流程：理解 → 匹配 → 构建 → 生成
        Args:
            user_input: 用户输入
            skill_names: 指定使用的 Skill（可选）
            custom_prompt: 自定义正向 Prompt 补充
            custom_negative: 自定义 Negative Prompt 补充
            output_dir: 输出目录
            photo_style: 摄影风格（包豪斯/剪影/极简主义 等）
            width: 覆盖生成宽度
            height: 覆盖生成高度
        """
        # 1. 理解意图
        print(f"[Agent] 解析意图: {user_input}")
        if output_dir is None:
            output_dir = self.config.get("storage", {}).get("outputs_dir", "data/outputs")
        os.makedirs(output_dir, exist_ok=True)
        dk = self.api_keys.get("deepseek", {})
        intent = self.intent_parser.parse_with_llm(
            user_input,
            dk.get("api_key", ""),
            dk.get("api_base", "https://api.deepseek.com/v1")
        )
        if photo_style:
            intent["photo_style"] = photo_style
        print(f"[Agent] 意图: {intent}")

        # 2. 匹配 Skill
        if skill_names is not None:
            skills = []
            for name in skill_names:
                s = self.skill_manager.get_skill_by_name(name)
                if s:
                    skills.append(s)
        else:
            skills = self.skill_manager.match_skills(intent)
        print(f"[Agent] 匹配 Skill: {[s['name'] for s in skills]}")

        # 3. 构建 Prompt
        prompt_data = self.prompt_builder.build_full_prompt(
            intent, skills, custom_prompt, custom_negative
        )
        # 覆盖分辨率
        if width and height:
            prompt_data["width"] = width
            prompt_data["height"] = height
        # 覆盖生成参数（用户 UI 调整）
        if cfg_scale is not None:
            prompt_data["cfg_scale"] = cfg_scale
        if steps is not None:
            prompt_data["steps"] = steps
        if seed is not None:
            prompt_data["seed"] = seed
        if sampler is not None:
            prompt_data["sampler"] = sampler
        print(f"[Agent] Prompt: {prompt_data['prompt'][:100]}...")

        # 4. 生成
        result = self.generator.generate(prompt_data, skills, output_dir)

        # 5. 返回完整结果
        result.update({
            "intent": intent,
            "prompt_data": prompt_data,
            "skills_used": [s["name"] for s in skills] if skills else [],
            "skill_details": skills if skills else [],
        })
        return result

    def scan_folder(self, folder_path: str, on_photo_scanned=None) -> list:
        """
        只扫描文件夹，返回排好序的照片信息列表
        on_photo_scanned(current_index, total, filepath) - 每张照片回调
        """
        from trainer.photo_scanner import image_paths
        all_paths = list(image_paths(folder_path))
        total = len(all_paths)
        photo_info = []

        for i, fp in enumerate(all_paths):
            try:
                with Image.open(fp) as img:
                    w, h = img.size
                    score = (w * h) / 1_000_000
                    photo_info.append({
                        "file_path": str(fp),
                        "filename": fp.name,
                        "width": w, "height": h,
                        "size_mb": round(fp.stat().st_size / 1024 / 1024, 1),
                        "score": round(min(10, score * 2), 1)
                    })
            except (OSError, ValueError, Image.DecompressionBombError):
                pass

            if on_photo_scanned:
                on_photo_scanned(i + 1, total, str(fp))

        photo_info.sort(key=lambda x: -x["score"])
        return photo_info

    def source_folder(self, folder_path):
        source = Path(folder_path).expanduser().resolve()
        root = Path(self.config.get("training", {}).get("output_dir", "data/training")).resolve()
        if not str(folder_path).strip() or not source.is_dir():
            raise ValueError("Photo folder not found / 请选择有效的照片目录")
        if root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError("Keep source photos separate from the training directory / 请单独选取原片目录")
        return source

    def preview_framing(self, folder_path, framing="center"):
        """Render up to six decodable files in export order without writing a kit."""
        if framing not in ANCHORS:
            raise ValueError("Unknown framing / 无效裁剪方向")
        photos = self.scan_folder(self.source_folder(folder_path))
        proofs = []
        for photo in photos:
            try:
                proof, details = frame_image(photo["file_path"], framing, preview=True)
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            proofs.append((proof, details))
            if len(proofs) == 6:
                break
        if not proofs:
            raise ValueError("No readable images / 没有可用照片")
        return proofs

    def train_from_folder(self, folder_path: str, style_name: str = None,
                           trigger_word: str = None, photo_count: int = 30,
                           use_ai: bool = False, on_step=None,
                           pre_scanned=None, use_all_photos=True, model_type=None,
                           framing: str = "center") -> dict:
        """Build one isolated training kit. No trainer or GPU process is launched."""
        import json
        import re
        import tempfile
        from trainer.data_preparer import DataPreparer
        from trainer.config_generator import ConfigGenerator

        def step(msg, pct):
            if on_step:
                on_step(msg, pct)

        if framing not in ANCHORS:
            return {"error": "Unknown framing / 无效裁剪方向"}
        try:
            source = self.source_folder(folder_path) if pre_scanned is None else Path(folder_path).resolve()
        except (ValueError, OSError) as exc:
            return {"error": str(exc)}
        style_name = (style_name or source.name).strip()
        if (not re.fullmatch(r"[\w][\w .~-]{0,63}", style_name)
                or style_name.endswith(".") or style_name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL",
                    *(f"{word}{n}" for word in ("COM", "LPT") for n in range(1, 10))}):
            return {"error": "Use a short style name with letters, numbers, spaces, _ or -."}
        trigger_word = (trigger_word or "").strip() or "pa_" + style_name.lower().replace(" ", "_")
        if len(trigger_word) > 100 or any(c in trigger_word for c in "\r\n\x00"):
            return {"error": "Use a single line of up to 100 characters for the trigger."}
        training = self.config.get("training", {})
        model = model_type or training.get("base_model", "SDXL")
        if model not in ("SDXL", "FLUX"):
            return {"error": "Unknown model type."}
        root = Path(training.get("output_dir", "data/training")).resolve()
        if pre_scanned is None:
            step("Scanning / 正在扫描", 5)
            scanned = 0

            def count(i, total, path):
                nonlocal scanned
                scanned = total
            photo_info = self.scan_folder(source, count)
        else:
            photo_info = [dict(item) for item in pre_scanned]
            scanned = len(photo_info)
        total_found = len(photo_info)
        if not total_found:
            return {"error": "No readable images / 没有可用照片"}
        results = {"style": style_name, "trigger_word": trigger_word, "folder": str(source), "steps": {}}
        if use_ai and not self.api_keys.get("deepseek", {}).get("api_key"):
            return {"error": "Configure a vision API key or turn off online analysis / 请关闭在线分析或配置密钥"}

        # Optional remote analysis uses a subset, other photos use a local template.
        deepseek_key = self.api_keys.get("deepseek", {}).get("api_key", "")
        api_base = self.api_keys.get("deepseek", {}).get("api_base", "https://api.deepseek.com/v1")

        if use_ai and deepseek_key and total_found > 0:
            # 检查是否已有预分析结果
            has_analysis = any(p.get("ai_analyzed") for p in photo_info[:5])

            if not has_analysis:
                # 前 10% 照片参与 AI 风格描述学习
                sample_size = min(max(int(total_found * 0.1), 30), 500)
                sample_size = min(sample_size, total_found)
                sample = photo_info[:sample_size]
                step(f"AI 分析前 {sample_size} 张（前 {int(sample_size/total_found*100)}%）...", 35)

                # 给样本照片逐张评分+描述
                ai_scored = self._ai_score_and_caption(
                    sample, style_name, sample_size,
                    deepseek_key, api_base,
                    lambda c, t: step(f"AI分析: {c}/{t}", 42 + int(13 * c / t))
                )

                # 合并结果回全量数据
                ai_map = {p["file_path"]: p for p in ai_scored}
                for p in photo_info:
                    if p["file_path"] in ai_map:
                        p["ai_score"] = ai_map[p["file_path"]].get("ai_score", p["score"])
                        p["caption"] = ai_map[p["file_path"]].get("caption", "")
                        p["ai_analyzed"] = bool(p.get("caption"))
                    else:
                        p["ai_score"] = p["score"]
                        p["caption"] = f"{style_name} style photo, high quality"
                        p["ai_analyzed"] = False
            else:
                step("AI 分析结果已就绪，直接使用", 55)
        else:
            step("跳过 AI 分析", 55)
            for p in photo_info:
                p["ai_score"] = p["score"]
                p["caption"] = p.get("caption") or f"{style_name} style photo"
                p["ai_analyzed"] = False

        # 全量模式：使用所有照片
        if use_all_photos:
            selected = photo_info
            step(f"全量模式：{len(selected)} 张全部用于训练", 55)
        else:
            # 精选模式：取最高分的前 N 张
            photo_info.sort(key=lambda x: -x.get("ai_score", x["score"]))
            selected = photo_info[:photo_count]
            step(f"精选模式：从 {total_found} 张中选 top {len(selected)}", 55)

        if not selected:
            return {"error": "没有可用照片", **results}

        results["steps"]["selection"] = {"count": len(selected), "total": total_found}

        root.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="run_", dir=root))
        for item in selected:
            description = item.get("caption") or f"{style_name} style photo"
            item["caption"] = f"{trigger_word}, {description}"
        step("Building image and caption pairs / 正在裁剪与标注", 60)
        preparer = DataPreparer(lambda n, total: step(f"Crop / 裁剪 {n}/{total}", 60 + int(30*n/total)))
        prepared = preparer.prepare_training_data(selected, style_name, str(run), framing=framing)
        count = prepared["prepared"]
        if not count:
            return {"error": "No images could be decoded / 无法解码所选照片"}
        results["steps"]["caption"] = {"count": count}
        results["steps"]["preparation"] = prepared
        repeat = 1 if count >= 500 else (2 if count >= 100 else 5)
        kohya = preparer.organize_for_kohya(prepared, style_name, trigger_word,
                                            str(run), repeat_count=repeat, move_staged=True)
        results["steps"]["kohya_format"] = kohya
        prepared["img_dir"] = kohya["image_folder"]
        step("Writing configuration / 正在生成配置", 95)
        checkpoint = self.config.get("generation", {}).get("model_id", "")
        generator = ConfigGenerator(checkpoint=checkpoint)
        steps = min(2000, max(500, count * 2))
        config = generator.generate(style_name, trigger_word, kohya["train_dir"],
                                    str(run / "output"), model_type=model,
                                    train_steps=steps, learning_rate=training.get("default_lr", 1e-4))
        results["steps"]["config"] = {"path": config}
        kohya_path = Path(training.get("kohya_ss_path", "tools/kohya_ss")).resolve()
        command = generator.generate_training_command(config, str(kohya_path), model)
        results["training_command"] = command
        (run / "command.txt").write_text(command + "\n", encoding="utf-8")
        # Keep the descriptor next to the kit until the user has trained the weights.
        descriptor = {"style_name": style_name, "trigger_word": trigger_word, "model_type": model}
        (run / f"{style_name}_lora.yaml").write_text(
            yaml.safe_dump(descriptor, allow_unicode=True), encoding="utf-8")
        script = "sdxl_train_network.py" if model == "SDXL" else "flux_train_network.py"
        missing = []
        if model == "SDXL" and not Path(generator.checkpoint).is_file():
            missing.append("SDXL checkpoint")
        if model == "FLUX":
            missing.append("FLUX is experimental, configure its separate model components manually")
        for path in (kohya_path / "venv/Scripts/python.exe", kohya_path / "sd-scripts" / script):
            if not path.is_file():
                missing.append(path.name)
        if any(c in command for c in "%!"):
            missing.append("Move project away from % or ! in paths before using cmd.exe")
        frames = {Path(item["img_path"]).stem: item["framing"] for item in prepared["files"]}
        (run / "framing.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
        report = {"stage": "prepared", "style": style_name, "trigger": trigger_word,
                  "model": model, "found": scanned, "selected": len(selected), "pairs": count,
                  "framing": framing, "review_crops": sum(f["review"] for f in frames.values()),
                  "skipped": scanned - total_found + prepared["skipped"],
                  "upscaled_candidates": sum(f["upscaled"] for f in frames.values()),
                  "online_captions": sum(bool(p.get("ai_analyzed")) for p in selected),
                  "repeats": repeat, "steps": steps, "missing": missing}
        (run / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        results.update(report=report, run_dir=str(run))
        step("Dataset ready / 数据准备完成", 100)
        return results

    def _ai_score_and_caption(self, photos, style, target_count, api_key, api_base,
                               on_progress=None):
        """
        合并步骤：一次 API 调用同时完成评分 + 描述
        图片压缩后发送，大图片先 resize 到 512px
        """
        import httpx
        import base64
        import json
        import time
        from io import BytesIO

        scored = []
        total = len(photos)
        max_score_retries = 3

        for i, photo in enumerate(photos):
            ai_score = photo.get("score", 5.0)
            caption = ""

            for attempt in range(max_score_retries):
                try:
                    # 关键优化：压缩图片到 512KB 以内
                    with Image.open(photo["file_path"]) as img:
                        # 如果图片太大，先缩放到小尺寸再转 base64
                        if max(img.size) > 1024:
                            ratio = 1024 / max(img.size)
                            new_size = (int(img.width * ratio), int(img.height * ratio))
                            img = img.resize(new_size, Image.LANCZOS)

                        buf = BytesIO()
                        img.convert("RGB").save(buf, format="JPEG", quality=85)
                        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

                    prompt = (
                        f"你是一位摄影评委。用JSON格式评价这张{style}照片。\n"
                        f"{{'score': 1-10分, 'caption': '12字内中文描述画面内容'}}\n"
                        f"只输出JSON。"
                    )

                    resp = httpx.post(
                        f"{api_base}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}",
                                 "Content-Type": "application/json"},
                        json={
                            "model": "deepseek-vl2",
                            "messages": [{"role": "user", "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url",
                                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                            ]}],
                            "temperature": 0.1,
                            "max_tokens": 128
                        },
                        timeout=120
                    )

                    content = resp.json()["choices"][0]["message"]["content"]
                    try:
                        data = json.loads(content)
                        ai_score = float(data.get("score", 5.0))
                        caption = data.get("caption", "")
                    except:
                        ai_score = photo.get("score", 5.0)
                        caption = ""

                    break

                except Exception as e:
                    wait = (2 ** attempt) * 2  # 指数退避: 2s, 4s, 8s
                    if attempt < max_score_retries - 1:
                        print(f"[AI评分] 第{i+1}张重试 {attempt+2}/{max_score_retries} ({wait}s): {e}")
                        time.sleep(wait)
                    else:
                        ai_score = photo.get("score", 5.0)
                        caption = ""

            photo["ai_score"] = min(10, max(1, ai_score))
            photo["caption"] = caption
            scored.append(photo)

            if on_progress:
                on_progress(i + 1, total)

            # 每张间隔 0.5s 避免限流（之前 1s 太慢）
            time.sleep(0.5)

        scored.sort(key=lambda x: -x["ai_score"])
        return scored[:target_count]

    def train_skill_pipeline(self, style: str, photo_count: int = 25,
                              trigger_word: str = None,
                              use_ai_score: bool = False, framing: str = "center") -> dict:
        """Prepare the existing catalog selection through the same kit exporter."""
        from trainer.photo_selector import PhotoSelector
        selector = PhotoSelector(self.db)
        selected = selector.select_by_style(style, photo_count, use_ai=False)
        result = self.train_from_folder(".", style, trigger_word,
                                        pre_scanned=selected, use_ai=use_ai_score, framing=framing)
        if "error" not in result:
            with self.db.conn:
                self.db.conn.executemany("UPDATE photos SET is_selected=1 WHERE file_path=?",
                                         [(photo["file_path"],) for photo in selected])
        return result

    def get_status(self) -> dict:
        """获取系统状态"""
        skills = self.skill_manager.scan_skills()
        styles = self.db.get_all_styles()

        return {
            "skills_count": len(skills),
            "skills": [{"name": s["name"], "style": s["style_name"], "active": True} for s in skills],
            "styles_found": styles,
            "generation_mode": self.generator.mode,
            "db_path": self.db.db_path,
            "api_configured": bool(self.api_keys.get("deepseek", {}).get("api_key", ""))
        }
