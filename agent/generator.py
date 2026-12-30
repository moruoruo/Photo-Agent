"""
生成调度器
- 优先本地 diffusers 直接生成（通过 ComfyUI venv 的 CUDA PyTorch）
- 备用 ComfyUI API
- 最后占位图预览
"""
import os
import json
import time
import random
import subprocess
from pathlib import Path
from typing import Optional

from database.sqlite_manager import SQLiteManager


class Generator:
    def __init__(self, db: SQLiteManager, config: dict = None):
        self.db = db
        self.config = config or {}
        self.mode = (config or {}).get("mode", "local")

        comfyui_config = (config or {}).get("comfyui", {})
        self.comfyui_url = comfyui_config.get("api_url", "http://127.0.0.1:8188")
        self.workflow_template = comfyui_config.get("workflow_template", "")
        self.comfyui_timeout = comfyui_config.get("timeout", 300)

        self.api_key = ""
        self._bridge_python = self._find_bridge_python()
        self._bridge_process = None      # 持久化子进程（BRIDGE_KEEPALIVE）
        self._bridge_model_id = ""       # 当前子进程加载的模型
        self._bridge_adapters = ()
        self._bridge_keepalive = True    # 启用持久化模式

    def __del__(self):
        self._kill_bridge()

    def _find_bridge_python(self) -> Optional[str]:
        """Use an explicitly selected Python environment for GPU generation."""
        candidate = os.environ.get("PHOTO_AGENT_GPU_PYTHON")
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)
        return None

    def configure_api(self, api_key: str):
        self.api_key = api_key

    # ---- 统一入口 ----

    def generate(self, prompt_data: dict,
                 skills: list = None,
                 output_dir: str = None) -> dict:
        if output_dir is None:
            output_dir = self.config.get("storage", {}).get("outputs_dir", "data/outputs")
        os.makedirs(output_dir, exist_ok=True)

        if self.mode == "local" or self.mode == "auto":
            # 1. diffusers 本地生成（子进程调用 venv）
            if self._bridge_python:
                try:
                    result = self._generate_via_bridge(prompt_data, skills, output_dir)
                    if result["success"]:
                        result["mode"] = "local"
                        # 桥接会带回 LoRA 加载/权重相关警告，透传到 UI，
                        # 避免"以为用了 LoRA、其实是 base 模型"这种静默退化。
                        if result.get("lora_warnings"):
                            result.setdefault("warnings", []).extend(result["lora_warnings"])
                        self._save_to_history(prompt_data, skills, result, "local")
                        return result
                except Exception as e:
                    print(f"[Generator] 桥接生图失败: {e}")

            # 2. ComfyUI 备用（先检查连通性）
            if self._check_comfyui_available():
                try:
                    result = self._generate_local(prompt_data, skills, output_dir)
                    if result["success"]:
                        result["mode"] = "comfyui"
                        self._save_to_history(prompt_data, skills, result, "comfyui")
                        return result
                except Exception as e:
                    print(f"[Generator] ComfyUI 失败: {e}")
            else:
                print(f"[Generator] ComfyUI 不可用（{self.comfyui_url} 无响应），跳过")

            # 3. 占位图（保底）
            result = self._generate_placeholder(prompt_data, output_dir)
            if result["success"]:
                result["mode"] = "preview"
                self._save_to_history(prompt_data, skills, result, "preview")
                return result
            return {"success": False, "error": "所有生成方式均失败", "prompt_data": prompt_data}

        # 云端
        try:
            result = self._generate_cloud(prompt_data, output_dir)
            result["mode"] = "cloud"
            self._save_to_history(prompt_data, skills, result, "cloud")
            return result
        except Exception as e:
            return {"success": False, "error": str(e), "mode": "cloud"}

    # ---- diffusers 桥接生成（子进程调用 venv） ----

    def _kill_bridge(self):
        """关闭持久化桥接子进程

        注意：Windows 上 `.venv` 的 python.exe 是启动器，
        真正跑 generate_bridge.py 并持有 7GB 模型的是它的子进程。
        只 terminate 启动器会留下一个 8~9GB 的孤儿进程（换模型/重启几次就吃满内存），
        必须整棵进程树一起杀。
        """
        if self._bridge_process and self._bridge_process.poll() is not None:
            self._bridge_process = None
        if self._bridge_process:
            pid = self._bridge_process.pid
            try:
                self._bridge_process.stdin.close()
            except Exception:
                pass
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                   capture_output=True, timeout=15)
                else:
                    self._bridge_process.terminate()
                self._bridge_process.wait(timeout=10)
            except Exception:
                try:
                    self._bridge_process.kill()
                except Exception:
                    pass
            self._bridge_process = None
            self._bridge_model_id = ""
            print("[Generator] 桥接子进程已关闭")

    def _generate_via_bridge(self, prompt_data: dict, skills: list,
                              output_dir: str) -> dict:
        """通过 ComfyUI venv 子进程调用 diffusers 生图（支持持久化进程复用模型）"""
        # 读取模型配置
        model_id = self.config.get("model_id", "")
        if not model_id or not os.path.isfile(model_id):
            raise FileNotFoundError("Set a local SDXL checkpoint in Settings → Engine.")
        cache_dir = self.config.get("diffusion", {}).get("cache_dir", "data/hf_cache")

        bridge_args = {
            "prompt": prompt_data.get("prompt", ""),
            "negative_prompt": prompt_data.get("negative_prompt", ""),
            "width": prompt_data.get("width", 1024),
            "height": prompt_data.get("height", 1024),
            "cfg_scale": prompt_data.get("cfg_scale", 7.0),
            "steps": prompt_data.get("steps", 24),
            "sampler": prompt_data.get("sampler", "dpmpp_2m_karras"),
            "seed": prompt_data.get("seed", -1),
            "output_dir": output_dir,
            "model_id": model_id,
            "cache_dir": cache_dir,
            "skills": self._prepare_skills_for_bridge(skills, prompt_data),
        }

        bridge_script = os.path.join(os.path.dirname(__file__), "..", "generate_bridge.py")

        # 持久化模式：复用已有进程
        if self._bridge_keepalive and self._bridge_python:
            # 如果模型变了，重启进程
            adapters = tuple((item["name"], item["lora_path"]) for item in bridge_args["skills"])
            if self._bridge_process and (self._bridge_model_id != model_id or self._bridge_adapters != adapters):
                print(f"[Generator] 模型切换: {self._bridge_model_id} → {model_id}，重启桥接进程")
                self._kill_bridge()

            if self._bridge_process and self._bridge_process.poll() is not None:
                print("[Generator] 桥接进程已退出，重新启动")
                self._bridge_process = None

            if not self._bridge_process:
                env = os.environ.copy()
                env["BRIDGE_KEEPALIVE"] = "1"
                # 子进程日志含中文；父进程若按系统 ANSI(GBK) 解码会直接抛
                # "'gbk' codec can't decode ..." 并被当成生图失败 -> 永远回退占位图。
                env["PYTHONIOENCODING"] = "utf-8"
                env["PYTHONUTF8"] = "1"
                self._bridge_process = subprocess.Popen(
                    [self._bridge_python, "-u", bridge_script],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                self._bridge_model_id = model_id
                self._bridge_adapters = adapters
                print(f"[Generator] 桥接持久化进程已启动")

            # 发送请求
            try:
                self._bridge_process.stdin.write(json.dumps(bridge_args) + "\n")
                self._bridge_process.stdin.flush()

                # 读取 RESULT 行
                for raw_line in self._bridge_process.stdout:
                    line = raw_line.strip()
                    if line.startswith("RESULT:"):
                        return json.loads(line[7:])
                # 进程可能挂了
                print("[Generator] 桥接进程未返回结果，尝试单次模式")
                self._kill_bridge()
            except BrokenPipeError:
                print("[Generator] 桥接管道断开，回退到单次模式")
                self._kill_bridge()

        # 单次模式（或持久化回退）
        run_env = os.environ.copy()
        run_env["PYTHONIOENCODING"] = "utf-8"
        run_env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            [self._bridge_python, "-u", bridge_script],
            input=json.dumps(bridge_args),
            capture_output=True, text=True, timeout=600,
            encoding="utf-8", errors="replace", env=run_env,
        )

        for line in proc.stdout.splitlines():
            if line.startswith("RESULT:"):
                return json.loads(line[7:])

        print(f"[Bridge] stdout: {proc.stdout[-500:]}")
        print(f"[Bridge] stderr: {proc.stderr[-500:]}")
        return {"success": False, "error": "桥接脚本未返回结果"}

    def _prepare_skills_for_bridge(self, skills: list, prompt_data: dict) -> list:
        """将 skills 转为桥接脚本可用的 LoRA 参数列表"""
        if not skills:
            return []
        result = []
        for s in skills:
            lora_path = s.get("lora_path", "")
            if lora_path and not os.path.isabs(lora_path):
                lora_path = os.path.join(os.path.dirname(__file__), "..", lora_path)
            if lora_path and not os.path.exists(lora_path):
                print(f"[Generator] LoRA 文件不存在，跳过: {lora_path}")
                continue
            result.append({
                "name": s.get("name", "unknown"),
                "lora_path": lora_path,
                "weight": prompt_data.get("skill_weights", {}).get(s["name"], s.get("recommended_weight", 0.8))
            })
        return result

    # ---- ComfyUI 生成 ----

    def _check_comfyui_available(self) -> bool:
        """检查 ComfyUI 服务是否在运行"""
        if not self.comfyui_url:
            return False
        try:
            import httpx
            r = httpx.get(f"{self.comfyui_url}/", timeout=3)
            return r.status_code < 500
        except Exception:
            return False

    def _generate_local(self, prompt_data: dict, skills: list,
                         output_dir: str) -> dict:
        import httpx
        workflow = self._prepare_workflow(prompt_data, skills)
        response = httpx.post(
            f"{self.comfyui_url}/prompt",
            json={"prompt": workflow}, timeout=30
        )
        response.raise_for_status()
        prompt_id = response.json().get("prompt_id")
        if not prompt_id:
            return {"success": False, "error": "ComfyUI 未返回 prompt_id"}
        image = self._poll_comfyui(prompt_id, max_retries=max(1, int(self.comfyui_timeout) // 2))
        if not image:
            return {"success": False, "error": "生成超时"}
        from io import BytesIO
        from PIL import Image
        from uuid import uuid4
        params = {k: image[k] for k in ("filename", "subfolder", "type") if k in image}
        response = httpx.get(f"{self.comfyui_url}/view", params=params, timeout=60)
        response.raise_for_status()
        image_path = os.path.join(output_dir, f"comfy_{uuid4().hex}.png")
        with Image.open(BytesIO(response.content)) as generated:
            generated.save(image_path)
        return {
            "success": True, "image_path": image_path,
            "params": {"cfg": prompt_data.get("cfg_scale"), "steps": prompt_data.get("steps"),
                       "sampler": prompt_data.get("sampler"), "seed": prompt_data.get("seed"),
                       "width": prompt_data.get("width"), "height": prompt_data.get("height")}
        }

    def _poll_comfyui(self, prompt_id: str, interval: int = 2, max_retries: int = 150) -> Optional[dict]:
        import httpx
        for i in range(max_retries):
            try:
                resp = httpx.get(f"{self.comfyui_url}/history/{prompt_id}", timeout=10)
                if resp.status_code == 200 and prompt_id in resp.json():
                    for node_out in resp.json()[prompt_id].get("outputs", {}).values():
                        images = node_out.get("images", [])
                        if images:
                            return images[0]
            except:
                pass
            time.sleep(interval)
        return None

    def _prepare_workflow(self, prompt_data: dict, skills: list) -> dict:
        if self.workflow_template and os.path.exists(self.workflow_template):
            with open(self.workflow_template, "r") as f:
                workflow = json.load(f)
            self._inject_params(workflow, prompt_data, skills)
            return workflow
        return {"3": {"class_type": "KSampler", "inputs": {
            "seed": prompt_data.get("seed", random.randint(1, 2**32)),
            "steps": prompt_data.get("steps", 30),
            "cfg": prompt_data.get("cfg_scale", 7.0),
            "sampler_name": prompt_data.get("sampler", "euler"),
            "scheduler": "normal", "denoise": 1.0,
            "model": ["4", 0], "positive": ["6", 0],
            "negative": ["7", 0], "latent_image": ["5", 0]
        }}}

    def _inject_params(self, workflow: dict, prompt_data: dict, skills: list):
        if skills and not any(n.get("class_type") == "LoraLoader" for n in workflow.values()):
            # Insert loaders into the bundled SDXL graph. Files must also be in ComfyUI.
            model, clip = ["4", 0], ["4", 1]
            for i, skill in enumerate(skills, start=10):
                key = str(i)
                if key in workflow or not {"3", "4", "6", "7"} <= workflow.keys():
                    raise ValueError("Use the bundled SDXL graph or provide a LoRA loader.")
                weight = prompt_data.get("skill_weights", {}).get(skill["name"], 0.8)
                workflow[key] = {"class_type": "LoraLoader", "inputs": {
                    "model": model, "clip": clip, "lora_name": os.path.basename(skill["lora_path"]),
                    "strength_model": weight, "strength_clip": weight}}
                model, clip = [key, 0], [key, 1]
            workflow["3"]["inputs"]["model"] = model
            for k in ("6", "7"):
                workflow[k]["inputs"]["clip"] = clip
            skills = []
        for node_id, node in workflow.items():
            inputs = node.get("inputs", {})
            if node.get("class_type") == "EmptyLatentImage":
                for key in ("width", "height"):
                    if key in prompt_data:
                        inputs[key] = int(prompt_data[key])
            if node.get("class_type") == "KSampler":
                seed = prompt_data.get("seed", -1)
                inputs["seed"] = random.randrange(2**32) if seed == -1 else int(seed)
                sampler = str(prompt_data.get("sampler", "")).lower().replace(" ", "_")
                mapping = {"dpm++_2m_karras": ("dpmpp_2m", "karras"),
                           "dpmpp_2m_karras": ("dpmpp_2m", "karras"),
                           "dpm++_2m": ("dpmpp_2m", "normal"),
                           "euler_a": ("euler_ancestral", "normal"),
                           "euler": ("euler", "normal"), "ddim": ("ddim", "normal")}
                if sampler in mapping:
                    inputs["sampler_name"], inputs["scheduler"] = mapping[sampler]
            if "steps" in inputs:
                inputs["steps"] = prompt_data.get("steps", 30)
            if "cfg" in inputs:
                inputs["cfg"] = prompt_data.get("cfg_scale", 7.0)
            if skills and node.get("class_type") == "LoraLoader":
                for i, skill in enumerate(skills):
                    if i == 0:
                        inputs["lora_name"] = os.path.basename(skill.get("lora_path", ""))
                        inputs["strength_model"] = prompt_data.get("skill_weights", {}).get(skill["name"], 0.8)
            if node.get("class_type") == "CLIPTextEncode":
                name = node.get("_meta", {}).get("title", "")
                if "positive" in name.lower() or "pos" in name.lower():
                    inputs["text"] = prompt_data.get("prompt", "")
                elif "negative" in name.lower() or "neg" in name.lower():
                    inputs["text"] = prompt_data.get("negative_prompt", "")

    def _generate_cloud(self, prompt_data: dict, output_dir: str) -> dict:
        return {"success": False, "error": "云端图像生成暂未开放"}

    def _generate_placeholder(self, prompt_data: dict, output_dir: str) -> dict:
        try:
            from PIL import Image, ImageDraw, ImageFont
            prompt = prompt_data.get("prompt", "")
            img = Image.new("RGB", (1024, 1024), (20, 20, 30))
            draw = ImageDraw.Draw(img)
            # arial.ttf 没有中文字形，中文会渲染成方块（豆腐块）。优先用系统 CJK 字体。
            def _font(size):
                for name in ("msyh.ttc", "msyhl.ttc", "simhei.ttf", "arial.ttf"):
                    try:
                        return ImageFont.truetype(name, size)
                    except Exception:
                        continue
                return ImageFont.load_default()

            ft = _font(24)
            ft_title = _font(36)
            title = "Photo Agent - 预览模式"
            bbox = draw.textbbox((0, 0), title, font=ft_title)
            draw.text(((1024 - (bbox[2]-bbox[0]))/2, 60), title, fill=(139, 92, 246), font=ft_title)
            draw.text((60, 150), "提示词已生成（启动 ComfyUI 或用本地 GPU 生图）：", fill=(200, 200, 200), font=ft)
            y = 210
            for i in range(0, len(prompt), 60):
                draw.text((60, y), prompt[i:i+60], fill=(255, 255, 255), font=ft)
                y += 32
            filename = f"preview_{int(time.time())}.png"
            image_path = os.path.join(output_dir, filename)
            img.save(image_path)
            return {"success": True, "image_path": image_path, "params": prompt_data}
        except Exception as e:
            return {"success": False, "error": f"占位图失败: {e}"}

    def _save_to_history(self, prompt_data: dict, skills: list, result: dict, mode: str):
        skill_names = [s["name"] for s in skills] if skills else []
        skill_weights = prompt_data.get("skill_weights", {})
        self.db.add_generation(
            prompt=prompt_data.get("prompt", ""),
            negative_prompt=prompt_data.get("negative_prompt", ""),
            skill_used=json.dumps(skill_names, ensure_ascii=False),
            skill_weights=json.dumps(skill_weights, ensure_ascii=False),
            cfg_scale=prompt_data.get("cfg_scale", 7.0),
            steps=prompt_data.get("steps", 30),
            resolution=f"{prompt_data.get('width', 1024)}x{prompt_data.get('height', 1024)}",
            sampler=prompt_data.get("sampler", "Euler_a"),
            seed=prompt_data.get("seed", -1),
            mode=mode,
            image_path=result.get("image_path", "")
        )
