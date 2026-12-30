"""
Diffusers 生图桥接脚本
通过 ComfyUI venv 的 CUDA PyTorch + diffusers 生图
被 generator.py 作为子进程调用
自动适配 SD1.5 / SDXL / SD3 / FLUX
"""
import sys, json, os, time, gc, re
from pathlib import Path


def check_memory(model_gb: float = 6.5) -> dict:
    """
    预先检查系统内存和显存是否足够加载模型
    model_gb: 模型预估所需显存（GB），SDXL base ≈ 6.5GB
    返回检查结果和建议
    """
    import psutil

    result = {"ok": True, "warnings": [], "fatal": False}

    # 系统内存检查
    vm = psutil.virtual_memory()
    free_ram_gb = vm.available / 1024**3
    if free_ram_gb < 2.0:
        result["fatal"] = True
        result["warnings"].append(
            f"系统内存仅剩 {free_ram_gb:.1f}GB，建议关闭浏览器、代码编辑器等程序后重试"
        )
    elif free_ram_gb < 4.0:
        result["warnings"].append(
            f"系统内存充足但较紧张 ({free_ram_gb:.1f}GB)，仍可尝试生成"
        )

    # 显存检查
    import torch
    if torch.cuda.is_available():
        free_vram_gb = torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        free_vram_gb = total_vram_gb - (torch.cuda.memory_allocated() / 1024**3)
        vram_ratio = free_vram_gb / total_vram_gb

        if total_vram_gb < model_gb:
            result["warnings"].append(
                f"显存 {total_vram_gb:.1f}GB 可能不足以完整加载 {model_gb:.1f}GB 模型，"
                f"将使用 CPU offload 逐步加载"
            )
        if free_vram_gb < 2.0 and vram_ratio < 0.3:
            result["warnings"].append(
                f"显存仅剩 {free_vram_gb:.1f}GB/{total_vram_gb:.1f}GB "
                f"({vram_ratio:.0%} 被占用)，建议关闭其他 GPU 应用"
            )

    return result


def _adapter_name(raw: str) -> str:
    """peft 的 adapter 名会被当成模块路径，不能含 '.'（skill 名是 sample.v1 这类）。"""
    safe = re.sub(r"[^0-9A-Za-z_]", "_", raw or "lora")
    return safe if safe and not safe[0].isdigit() else "lora_" + safe


def _apply_scheduler(name: str) -> str:
    """按名字切换采样器；返回实际生效的名字。兼容 UI 的显示名（DPM++ 2M Karras 等）。"""
    global _scheduler_name, _pipe
    raw = re.sub(r"\s+", " ", (name or "euler_a").strip().lower())
    ALIASES = {
        "euler a": "euler_a", "euler_a": "euler_a", "eulera": "euler_a",
        "euler": "euler", "euler discrete": "euler",
        "dpm++ 2m": "dpmpp_2m", "dpmpp_2m": "dpmpp_2m", "dpm++2m": "dpmpp_2m",
        "dpm++ 2m karras": "dpmpp_2m_karras", "dpmpp_2m_karras": "dpmpp_2m_karras",
        "dpm++ sde": "dpmpp_2m", "dpm++ sde karras": "dpmpp_2m_karras",
        "ddim": "ddim",
    }
    name = ALIASES.get(raw, "euler_a")
    if _pipe is None or name == _scheduler_name:
        return _scheduler_name
    try:
        from diffusers import (
            DDIMScheduler,
            DPMSolverMultistepScheduler,
            EulerAncestralDiscreteScheduler,
            EulerDiscreteScheduler,
        )
        table = {
            "euler_a": (EulerAncestralDiscreteScheduler, {}),
            "euler": (EulerDiscreteScheduler, {}),
            "dpmpp_2m": (DPMSolverMultistepScheduler, {}),
            "dpmpp_2m_karras": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True}),
            "ddim": (DDIMScheduler, {}),
        }
        cls, extra = table.get(name, table["euler_a"])
        _pipe.scheduler = cls.from_config(_pipe.scheduler.config, **extra)
        _scheduler_name = name
        print(f"[Bridge] 采样器切换: {name}")
    except Exception as e:
        print(f"[Bridge] 采样器切换失败({name})，沿用 {_scheduler_name}: {e}")
    return _scheduler_name


def generate(args: dict = None):
    # 必须声明 global：否则 _pipe/_device 只是在函数内建了局部变量，
    # keepalive 模式下第二次请求拿到的 _pipe 仍是 None ->
    # "'NoneType' object is not callable"（同一会话出第二张图必然失败）。
    global _pipe, _is_sdxl, _device, _scheduler_name
    if args is None:
        args = json.loads(sys.stdin.read())

    prompt = args.get("prompt", "")
    neg_prompt = args.get("negative_prompt", "")
    width = args.get("width", 1024)
    height = args.get("height", 1024)
    cfg = args.get("cfg_scale", 7.0)
    steps = args.get("steps", 30)
    seed = args.get("seed", -1)
    output_dir = args.get("output_dir", "data/outputs")
    model_id = args.get("model_id", "")
    cache_dir = args.get("cache_dir", "data/hf_cache")

    os.makedirs(output_dir, exist_ok=True)

    # 内存预检 + 自动清理
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            del torch
    except ImportError:
        pass

    memory_check = check_memory()
    for w in memory_check["warnings"]:
        print(f"[Memory] {w}")
    if memory_check["fatal"]:
        print(f"\nRESULT:{json.dumps({'success': False, 'error': memory_check['warnings'][0]})}")
        return

    from diffusers import DiffusionPipeline, StableDiffusionPipeline, StableDiffusionXLPipeline
    import torch
    import random

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = 0
    if device == "cuda":
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        except:
            device = "cpu"
            vram_gb = 0
    print(f"[Diffusers] 设备: {device}" + (f", VRAM: {vram_gb:.1f}GB" if device == "cuda" else ""))

    dtype = torch.float16 if device == "cuda" else torch.float32

    # 检查是否是本地 .safetensors 文件
    is_single_file = model_id.lower().endswith(".safetensors")

    if is_single_file:
        # 从单文件加载（如 SDXL 基础模型 .safetensors 检查点）
        print(f"[Diffusers] 加载本地模型: {model_id}")
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            use_safetensors=True
        )
        is_sdxl = True  # 我们的模型就是 SDXL
    else:
        # 自动检测模型类型
        is_sdxl = "xl" in model_id.lower() or "sdxl" in model_id.lower()
        is_flux = "flux" in model_id.lower()
        is_sd3 = "sd3" in model_id.lower() or "stable-diffusion-3" in model_id.lower() or "stable-diffusion-3.5" in model_id.lower()

        # 根据模型类型选择 pipeline
        if is_flux or is_sd3:
            pipe = DiffusionPipeline.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=dtype
            )
        elif is_sdxl:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
                variant="fp16"
            )
        else:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False
            )

    if device == "cuda":
        # 优先启用 CPU offload：不先 to('cuda')，让 hooks 按需加载组件
        # 这对 8GB 显存至关重要，避免一次性把所有组件都塞进显存
        if vram_gb < 10 and (is_sdxl or is_flux):
            pipe.enable_model_cpu_offload()
            print(f"[Diffusers] CPU offload 已启用，显存按需分配")
        else:
            pipe = pipe.to(device)
        pipe.enable_attention_slicing()
        if hasattr(pipe, 'enable_vae_slicing'):
            pipe.enable_vae_slicing()
        if hasattr(pipe, 'enable_vae_tiling'):
            pipe.enable_vae_tiling()
    else:
        pipe = pipe.to(device)

    if vram_gb > 0:
        free_mb = torch.cuda.memory_reserved() / 1024**2 if torch.cuda.is_available() else 0
        print(f"[Diffusers] VRAM 已用: {free_mb:.0f}MB / {vram_gb*1024:.0f}MB")

    # 加载 LoRA（如果传了 skills 参数）
    # 注意：adapter_name 会被 peft 当成模块名，不能含 "."（skill 名是日期区间，比如
    # sample.v1），否则报 'module name can't contain "."' 并静默退化成 base 模型。
    def _adapter_name(raw: str) -> str:
        safe = re.sub(r"[^0-9A-Za-z_]", "_", raw or "lora")
        return safe if safe and not safe[0].isdigit() else "lora_" + safe

    skills = args.get("skills", [])
    loaded_adapters = []      # [(adapter_name, weight, skill_name)]
    lora_errors = []
    if skills:
        if not hasattr(pipe, "load_lora_weights"):
            lora_errors.append("当前 pipeline 不支持 load_lora_weights")
        else:
            for skill in skills:
                lora_path = skill.get("lora_path", "")
                if not lora_path or not os.path.exists(lora_path):
                    print(f"[Diffusers] LoRA 文件不存在: {lora_path}")
                    lora_errors.append(f"文件不存在: {lora_path}")
                    continue
                weight = skill.get("weight", 0.8)
                adapter = _adapter_name(skill.get("name", "lora"))
                print(f"[Diffusers] 加载 LoRA: {skill.get('name')} -> adapter '{adapter}' ({lora_path}), weight={weight}")
                try:
                    pipe.load_lora_weights(lora_path, adapter_name=adapter)
                    loaded_adapters.append((adapter, weight, skill.get("name")))
                except Exception as e:
                    print(f"[Diffusers] LoRA 加载失败: {e}")
                    lora_errors.append(str(e))

        if loaded_adapters and hasattr(pipe, "set_adapters"):
            try:
                if len(loaded_adapters) == 1:
                    pipe.set_adapters(loaded_adapters[0][0], loaded_adapters[0][1])
                    print(f"[Diffusers] LoRA 已生效: {loaded_adapters[0][0]} @ {loaded_adapters[0][1]}")
                else:
                    pipe.set_adapters([a[0] for a in loaded_adapters], [a[1] for a in loaded_adapters])
                    print(f"[Diffusers] LoRA 已生效: {[a[0] for a in loaded_adapters]}")
            except Exception as e:
                print(f"[Diffusers] LoRA 权重设置失败: {e}")
                lora_errors.append(str(e))

    _pipe = pipe
    _is_sdxl = is_sdxl
    _device = device
    _loaded_adapters[:] = [a[0] for a in loaded_adapters]
    _apply_scheduler(str(args.get("sampler", "euler_a")))
    print(f"[Diffusers] Pipeline 已缓存，后续生成将复用")

    # 生成
    gen_seed = seed if seed != -1 else random.randint(1, 2**32)
    # cpu offload 下 latent 可能在 CPU 上创建，此时必须用 CPU generator，
    # 否则报 "Cannot generate a cpu tensor from a generator of type cuda"。
    torch_generator = torch.Generator(device=device).manual_seed(gen_seed)

    print(f"[Diffusers] 生成中... model={model_id.split('/')[-1]} prompt={prompt[:60]}... seed={gen_seed}")

    common_kwargs = dict(
        prompt=prompt,
        negative_prompt=neg_prompt if neg_prompt else None,
        width=width,
        height=height,
        guidance_scale=cfg,
        num_inference_steps=steps,
        generator=torch_generator
    )

    # SDXL 双文本编码器支持
    if is_sdxl:
        common_kwargs["prompt_2"] = prompt
        common_kwargs["negative_prompt_2"] = neg_prompt if neg_prompt else None

    try:
        image = pipe(**common_kwargs).images[0]
    except RuntimeError as e:
        if "generator" in str(e) and "cpu" in str(e).lower():
            print(f"[Diffusers] 生成器设备不匹配，改用 CPU generator 重试: {e}")
            common_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(gen_seed)
            image = pipe(**common_kwargs).images[0]
        else:
            raise

    filename = f"diffusion_{int(time.time())}.png"
    output_path = os.path.join(output_dir, filename)
    image.save(output_path)

    print(f"[Diffusers] 图片已保存: {output_path}")

    # 输出结果 JSON（把 LoRA 相关警告一起带回，避免"以为用了 LoRA 其实是 base 模型"）
    _result = {'success': True, 'image_path': output_path, 'seed': gen_seed, 'device': device,
               'loras_active': [a[0] for a in loaded_adapters]}
    if lora_errors:
        _result['lora_warnings'] = lora_errors
    print(f"\nRESULT:{json.dumps(_result, ensure_ascii=False)}")

def _run_keepalive():
    """BRIDGE_KEEPALIVE 模式：保持进程存活，复用一个模型实例多次生图"""
    import gc
    first = True
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            args = json.loads(line)
            if first:
                generate(args)  # 首次调用加载模型
                first = False
            else:
                # 非首次：复用已加载的模型生成
                _generate_with_pipe(args)
        except Exception as e:
            sys.stdout.write(f"\nRESULT:{json.dumps({'success': False, 'error': str(e)})}\n")
            sys.stdout.flush()
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _generate_with_pipe(args: dict):
    """使用已加载的 pipe 生成（keepalive 模式）

    相比首次调用，这里额外支持：
      - 每次请求切换 LoRA 权重（set_adapters，不用重新加载模型）
      - 每次请求切换采样器（euler_a / euler / dpmpp_2m / dpmpp_2m_karras / ddim）
    """
    global _pipe, _is_sdxl, _device, _scheduler_name
    prompt = args.get("prompt", "")
    neg_prompt = args.get("negative_prompt", "")
    width = args.get("width", 1024)
    height = args.get("height", 1024)
    cfg = args.get("cfg_scale", 7.0)
    steps = args.get("steps", 30)
    seed = args.get("seed", -1)
    output_dir = args.get("output_dir", "data/outputs")

    os.makedirs(output_dir, exist_ok=True)

    import torch, random

    # ---- 按请求切换采样器 ----
    _apply_scheduler(str(args.get("sampler", "euler_a")))

    # ---- 按请求切换 LoRA 权重 ----
    req_skills = args.get("skills") or []
    applied = {}
    if req_skills and _loaded_adapters:
        names, weights = [], []
        for s in req_skills:
            ad = _adapter_name(s.get("name", "lora"))
            if ad in _loaded_adapters:
                names.append(ad)
                weights.append(float(s.get("weight", 0.8)))
        if names:
            try:
                _pipe.set_adapters(names, weights)
                applied = dict(zip(names, weights))
                print(f"[Bridge] LoRA 权重: {applied}")
            except Exception as e:
                print(f"[Bridge] LoRA 权重切换失败: {e}")

    gen_seed = seed if seed != -1 else random.randint(1, 2**32)
    torch_generator = torch.Generator(device=_device).manual_seed(gen_seed)

    print(f"[Bridge] 生成中... seed={gen_seed} sampler={_scheduler_name} steps={steps} lora={applied}")

    common_kwargs = dict(
        prompt=prompt,
        negative_prompt=neg_prompt if neg_prompt else None,
        width=width,
        height=height,
        guidance_scale=cfg,
        num_inference_steps=steps,
        generator=torch_generator
    )

    if _is_sdxl:
        common_kwargs["prompt_2"] = prompt
        common_kwargs["negative_prompt_2"] = neg_prompt if neg_prompt else None

    try:
        image = _pipe(**common_kwargs).images[0]
    except RuntimeError as e:
        if "generator" in str(e) and "cpu" in str(e).lower():
            print(f"[Bridge] 生成器设备不匹配，改用 CPU generator 重试: {e}")
            common_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(gen_seed)
            image = _pipe(**common_kwargs).images[0]
        else:
            raise
    filename = f"diffusion_{int(time.time())}.png"
    output_path = os.path.join(output_dir, filename)
    image.save(output_path)

    print(f"[Bridge] 图片已保存: {output_path}")
    sys.stdout.write(f"\nRESULT:{json.dumps({'success': True, 'image_path': output_path, 'seed': gen_seed, 'device': _device})}\n")
    sys.stdout.flush()


_pipe = None
_is_sdxl = False
_device = "cpu"
_scheduler_name = "euler_a"
_loaded_adapters = []

if __name__ == "__main__":
    if os.environ.get("BRIDGE_KEEPALIVE") == "1":
        try:
            _run_keepalive()
        except Exception as e:
            print(f"[Bridge] keepalive 异常: {e}")
    else:
        try:
            generate()
        except MemoryError as e:
            print(f"[Diffusers] 内存不足: {e}")
            print(f"[Diffusers] 请关闭其他应用程序后重试")
            import gc; gc.collect()
            print(f"\nRESULT:{json.dumps({'success': False, 'error': '系统内存不足，无法加载模型。请关闭浏览器、编辑器等应用后重试'})}")
        except Exception as e:
            print(f"[Diffusers] 生成失败: {e}")
            import traceback; traceback.print_exc()
            print(f"\nRESULT:{json.dumps({'success': False, 'error': str(e)})}")
