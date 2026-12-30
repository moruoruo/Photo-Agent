"""
图像生成页面 — 奢华版
"""
import os
import gradio as gr
from agent.agent_core import AgentCore

# 宽高比预设
ASPECT_RATIOS = {
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:2": (3, 2),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "3:4": (3, 4),
    "2:3": (2, 3),
}
LONG_EDGE_OPTIONS = [("S 768px", 768), ("M 1024px", 1024), ("L 1536px", 1536)]

# 摄影风格
PHOTO_STYLE_OPTIONS = [
    "None",
    "包豪斯 Bauhaus",
    "剪影 Silhouette",
    "极简主义 Minimalist",
    "黑白 Monochrome",
    "高对比 High Contrast",
    "胶片 Film",
    "日系 Japanese",
    "复古 Vintage",
    "低饱和 Desaturated",
    "蓝调 Blue Tone",
    "黄金时刻 Golden Hour",
    "光影 Light & Shadow",
    "双重曝光 Double Exposure",
    "倒影 Reflection",
    "航拍 Aerial",
]


def compute_resolution(ratio_key: str, long_edge: int):
    """根据宽高比和长边计算实际分辨率，对齐到 8 的倍数。"""
    w_r, h_r = ASPECT_RATIOS[ratio_key]
    if w_r >= h_r:
        w = long_edge
        h = int(long_edge * h_r / w_r)
    else:
        h = long_edge
        w = int(long_edge * w_r / h_r)
    w = (w // 8) * 8
    h = (h // 8) * 8
    return w, h


def load_history(agent):
    """加载最近的生成图片"""
    history = agent.feedback.get_recent_history(20)
    images = []
    for h in history:
        path = h.get("image_path", "")
        if path and os.path.exists(path):
            images.append(path)
    return images


def create_generate_page(agent: AgentCore):
    skills = agent.skill_manager.scan_skills()
    skill_names = [s["name"] for s in skills] if skills else []

    with gr.Column():
        with gr.Row():
            with gr.Column(scale=3):
                prompt_input = gr.Textbox(
                    label="Describe your vision",
                    placeholder="a street food stall at dusk, warm tones, 35mm photo",
                    lines=3,
                )
                gr.Markdown("For SDXL, try a short English description of the subject and light. "
                            "建议用简短英文描述主体与光线。")

                with gr.Row():
                    skill_selector = gr.Dropdown(
                        choices=skill_names,
                        label="LoRA Style · 留空使用底模 / Empty for base model",
                        multiselect=True,
                        interactive=True,
                        value=[],
                    )
                    photo_style_selector = gr.Dropdown(
                        choices=PHOTO_STYLE_OPTIONS,
                        value="None",
                        label="Photo Style",
                        interactive=True,
                    )

                # -- Resolution: Aspect Ratio + Size --
                with gr.Row():
                    aspect_ratio = gr.Radio(
                        choices=list(ASPECT_RATIOS.keys()),
                        value="1:1",
                        label="Aspect Ratio",
                    )
                    long_edge = gr.Radio(
                        choices=[l for l, _ in LONG_EDGE_OPTIONS],
                        value="M 1024px",
                        label="Size",
                    )
                resolution_display = gr.Textbox(
                    value="1024 × 1024",
                    label="Resolution",
                    interactive=False,
                )

                with gr.Row():
                    custom_prompt = gr.Textbox(
                        label="Positive supplement",
                        placeholder="Add extra positive prompt terms…",
                        lines=2,
                    )
                    neg_prompt = gr.Textbox(
                        label="Negative prompt",
                        placeholder="Elements to avoid…",
                        lines=2,
                    )

                with gr.Accordion("Parameters", open=False):
                    with gr.Row():
                        cfg_slider = gr.Slider(
                            minimum=1.0, maximum=15.0, value=agent.generator.config.get("default_cfg", 7.0), step=0.5,
                            label="CFG Scale"
                        )
                        steps_slider = gr.Slider(
                            minimum=10, maximum=60, value=agent.generator.config.get("default_steps", 24), step=1,
                            label="Steps"
                        )
                        seed_input = gr.Number(
                            value=-1, label="Seed (−1 = random)", precision=0
                        )
                    with gr.Row():
                        sampler_dropdown = gr.Dropdown(
                            choices=["DPM++ 2M Karras", "DPM++ 2M", "Euler a", "Euler", "DDIM"],
                            value=agent.generator.config.get("default_sampler", "DPM++ 2M Karras"), label="Sampler"
                        )

                with gr.Row():
                    generate_btn = gr.Button("Generate", variant="primary", size="lg")
                    clear_btn = gr.Button("Clear", size="lg")

            with gr.Column(scale=2):
                output_image = gr.Image(
                    label="Result",
                    height=512,
                    interactive=False,
                )
                gen_status = gr.Markdown(
                    '<span style="color:#5a5448;font-size:0.85rem;">Ready</span>'
                )

        with gr.Accordion("Details", open=False):
            used_prompt = gr.Textbox(label="Full Prompt", lines=4)
            used_neg = gr.Textbox(label="Full Negative", lines=3)
            used_params = gr.JSON(label="Parameters")

        with gr.Accordion("History", open=True):
            with gr.Row():
                refresh_history_btn = gr.Button("Refresh", size="sm")
            history_gallery = gr.Gallery(
                label="",
                columns=4,
                height=250,
                object_fit="contain",
            )

    # ---- live resolution preview ----
    def update_resolution(ratio, size_label):
        long_edge = dict(LONG_EDGE_OPTIONS).get(size_label, 1024)
        w, h = compute_resolution(ratio, long_edge)
        return f"{w} × {h}"

    aspect_ratio.change(
        fn=update_resolution,
        inputs=[aspect_ratio, long_edge],
        outputs=[resolution_display],
    )
    long_edge.change(
        fn=update_resolution,
        inputs=[aspect_ratio, long_edge],
        outputs=[resolution_display],
    )

    # ---- generate ----
    def on_generate(prompt, skills, photo_style, ratio, size_label,
                    custom_p, neg_p, cfg, steps, seed, sampler):
        if not prompt:
            raise gr.Error("Please describe the image you want.")

        # 预处理
        long_edge_val = dict(LONG_EDGE_OPTIONS).get(size_label, 1024)
        w, h = compute_resolution(ratio, long_edge_val)
        style = None if photo_style == "None" else photo_style.split(" ")[0]

        # 任务开始
        yield [None, "", "", {},
               '<span style="color:#928a7a;">Analyzing prompt & generating…</span>']

        try:
            result = agent.chat(
                user_input=prompt,
                skill_names=skills or [],
                custom_prompt=custom_p if custom_p else "",
                custom_negative=neg_p if neg_p else "",
                output_dir=agent.config.get("storage", {}).get("outputs_dir", "data/outputs"),
                photo_style=style,
                width=w,
                height=h,
                cfg_scale=cfg,
                steps=steps,
                seed=int(seed) if seed is not None and seed != -1 else -1,
                sampler=sampler,
            )
        except Exception as e:
            yield [None, "", "", {"error": str(e)},
                    f'<span style="color:#c44a4a;">Generation failed: {str(e)}</span>']
            return

        if not result.get("success"):
            err = result.get("error", "Unknown error")
            prompt_data = result.get("prompt_data", {})
            # 检查被跳过的 LoRA（文件缺失）
            missing_lora = []
            if skills:
                for name in skills:
                    s = agent.skill_manager.get_skill_by_name(name)
                    if s:
                        lp = s.get("lora_path", "")
                        if lp and not os.path.exists(lp if os.path.isabs(lp) else os.path.join("skills", os.path.basename(lp))):
                            missing_lora.append(name)
            extra = f" LoRA 文件缺失: {', '.join(missing_lora)}" if missing_lora else ""
            yield [
                None,
                prompt_data.get("prompt", ""),
                prompt_data.get("negative_prompt", ""),
                {"error": err, "used_skills": result.get("skills_used", []), "missing_lora": missing_lora},
                f'<span style="color:#c44a4a;">Failed: {err}{extra}</span>',
            ]
            return

        image_path = result.get("image_path", "")
        prompt_data = result.get("prompt_data", {})
        mode = result.get("mode", "local")
        mode_label = {"local": "Local Engine", "preview": "Prompt preview only · 仅提示词预览"}.get(mode, mode)

        warn = result.get("warnings") or []
        warn_html = (
            f'<br><span style="color:#b89a5a;font-size:0.75rem;">⚠ {"; ".join(warn[:2])}</span>'
            if warn else ""
        )
        yield [
            image_path,
            prompt_data.get("prompt", ""),
            prompt_data.get("negative_prompt", ""),
            {
                "used_skills": result.get("skills_used", []),
                "cfg": prompt_data.get("cfg_scale", cfg),
                "steps": prompt_data.get("steps", steps),
                "sampler": prompt_data.get("sampler", sampler),
                "seed": prompt_data.get("seed", seed),
                "resolution": f"{w}×{h}",
                "photo_style": style,
                "mode": mode,
                "warnings": warn,
            },
            f'<span style="color:#8aaa7a;">{mode_label} — {w}×{h}</span>{warn_html}',
        ]

    generate_btn.click(
        fn=on_generate,
        inputs=[prompt_input, skill_selector, photo_style_selector,
                aspect_ratio, long_edge, custom_prompt, neg_prompt,
                cfg_slider, steps_slider, seed_input, sampler_dropdown],
        outputs=[output_image, used_prompt, used_neg, used_params, gen_status],
    )

    clear_btn.click(
        fn=lambda: [None, "", "None", "1:1", "M 1024px", "", "",
                    7.0, 24, -1, "DPM++ 2M Karras",
                    '<span style="color:#5a5448;">Ready</span>'],
        inputs=[],
        outputs=[output_image, prompt_input, photo_style_selector,
                 aspect_ratio, long_edge, custom_prompt, neg_prompt,
                 cfg_slider, steps_slider, seed_input, sampler_dropdown,
                 gen_status],
    )

    refresh_history_btn.click(
        fn=lambda: load_history(agent), inputs=[], outputs=[history_gallery]
    )

    return history_gallery
