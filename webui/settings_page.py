"""
设置页面 — 奢华版
"""
import os
import yaml
import gradio as gr
from agent.agent_core import AgentCore


def scan_available_models():
    model_dir = "models"
    models = []
    if os.path.exists(model_dir):
        for f in sorted(os.listdir(model_dir)):
            if f.endswith(".safetensors"):
                path = os.path.join(model_dir, f)
                size_gb = os.path.getsize(path) / 1024**3
                models.append((f"{f} ({size_gb:.1f}GB)", path))
    return models


def create_settings_page(agent: AgentCore):
    current_config = agent.config or {}
    current_api = agent.api_keys or {}
    gen_config = current_config.get("generation", {})

    with gr.Column():

        with gr.Tabs():
            with gr.TabItem("API"):
                gr.Markdown("Optional · 可选。Keys are stored locally in plaintext. Saving a key enables online prompt parsing in Generate. "
                            "密钥以明文保存在本机，配置后生成页会发送提示词。留空保存可清除密钥。")
                deepseek_key = gr.Textbox(
                    label="DeepSeek API Key",
                    placeholder="Optional",
                    value="",
                    type="password",
                )
                deepseek_base = gr.Textbox(
                    label="API Base URL",
                    value=current_api.get("deepseek", {}).get("api_base", "https://api.deepseek.com/v1"),
                )
                vision_model = gr.Textbox(
                    label="Vision model ID · 在线标注模型，需服务端支持图像输入",
                    value=current_api.get("deepseek", {}).get("vision_model", "deepseek-vl2"),
                )
                save_api_btn = gr.Button("Save API config", variant="primary")

            with gr.TabItem("Engine"):
                comfy_url = gr.Textbox(
                    label="ComfyUI URL",
                    value=gen_config.get("comfyui", {}).get("api_url", "http://127.0.0.1:8188"),
                    placeholder="http://127.0.0.1:8188",
                )
                comfy_workflow = gr.Textbox(
                    label="Workflow template",
                    value=gen_config.get("comfyui", {}).get("workflow_template", ""),
                    placeholder="config/workflows/sdxl_workflow.json",
                )
                comfy_timeout = gr.Number(
                    label="Timeout (s)",
                    value=gen_config.get("comfyui", {}).get("timeout", 300),
                )
                kohya_path = gr.Textbox(
                    label="Kohya_ss path",
                    value=agent.config.get("training", {}).get("kohya_ss_path", "tools/kohya_ss"),
                    placeholder="tools/kohya_ss",
                )

                available_models = scan_available_models()
                current_model_id = gen_config.get("model_id", "models/sd_xl_base_1.0.safetensors")
                model_select = gr.Dropdown(
                    choices=available_models,
                    value=current_model_id,
                    label="Checkpoint model",
                    allow_custom_value=True,
                )
                with gr.Row():
                    refresh_models_btn = gr.Button("Refresh", size="sm", variant="secondary")
                    save_comfy_btn = gr.Button("Save engine config", variant="primary")

            with gr.TabItem("Generation"):
                gen_mode = gr.Radio(
                    choices=[
                        ("Local (diffusers)", "local"),
                        ("Auto", "auto"),
                    ],
                    value=gen_config.get("mode", "local"),
                    label="Strategy",
                )
                with gr.Row():
                    default_cfg = gr.Slider(
                        minimum=1, maximum=15, value=gen_config.get("default_cfg", 7.0), step=0.5,
                        label="Default CFG",
                    )
                    default_steps = gr.Slider(
                        minimum=10, maximum=60, value=gen_config.get("default_steps", 30), step=1,
                        label="Default steps",
                    )
                    default_sampler = gr.Dropdown(
                        choices=["DPM++ 2M Karras", "Euler a", "Euler", "DPM++ 2M", "DDIM"],
                        value=gen_config.get("default_sampler", "Euler_a"),
                        label="Default sampler",
                    )
                save_mode_btn = gr.Button("Save generation config", variant="primary")

            with gr.TabItem("Statistics"):
                refresh_stats_btn = gr.Button("Refresh", variant="secondary", size="sm")
                with gr.Row():
                    total_tokens = gr.Number(label="Total tokens", value=0)
                    total_cost = gr.Number(label="Total cost ($)", value=0)
                stats_detail = gr.Dataframe(
                    headers=["Provider", "Input tokens", "Output tokens", "Cost"],
                    label="",
                    interactive=False,
                )
                with gr.Row():
                    db_size = gr.Number(label="Database (MB)")
                    skills_count = gr.Number(label="Skills")
                    photos_count = gr.Number(label="Photos in DB")

        save_status = gr.Markdown("")

    # ---- callbacks ----

    def save_api(deepseek_key_val, deepseek_base_val, vision_model_id):
        api_config = {
            "deepseek": {"api_key": deepseek_key_val, "api_base": deepseek_base_val,
                         "vision_model": vision_model_id.strip()},
        }
        api_path = "config/api_keys.yaml"
        os.makedirs(os.path.dirname(api_path), exist_ok=True)
        with open(api_path, "w", encoding="utf-8") as f:
            yaml.dump(api_config, f, allow_unicode=True)
        agent.api_keys = api_config
        agent._setup_api_keys()
        return '<span style="color:#8aaa7a;">API config saved</span>'

    def save_comfy(comfy_url_val, comfy_workflow_val, comfy_timeout_val, kohya_path_val, model_id_val):
        if "generation" not in agent.config:
            agent.config["generation"] = {}
        agent.config["generation"]["comfyui"] = {
            "api_url": comfy_url_val,
            "workflow_template": comfy_workflow_val,
            "timeout": int(comfy_timeout_val),
        }
        if model_id_val and model_id_val != "(no models)":
            agent.config["generation"]["model_id"] = model_id_val
        if "training" not in agent.config:
            agent.config["training"] = {}
        agent.config["training"]["kohya_ss_path"] = kohya_path_val
        config_path = "config/config.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(agent.config, f, allow_unicode=True)
        agent.generator.workflow_template = comfy_workflow_val
        agent.generator.comfyui_url = comfy_url_val
        agent.generator.comfyui_timeout = int(comfy_timeout_val)
        return '<span style="color:#8aaa7a;">Engine config saved</span>'

    def save_mode(mode, cfg, steps, sampler):
        if "generation" not in agent.config:
            agent.config["generation"] = {}
        agent.config["generation"]["mode"] = mode
        agent.config["generation"]["default_cfg"] = cfg
        agent.config["generation"]["default_steps"] = steps
        agent.config["generation"]["default_sampler"] = sampler
        agent.generator.mode = mode
        config_path = "config/config.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(agent.config, f, allow_unicode=True)
        return '<span style="color:#8aaa7a;">Generation config saved</span>'

    def refresh_stats():
        stats = agent.db.get_api_usage_stats()
        total_in = sum(s.get("total_input", 0) for s in stats)
        total_out = sum(s.get("total_output", 0) for s in stats)
        total_c = sum(s.get("total_cost", 0) for s in stats)
        stats_rows = []
        for s in stats:
            stats_rows.append([s.get("provider", ""), s.get("total_input", 0), s.get("total_output", 0), f"${s.get('total_cost', 0):.4f}"])
        db_path = agent.db.db_path
        db_size_mb = round(os.path.getsize(db_path) / 1024 / 1024, 2) if os.path.exists(db_path) else 0
        skill_count = len(agent.skill_manager.scan_skills())
        cursor = agent.db.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM photos")
        row = cursor.fetchone()
        photo_count = row[0] if row else 0
        return [total_in + total_out, round(total_c, 4), stats_rows, db_size_mb, skill_count, photo_count]

    save_api_btn.click(fn=save_api, inputs=[deepseek_key, deepseek_base, vision_model], outputs=[save_status])
    save_comfy_btn.click(fn=save_comfy, inputs=[comfy_url, comfy_workflow, comfy_timeout, kohya_path, model_select], outputs=[save_status])
    refresh_models_btn.click(fn=lambda: gr.Dropdown(choices=scan_available_models(), value=None), inputs=[], outputs=[model_select])
    save_mode_btn.click(fn=save_mode, inputs=[gen_mode, default_cfg, default_steps, default_sampler], outputs=[save_status])
    refresh_stats_btn.click(fn=refresh_stats, inputs=[], outputs=[total_tokens, total_cost, stats_detail, db_size, skills_count, photos_count])
