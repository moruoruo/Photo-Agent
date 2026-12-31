"""
Photo Agent Web UI — Luxury Dark Edition
"""
import os
import sys
import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.agent_core import AgentCore
from webui.train_page import create_train_page
from webui.eval_page import create_eval_page
from webui.review_page import create_review_page
from webui.skill_page import create_skill_page
from webui.generate_page import create_generate_page
from webui.settings_page import create_settings_page

# === 奢华深色主题 CSS（模块级常量，main.py 也能引用） ===
LUXURY_CSS = """

    :root {
        --bg-deep: #080808;
        --bg-surface: #141414;
        --bg-elevated: #1a1a1a;
        --bg-card: #111111;
        --gold: #b89a5a;
        --gold-hover: #d4b87a;
        --gold-dim: #7a6a3a;
        --text-primary: #e8e0d4;
        --text-secondary: #928a7a;
        --text-muted: #5a5448;
        --border: #2a2720;
        --border-gold: rgba(184, 154, 90, 0.15);
        --shadow-card: 0 1px 3px rgba(0,0,0,0.5);
    }

    html { background: var(--bg-deep) !important; }
    body { background: var(--bg-deep) !important; }

    .gradio-container {
        background: var(--bg-deep) !important;
        max-width: 1400px !important;
        margin: 0 auto !important;
        padding: 24px 48px 48px !important;
        font-family: 'Inter', -apple-system, sans-serif !important;
        color: var(--text-primary) !important;
    }

    h1, h2, h3, .gr-markdown h1, .gr-markdown h2, .gr-markdown h3 {
        font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
        color: var(--text-primary) !important;
        font-weight: 400 !important;
        letter-spacing: 0.02em !important;
    }

    .gr-markdown { color: var(--text-secondary) !important; line-height: 1.7 !important; }
    .gr-markdown p { color: var(--text-secondary) !important; }

    .gr-box, .gr-group, .panel {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0 !important;
        padding: 24px !important;
        box-shadow: var(--shadow-card) !important;
        transition: border-color 0.3s ease !important;
    }

    .gr-tabs { border: none !important; background: transparent !important; }
    .gr-tabs > .tab-nav {
        border-bottom: 1px solid var(--border) !important;
        margin-bottom: 28px !important;
        gap: 0 !important;
    }
    .gr-tabs > .tab-nav button {
        background: transparent !important;
        color: var(--text-muted) !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        padding: 14px 32px !important;
        font-size: 0.8rem !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        font-weight: 400 !important;
        transition: color 0.3s, border-color 0.3s !important;
        margin-bottom: -1px !important;
    }
    .gr-tabs > .tab-nav button:hover { color: var(--text-primary) !important; }
    .gr-tabs > .tab-nav button.selected {
        color: var(--gold) !important;
        border-bottom-color: var(--gold) !important;
    }

    .gr-button {
        border-radius: 0 !important;
        font-weight: 400 !important;
        font-size: 0.8rem !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        padding: 10px 28px !important;
        transition: all 0.3s ease !important;
        font-family: 'Inter', sans-serif !important;
    }
    .gr-button.primary, button.gr-button.primary {
        background: var(--gold) !important;
        color: #080808 !important;
        border: 1px solid var(--gold) !important;
    }
    .gr-button.primary:hover, button.gr-button.primary:hover {
        background: var(--gold-hover) !important;
        border-color: var(--gold-hover) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 20px rgba(184, 154, 90, 0.25) !important;
    }
    .gr-button.secondary, button.gr-button.secondary {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
    }
    .gr-button.secondary:hover, button.gr-button.secondary:hover {
        border-color: var(--text-secondary) !important;
        color: var(--text-primary) !important;
    }
    button.gr-button:active { transform: translateY(0) !important; }

    /* 只作用于文本类输入框：radio/checkbox 若也被上色会变成一个看不见的方块 */
    input[type="text"], input[type="password"], input[type="search"], input[type="number"],
    input[type="email"], input[type="url"], input:not([type]), textarea, select,
    .gr-input, .gr-textarea {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0 !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.9rem !important;
        padding: 10px 14px !important;
        transition: border-color 0.3s ease !important;
    }
    input[type="text"]:focus, input[type="password"]:focus, input[type="search"]:focus,
    input[type="number"]:focus, input[type="email"]:focus, input[type="url"]:focus,
    input:not([type]):focus, textarea:focus, select:focus,
    .gr-input:focus, .gr-textarea:focus {
        border-color: var(--gold-dim) !important;
        outline: none !important;
        box-shadow: 0 0 0 1px var(--border-gold) !important;
    }
    input[type="text"]::placeholder, input[type="search"]::placeholder,
    input:not([type])::placeholder, textarea::placeholder {
        color: var(--text-muted) !important;
        font-weight: 300 !important;
    }

    /* 单选 / 复选：Gradio 6 用 appearance:none，需要自己画 */
    .gradio-container input[type="radio"],
    .gradio-container input[type="checkbox"] {
        appearance: none !important;
        -webkit-appearance: none !important;
        width: 15px !important;
        height: 15px !important;
        min-width: 15px !important;
        padding: 0 !important;
        background: var(--bg-deep) !important;
        border: 1px solid var(--text-muted) !important;
        border-radius: 50% !important;
        cursor: pointer !important;
        position: relative !important;
    }
    .gradio-container input[type="checkbox"] { border-radius: 0 !important; }
    .gradio-container input[type="radio"]:checked,
    .gradio-container input[type="checkbox"]:checked {
        border-color: var(--gold) !important;
        background: var(--gold) !important;
        box-shadow: inset 0 0 0 3px var(--bg-deep) !important;
    }

    label, span.label, .gr-label {
        color: var(--text-secondary) !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
        font-weight: 400 !important;
    }

    .gr-image, .gr-image img { border-radius: 0 !important; border: none !important; }

    .gr-gallery {
        background: var(--bg-deep) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0 !important;
    }

    .gr-accordion {
        border: 1px solid var(--border) !important;
        border-radius: 0 !important;
        background: transparent !important;
    }
    .gr-accordion .label {
        color: var(--text-secondary) !important;
        font-size: 0.8rem !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
    }

    .gr-slider input[type="range"] { accent-color: var(--gold) !important; }
    .gr-slider .label { color: var(--text-secondary) !important; }

    .gr-dropdown select { background: var(--bg-elevated) !important; border-color: var(--border) !important; }
    .gr-dropdown select:focus { border-color: var(--gold-dim) !important; }

    .gr-checkbox input { accent-color: var(--gold) !important; }
    .gr-radio input { accent-color: var(--gold) !important; }

    .gr-dataframe table {
        background: var(--bg-deep) !important;
        color: var(--text-primary) !important;
        border-color: var(--border) !important;
    }
    .gr-dataframe th {
        background: var(--bg-surface) !important;
        color: var(--text-secondary) !important;
        font-weight: 400 !important;
        text-transform: uppercase !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.05em !important;
    }
    .gr-dataframe td { border-color: var(--border) !important; }

    progress { accent-color: var(--gold) !important; }

    .gr-json { background: var(--bg-elevated) !important; border-color: var(--border) !important; }

    footer { display: none !important; }

    .gr-error, .gr-alert-error {
        background: rgba(196, 74, 74, 0.1) !important;
        border: 1px solid rgba(196, 74, 74, 0.3) !important;
        color: #e8a0a0 !important;
    }

    /* ---- Gradio 6 兼容层 ----
       6.x 用 .block / .form / fieldset.block 取代了 3.x-5.x 的 .gr-box / .gr-group，
       旧选择器全部落空，组件退回主题的浅色底，于是出现白底方块嵌套。 */
    .gradio-container .block,
    .gradio-container .form,
    .gradio-container fieldset.block {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0 !important;
        box-shadow: none !important;
    }
    .gradio-container .block.padded { padding: 16px !important; }
    .gradio-container .form { padding: 14px !important; }
    .gradio-container label,
    .gradio-container .block label,
    .gradio-container .block label > span,
    .gradio-container .block label span,
    .gradio-container .block .styler,
    .gradio-container span.label {
        background: transparent !important;
        color: var(--text-secondary) !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        font-weight: 400 !important;
    }
    /* 页头不要再套一层卡片 */
    .gradio-container .header,
    .gradio-container .header.block {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
    }
    /* Dropdown / Radio 组标签仍带着主题的奶油色药丸底 */
    .gradio-container label span,
    .gradio-container .form label span,
    .gradio-container .styler,
    .gradio-container .styler span {
        background: transparent !important;
        color: var(--text-secondary) !important;
    }
    .gradio-container .styler { background: transparent !important; }
    .gradio-container .wrap.default.full,
    .gradio-container .wrap.center.full,
    .gradio-container .wrap { background: transparent !important; }
    .gradio-container button.secondary {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
    }
    .gradio-container .prose,
    .gradio-container .prose * { color: var(--text-secondary) !important; }
"""

# === 奢华深色主题 ===
# NOTE: 使用 Gradio 内置色名（CSS 已覆盖所有实际颜色，theme 仅作基线）
LUXURY_THEME = gr.themes.Soft(
    primary_hue="amber",
    secondary_hue="stone",
    neutral_hue="neutral",
    font=["system-ui", "sans-serif"],
    font_mono=["monospace"],
)


def create_app(agent: AgentCore = None):
    if agent is None:
        agent = AgentCore()

    with gr.Blocks(title="Photo Agent") as app:

        # Header
        gr.Markdown(
            """
            <div style="text-align:center;padding:20px 0 8px;">
                <h1 style="font-size:2.4rem;font-weight:400;margin:0;letter-spacing:0.06em;color:#e8e0d4;">Photo Agent</h1>
                <p style="color:#7a7264;font-size:0.85rem;letter-spacing:0.15em;text-transform:uppercase;margin:8px 0 0;font-weight:300;">
                    0.1.0 · Photography LoRA · 选片、复核与风格盲评
                </p>
            </div>
            """,
            elem_classes="header"
        )

        # Status bar
        status_info = agent.get_status()
        skill_count = status_info["skills_count"]
        style_count = len(status_info["styles_found"])
        gen_mode = status_info["generation_mode"]
        api_status = "OK" if status_info["api_configured"] else "—"

        gr.Markdown(
            f"""
            <div style="background:#111;border:1px solid #2a2720;border-left:3px solid #b89a5a;
                        padding:14px 20px;margin-bottom:32px;">
                <span style="color:#6a6458;font-size:0.7rem;letter-spacing:0.08em;text-transform:uppercase;">System</span>
                <span style="color:#928a7a;font-size:0.85rem;margin-left:16px;">
                    Skills <strong style="color:#e8e0d4;">{skill_count}</strong>
                </span>
                <span style="color:#5a5448;margin:0 12px;">|</span>
                <span style="color:#928a7a;font-size:0.85rem;">
                    Styles <strong style="color:#e8e0d4;">{style_count}</strong>
                </span>
                <span style="color:#5a5448;margin:0 12px;">|</span>
                <span style="color:#928a7a;font-size:0.85rem;">
                    Engine <strong style="color:#e8e0d4;">{gen_mode}</strong>
                </span>
                <span style="color:#5a5448;margin:0 12px;">|</span>
                <span style="color:#928a7a;font-size:0.85rem;">
                    API <strong style="color:{'#b89a5a' if api_status == 'OK' else '#5a5448'};">{api_status}</strong>
                </span>
            </div>
            """
        )

        with gr.Tabs():
            with gr.TabItem("Prepare · 准备", id="train"):
                create_train_page(agent)

            with gr.TabItem("Review · 标注", id="review") as review_tab:
                create_review_page(agent, review_tab)

            with gr.TabItem("Evaluate · 盲评", id="evaluate"):
                create_eval_page(agent)
            with gr.TabItem("Generate", id="generate"):
                history_gallery = create_generate_page(agent)


            with gr.TabItem("Skills", id="skills") as skills_tab:
                skills_out = create_skill_page(agent)

            with gr.TabItem("Settings", id="settings"):
                create_settings_page(agent)

        # 切换 Skills tab 时自动刷新
        skills_tab.select(
            fn=lambda: _inject_skills_refresh(agent, skills_out),
            inputs=[], outputs=[skills_out["list"], skills_out["selector"]]
        )

        # 自动加载生成历史
        app.load(fn=lambda: _load_history(agent), inputs=[], outputs=[history_gallery])

    return app


def _inject_skills_refresh(agent, skills_out):
    """切换至 Skills tab 时自动刷新列表"""
    from database.sqlite_manager import SQLiteManager
    all_skills = agent.db.get_all_skills()
    table_data = []
    choices = []
    for s in all_skills:
        status = "active" if s.get("is_active") else "disabled"
        table_data.append([
            s.get("id", ""), s.get("name", ""), s.get("style_name", ""),
            s.get("trigger_word", ""), s.get("model_type", ""), status,
        ])
        choices.append(s["name"])
    return [table_data, gr.Dropdown(choices=choices, value=choices[0] if choices else None)]

def _load_history(agent):
    """加载最近的生成图片路径"""
    history = agent.feedback.get_recent_history(20)
    images = []
    for h in history:
        path = h.get("image_path", "")
        if path and os.path.exists(path):
            images.append(path)
    return images
