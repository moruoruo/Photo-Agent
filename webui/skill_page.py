"""
Skill 管理页面 — 奢华版
"""
import os
import gradio as gr
from agent.agent_core import AgentCore


def create_skill_page(agent: AgentCore):

    with gr.Column():

        with gr.Row():
            refresh_btn = gr.Button("Refresh", variant="secondary", size="sm")

        skill_list = gr.Dataframe(
            headers=["ID", "Name", "Style", "Trigger", "Model", "Status"],
            label="",
            interactive=False,
            row_count=10,
        )

        with gr.Group():
            gr.Markdown("### Detail")
            with gr.Row():
                skill_selector = gr.Dropdown(
                    choices=[], label="Select a skill", interactive=True,
                )
                skill_detail = gr.JSON(label="")

        with gr.Group():
            gr.Markdown("### Actions")
            with gr.Row():
                toggle_active_btn = gr.Button("Toggle enable/disable", variant="secondary")

            operation_result = gr.Markdown("")

    # ---- callbacks ----

    def refresh_skills():
        from database.sqlite_manager import SQLiteManager
        agent.skill_manager.scan_skills(force=True)
        all_skills = agent.db.get_all_skills()
        table_data = []
        choices = []
        for s in all_skills:
            status = "active" if s.get("is_active") else "disabled"
            table_data.append([
                s.get("id", ""),
                s.get("name", ""),
                s.get("style_name", ""),
                s.get("trigger_word", ""),
                s.get("model_type", ""),
                status,
            ])
            choices.append(s["name"])
        return [
            table_data,
            gr.Dropdown(choices=choices, value=choices[0] if choices else None),
        ]

    def show_detail(skill_name):
        if not skill_name:
            return {}
        skill = agent.skill_manager.get_skill_by_name(skill_name)
        if not skill:
            for s in agent.db.get_all_skills():
                if s["name"] == skill_name:
                    skill = s
                    break
        if not skill:
            return {"error": "Skill not found"}
        return {
            "name": skill.get("name"),
            "style": skill.get("style_name"),
            "trigger_word": skill.get("trigger_word"),
            "model": skill.get("model_type"),
            "lora_path": skill.get("lora_path"),
            "weight": f'{skill.get("recommended_weight", 0.8)} ({skill.get("weight_min", 0.3)}–{skill.get("weight_max", 1.0)})',
            "status": "active" if skill.get("is_active", True) else "disabled",
            "config": skill.get("config_path", ""),
        }

    def toggle_skill(skill_name):
        if not skill_name:
            return "Select a skill first."
        for s in agent.db.get_all_skills():
            if s["name"] == skill_name:
                new_status = not s.get("is_active", True)
                agent.db.update_skill_status(s["id"], new_status)
                agent.skill_manager._skills_cache = None
                return f'<span style="color:#b89a5a;">{skill_name} → {"active" if new_status else "disabled"}</span>'
        return f'<span style="color:#c44a4a;">{skill_name} not found</span>'

    refresh_btn.click(fn=refresh_skills, inputs=[], outputs=[skill_list, skill_selector])
    skill_selector.change(fn=show_detail, inputs=[skill_selector], outputs=[skill_detail])
    toggle_active_btn.click(fn=toggle_skill, inputs=[skill_selector], outputs=[operation_result])\
        .then(fn=refresh_skills, inputs=[], outputs=[skill_list, skill_selector])

    return {"list": skill_list, "selector": skill_selector}
