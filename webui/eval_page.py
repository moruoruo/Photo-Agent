"""Local plan, optional local rendering and a concealed left/right rating session."""
from pathlib import Path
import gradio as gr
import httpx
from agent.evaluation import Trial


def create_eval_page(agent):
    plan = gr.State(None)
    active = gr.State(False)
    config = agent.config.get("generation", {}).get("comfyui", {})
    gr.Markdown("### Compare SDXL LoRAs · 盲评摄影风格\n"
                "每组使用相同触发词、场景和种子，底模对照不加载 LoRA。可加第二版进行同权重对比。"
                "固定 1024²、Euler、30 步、CFG 7。投票后再揭晓。")
    with gr.Row():
        base = gr.Textbox(value="sd_xl_base_1.0.safetensors", label="Checkpoint · 底模文件名")
        adapter = gr.Textbox(label="LoRA A · 文件名")
        second = gr.Textbox(label="LoRA B · 可留空")
    with gr.Row():
        trigger = gr.Textbox(label="Trigger · 触发词")
        seeds = gr.Textbox(value="42, 101", label="Seeds · 固定种子")
        weights = gr.Textbox(value="0.6, 0.9", label="Weights · 待测权重，自动加底模")
    scenes = gr.Textbox(value="a quiet wooden platform by the sea\na mountain cable car in snow",
                        lines=3, label="Scenes · 每行一个未见题材")
    create = gr.Button("Create plan · 只写入本地计划", variant="primary")
    location = gr.Textbox(label="Plan · 实验目录", interactive=False)
    gr.Markdown("可将每个 trial_*.json 对应的真实结果按同名 PNG 放在实验目录，或点击本机生成。"
                "生成会占用显卡，跳过已有图片。沿用当前页面操作，重新建计划会切换实验。")
    with gr.Row():
        render = gr.Button("Render missing · 用本机 ComfyUI 补齐")
        begin = gr.Button("Start blind review · 检查图片并开始盲评")
    status = gr.Textbox(label="Status · 进度与场景", interactive=False)
    with gr.Row():
        left = gr.Image(label="L · 左", interactive=False, format="png", buttons=["fullscreen"])
        right = gr.Image(label="R · 右", interactive=False, format="png", buttons=["fullscreen"])
    leakage = gr.Radio([("Neither · 均无", "none"), ("L · 左", "left"),
                        ("R · 右", "right"), ("Both · 两侧", "both")], value="none",
                       label="Subject leakage · 哪侧出现训练集中不该出现的题材？")
    with gr.Row():
        prefer_left = gr.Button("Prefer L · 左侧更像我的风格")
        tie = gr.Button("Tie · 持平")
        prefer_right = gr.Button("Prefer R · 右侧更像我的风格")
    results = gr.JSON(label="Results · 出现次数、胜出、平局、题材泄漏次数")

    def handler(kind):
        def run(trial, started, title, bias, ckpt, a, b, token, prompts, seed, weight, progress=gr.Progress()):
            try:
                if kind == "create":
                    trial = Trial.create(Path("data/evaluations"), ckpt, a, b, token, prompts, seed, weight)
                    message = f"{len(trial.jobs)} images · {len(trial.pairs)} comparisons / 组对比"
                    return trial, False, str(trial.folder), message, None, None, "none", {}
                if not trial:
                    raise ValueError("Create a plan first / 请先建计划")
                if kind in ("begin", "render") and started:
                    raise ValueError("Trial in progress / 已开始，请继续投票")
                if kind == "render":
                    trial.render(config.get("api_url", "http://127.0.0.1:8188"), int(config.get("timeout", 300)),
                                 lambda i, n: progress(i/n, desc=f"ComfyUI {i+1}/{n}"))
                    return trial, False, str(trial.folder), "Ready · 已补齐，请开始盲评", None, None, "none", {}
                if kind == "begin":
                    trial.begin()
                else:
                    if not started or not title.startswith(f"{len(trial.votes)+1}/"):
                        raise ValueError("Start or check current pair / 请开始盲评或检查当前进度")
                    summary = trial.vote(kind, bias)
                    if summary:
                        return None, False, str(trial.folder), "Complete · 已保存结果", None, None, "none", summary
                return trial, True, str(trial.folder), *trial.current(), "none", {}
            except (ValueError, OSError, KeyError, httpx.HTTPError) as exc:
                gr.Warning(str(exc))
                return (gr.skip(),) * 8
        return run

    for btn, kind in ((create, "create"), (render, "render"), (begin, "begin"),
                      (prefer_left, "left"), (prefer_right, "right"), (tie, "tie")):
        btn.click(handler(kind), [plan, active, status, leakage, base, adapter, second, trigger, scenes, seeds, weights],
                  [plan, active, location, status, left, right, leakage, results], api_name="eval_" + kind,
                  concurrency_id="blind_trial", concurrency_limit=1)
