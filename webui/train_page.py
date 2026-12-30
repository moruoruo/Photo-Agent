"""Local-first training preparation, shared with the CLI."""
from pathlib import Path
import gradio as gr
from PIL import Image
from trainer.demo import run_demo, sample_folder


def preview_view(agent, folder, framing):
    path = folder.strip().strip('"')
    try:
        if path:
            proofs = agent.preview_framing(path, framing)
        else:
            with sample_folder() as samples:
                proofs = agent.preview_framing(samples, framing)
    except (ValueError, OSError) as exc:
        return str(exc), []
    message = "Selected photos · 已选照片" if path else "Demo · 示例色块"
    gallery = []
    for i, (proof, details) in enumerate(proofs):
        w, h = details["source_size"]
        gallery.append((proof, f'{i:04d}   {w} × {h}   ·   {details["retained_percent"]}% kept / 保留'))
    return f"{message}  ·  {framing}  ·  {len(gallery)} previews / 张预览", gallery


def prepare_view(agent, demo, folder, style, trigger, model, online, progress, framing="center"):
    def update(message, percent):
        progress(percent / 100, desc=message)

    if demo:
        result = run_demo(agent, update, framing=framing)
    else:
        result = agent.train_from_folder(folder.strip().strip('"'), style.strip(), trigger,
                                         use_ai=online, on_step=update, model_type=model, framing=framing)
    if "error" in result:
        return result["error"], [], "", "", "", {}
    report = result["report"]
    run = Path(result["run_dir"])
    previews = []
    for item in result["steps"]["preparation"]["files"][:12]:
        with Image.open(item["img_path"]) as img:
            img.thumbnail((400, 400))
            retained = item["framing"]["retained_percent"]
            previews.append((img.copy(), f'{Path(item["img_path"]).stem} · {retained}%'))
    summary = (f'{report["pairs"]} pairs / 图片与标注 · {report["skipped"]} skipped / 跳过'
               f' · {report["upscaled_candidates"]} small / 短边低于 1024 px')
    summary += f'\nFraming · 裁剪方向 {report["framing"]}'
    if report["review_crops"]:
        summary += (f' · Review {report["review_crops"]} crops in framing.json'
                    f' / {report["review_crops"]} 张裁去至少三分之一，请核对构图。')
    if demo:
        summary += "\nDemo shapes only / 示例色块仅用于核对流程。"
    if report["missing"]:
        summary += "\nBefore training / 训练前请检查 " + ", ".join(report["missing"])
    if online and not demo:
        summary += f'\nOnline captions / 在线标注 {report["online_captions"]}，其余为模板。'
    config = Path(result["steps"]["config"]["path"]).read_text(encoding="utf-8")
    return summary, previews, str(run), result["training_command"], config, report


def create_train_page(agent):
    gr.Markdown("### Prepare a LoRA dataset · 准备摄影风格训练集\n"
                "Start with three sample images or use a folder you have curated. "
                "This step writes files locally. It does not start GPU training.\n\n"
                "先用色块示例试跑，或直接选用自己的照片目录。这里只准备数据，不启动显卡训练。")
    with gr.Row():
        folder = gr.Textbox(label="Photo folder · 照片目录（含子目录）", placeholder="data/photos/blue_hour", scale=2)
        style = gr.Textbox(label="Style · 风格名", placeholder="blue_hour")
        trigger = gr.Textbox(label="Trigger · 触发词", placeholder="Auto · 自动填写")
    framing = gr.Radio(choices=[("Center · 居中", "center"), ("Top · 靠上", "top"),
                                ("Bottom · 靠下", "bottom"), ("Left · 靠左", "left"),
                                ("Right · 靠右", "right")],
                       value="center", label="Square framing · 批量裁剪方向",
                       info="Top/bottom for portraits, left/right for landscapes. 竖幅可上下调整，横幅可左右调整。")
    preview = gr.Button("Preview framing · 预览构图（目录留空看示例）")
    gr.Markdown("Left: crop outline · Right: result. 左侧金框为保留区域，右侧为裁剪效果。仅本地预览，最多 6 张。")
    proof_status = gr.Markdown("")
    proofs = gr.Gallery(label="Framing preview · 构图预览", columns=2, height=360,
                        object_fit="contain", interactive=False, visible=False)
    with gr.Accordion("Optional settings · 可选设置", open=False):
        model = gr.Dropdown(choices=["SDXL", ("FLUX (experimental)", "FLUX")],
                            value="SDXL", label="Base model · 底模")
        online = gr.Checkbox(label="Online analysis · 允许向已配置的视觉 API 发送样本照片及风格名（最多 500 张，可能计费）",
                             info="Sends up to 500 sampled images and the style name to the configured endpoint. Charges may apply.",
                             value=False)
    with gr.Row():
        demo_btn = gr.Button("Try 3 samples · 试跑三张示例图")
        prepare = gr.Button("Prepare dataset · 生成训练数据包", variant="primary")
    status = gr.Textbox(label="Summary · 准备结果", interactive=False, lines=2)
    gallery = gr.Gallery(label="Exported crops · 检查已导出裁剪（最多 12 张）",
                         columns=6, height=230, object_fit="contain", interactive=False)
    location = gr.Textbox(label="Kit folder · 数据包位置", interactive=False)
    gr.Markdown("Open **Review** to check and edit caption pairs before training. "
                "在 **标注** 页打开对应数据包，复核每张图文后再手动启动训练。")
    with gr.Tabs():
        with gr.Tab("Report · 检查清单"):
            report = gr.JSON(label="report.json")
        with gr.Tab("Windows cmd.exe · 训练命令"):
            command = gr.Textbox(lines=4, interactive=False, label="command.txt")
        with gr.Tab("Kohya · 训练配置"):
            config = gr.Textbox(lines=14, interactive=False, label="TOML")

    def preview_crops(path, anchor):
        message, images = preview_view(agent, path, anchor)
        return message, gr.update(value=images, visible=bool(images))

    def local_demo(anchor="center", progress=gr.Progress()):
        return prepare_view(agent, True, "", "", "", "SDXL", False, progress, anchor)

    def run(path, name, word, base, ai, anchor="center", progress=gr.Progress()):
        return prepare_view(agent, False, path, name, word, base, ai, progress, anchor)

    outputs = [status, gallery, location, command, config, report]
    pending = preview.click(preview_crops, inputs=[folder, framing], outputs=[proof_status, proofs])
    for control in (folder, framing):
        control.input(lambda: ("", gr.update(value=[], visible=False)), inputs=[],
                      outputs=[proof_status, proofs], cancels=[pending], queue=False)
    demo_btn.click(local_demo, inputs=[framing], outputs=outputs)
    prepare.click(run, inputs=[folder, style, trigger, model, online, framing], outputs=outputs)
