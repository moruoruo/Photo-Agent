"""Local-first training preparation, shared with the CLI."""
from pathlib import Path
import gradio as gr
from PIL import Image
from trainer.demo import run_demo


def prepare_view(agent, demo, folder, style, trigger, model, online, progress):
    def update(message, percent):
        progress(percent / 100, desc=message)

    if demo:
        result = run_demo(agent, update)
    else:
        result = agent.train_from_folder(folder.strip().strip('"'), style.strip(), trigger,
                                         use_ai=online, on_step=update, model_type=model)
    if "error" in result:
        return result["error"], [], "", "", "", {}
    report = result["report"]
    run = Path(result["run_dir"])
    previews = []
    for item in result["steps"]["preparation"]["files"][:12]:
        with Image.open(item["img_path"]) as img:
            img.thumbnail((400, 400))
            previews.append(img.copy())
    summary = (f'{report["pairs"]} pairs / 图片与标注 · {report["skipped"]} skipped / 跳过'
               f' · {report["upscaled_candidates"]} small / 短边低于 1024 px')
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
    demo_btn = gr.Button("Try 3 samples · 试跑三张示例图", size="sm")
    with gr.Row():
        folder = gr.Textbox(label="Photo folder · 照片目录（含子目录）", placeholder="data/photos/blue_hour", scale=2)
        style = gr.Textbox(label="Style · 风格名", placeholder="blue_hour")
        trigger = gr.Textbox(label="Trigger · 触发词", placeholder="Auto · 自动填写")
    with gr.Accordion("Optional settings · 可选设置", open=False):
        model = gr.Dropdown(choices=["SDXL", ("FLUX (experimental)", "FLUX")],
                            value="SDXL", label="Base model · 底模")
        online = gr.Checkbox(label="Online analysis · 允许向已配置的视觉 API 发送样本照片及风格名（最多 500 张，可能计费）",
                             info="Sends up to 500 sampled images and the style name to the configured endpoint. Charges may apply.",
                             value=False)
    prepare = gr.Button("Prepare dataset · 生成训练数据包", variant="primary")
    status = gr.Textbox(label="Summary · 准备结果", interactive=False, lines=2)
    gallery = gr.Gallery(label="Check the center crops · 检查中心裁剪（最多 12 张）",
                         columns=6, height=230, object_fit="contain", interactive=False)
    location = gr.Textbox(label="Kit folder · 数据包位置", interactive=False)
    gr.Markdown("Review the pairs in **kohya_format** before running the command. "
                "检查同名图片和标注，确认模型与训练环境就绪后再手动运行命令。")
    with gr.Tabs():
        with gr.Tab("Report · 检查清单"):
            report = gr.JSON(label="report.json")
        with gr.Tab("Windows cmd.exe · 训练命令"):
            command = gr.Textbox(lines=4, interactive=False, label="command.txt")
        with gr.Tab("Kohya · 训练配置"):
            config = gr.Textbox(lines=14, interactive=False, label="TOML")

    def local_demo(progress=gr.Progress()):
        return prepare_view(agent, True, "", "", "", "SDXL", False, progress)

    def run(path, name, word, base, ai, progress=gr.Progress()):
        return prepare_view(agent, False, path, name, word, base, ai, progress)

    outputs = [status, gallery, location, command, config, report]
    demo_btn.click(local_demo, inputs=[], outputs=outputs)
    prepare.click(run, inputs=[folder, style, trigger, model, online], outputs=outputs)
