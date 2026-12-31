"""Local-first training preparation, shared with the CLI."""
from pathlib import Path
import gradio as gr
from PIL import Image
from trainer import memory, drafts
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


def prepare_view(agent, demo, folder, style, trigger, model, online, progress, framing="center",
                 local=False, inherit=True, overrides=True, duplicates=True, exposures=0, trigger_only=False):
    def update(message, percent):
        progress(percent / 100, desc=message)

    if trigger_only and (local or online):
        return "Choose one caption mode / 仅触发词不能与自动标注同时启用", [], "", "", "", {}
    mode = "trigger" if trigger_only else ("local" if local else "template")
    options = dict(caption_mode=mode, duplicates=duplicates, exposures=exposures)
    if demo:
        result = run_demo(agent, update, framing=framing, **options)
    elif local and online:
        return "Choose one caption backend / 本地和联网标注请只选一种", [], "", "", "", {}

    else:
        result = agent.train_from_folder(folder.strip().strip('"'), style.strip(), trigger,
                                         use_ai=online, on_step=update, model_type=model, framing=framing,
                                         inherit=inherit, overrides=overrides, **options)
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
    counts = report["export_status"]
    summary += (f'\n已确认 {counts["clean"]} · 构图变化 {counts["stale_crop"]} · 待审核 {counts["unreviewed"]}'
                f' · 疑似重复 {report["similar"]} · 预计每图 {report["exposures_per_photo"]} 次'
                f'\n本地草稿 {report["local_captions"]} · 在线草稿 {report["online_captions"]} '
                + " ".join(report["providers"]))
    summary += (f'\n训练步数 {report["steps"]} · 计划保存 {report["checkpoints"]} · 模板 {report["templates"]}'
                f' · ICC 转换 {report["colors"]["converted_srgb"]} · 无配置按 sRGB {report["colors"]["assumed_srgb"]}')
    if online and not demo:
        summary += f'\n在线未抽取 {report["online_unsampled"]} · 计划内未完成 {report["online_unfinished"]}'
    for notice in report["notices"]:
        summary += "\n" + notice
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
                                ("Right · 靠右", "right"), ("Bucket · 保留比例", "bucket")],
                       value="center", label="Framing · 导出构图",
                       info="Top/bottom for portraits, left/right for landscapes. 竖幅可上下调整，横幅可左右调整。")
    preview = gr.Button("Preview framing · 预览构图（目录留空看示例）")
    gr.Markdown("Global preview · 预览全局设置，最多 6 张，导出时可套用已确认的单张改裁。方裁显示金框和结果，Bucket 只显示全图。")
    proof_status = gr.Markdown("")
    proofs = gr.Gallery(label="Framing preview · 构图预览", columns=2, height=360,
                        object_fit="contain", interactive=False, visible=False)
    local = gr.Checkbox(label="Offline English drafts · 使用本地模型生成英文草稿",
                        info="Requires model setup · 需先安装可选依赖并运行 python download_caption_model.py",
                        value=False)
    trigger_only = gr.Checkbox(label="Trigger only · 实验组仅写触发词，忽略历史描述与模板", value=False)
    with gr.Accordion("Optional settings · 可选设置", open=False):
        model = gr.Dropdown(choices=["SDXL", ("FLUX (experimental)", "FLUX")],
                            value="SDXL", label="Base model · 底模")
        online = gr.Checkbox(label="Online analysis · 允许向已配置的视觉 API 发送导出后的训练图（取待标注图的前 10%，至少取 30 张或全部剩余图，上限 500，可能计费）",
                             info="Sends up to 500 exported images to the configured endpoint. Charges may apply.",
                             value=False)
        inherit = gr.Checkbox(label="Keep local history · 本机保存原片路径并复用同风格下已确认的标注", value=True)
        overrides = gr.Checkbox(label="Reuse per-image framing · 沿用已确认的单张改裁方向", value=True)
        duplicates = gr.Checkbox(label="Flag similar images · 标记疑似重复，不删除照片", value=True)
        exposures = gr.Slider(0, 100, step=1, value=0, label="Target exposures per photo · 预计每图曝光次数，0 为每图 12 次，总步数限制在 60 至 2000")
        with gr.Row():
            confirmation = gr.Textbox(label="Forget all history · 输入 CLEAR 清空所有本机关联，保留已导出文件")
            clear = gr.Button("Forget history · 清空所有关联")
        def forget(value):
            try:
                return "", memory.clear(agent.config["training"]["output_dir"], value)
            except (ValueError, OSError) as exc:
                return "", str(exc)
        clear.click(forget, [confirmation], [confirmation, gr.Textbox(label="History · 关联状态", interactive=False)],
                    concurrency_id="caption_review", concurrency_limit=1, api_name=False)
        with gr.Row():
            count_button = gr.Button("Estimate online sample · 仅本地估算联网张数")
            estimate = gr.Textbox(label="Before export · 发送上限", interactive=False)

        def estimate_online(path):
            try:
                folder = agent.source_folder(path.strip().strip('"'))
                count = len(agent.scan_folder(folder))
                return (f"{count} 张候选，最多发送 {drafts.online_limit(count)} 张。"
                        "已复用与解码失败的图片不发送。此操作没有上传。")
            except (OSError, ValueError) as exc:
                return str(exc)

        count_button.click(estimate_online, [folder], [estimate], api_name="estimate_sample")
        folder.input(lambda: "", outputs=estimate, queue=False)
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

    def local_demo(anchor="center", offline=False, only=False, progress=gr.Progress()):
        return prepare_view(agent, True, "", "", "", "SDXL", False, progress, anchor, offline, trigger_only=only)

    def run(path, name, word, base, ai, anchor="center", offline=False, history=True, reuse=True,
            similar=True, target=0, only=False, progress=gr.Progress()):
        return prepare_view(agent, False, path, name, word, base, ai, progress, anchor, offline, history, reuse, similar, target, only)

    outputs = [status, gallery, location, command, config, report]
    pending = preview.click(preview_crops, inputs=[folder, framing], outputs=[proof_status, proofs])
    for control in (folder, framing):
        control.input(lambda: ("", gr.update(value=[], visible=False)), inputs=[],
                      outputs=[proof_status, proofs], cancels=[pending], queue=False)
    demo_btn.click(local_demo, inputs=[framing, local, trigger_only], outputs=outputs)
    prepare.click(run, inputs=[folder, style, trigger, model, online, framing, local, inherit, overrides,
                               duplicates, exposures, trigger_only], outputs=outputs)
