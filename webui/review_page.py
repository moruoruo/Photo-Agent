"""Local caption review. The active page and its disk snapshot stay on the server."""
import gradio as gr

from trainer.review import Review, list_kits


def _display(page, message):
    frame = page.frames.get(page.key, {})
    identity = f"{page.kit.name} / {page.key}.jpg"
    summary = [f"{page.position + 1} / {len(page.ids)}"]
    if "retained_percent" in frame:
        summary.append(f'Kept / 保留 {frame["retained_percent"]}%')
    if frame.get("review"):
        summary.append("Check crop / 注意构图")
    if frame.get("upscaled"):
        summary.append("Upscaled / 已放大")
    return (page, identity, page.image(), "   ·   ".join(summary), page.trigger,
            page.description, message)


def _check(page, identity, draft, *, allow_changes=False):
    if page is None:
        raise ValueError("Open a kit first / 请先打开数据包")
    if identity != f"{page.kit.name} / {page.key}.jpg":
        raise ValueError("Selection changed / 当前照片已切换，请核对编号")
    if not allow_changes and page.description != draft:
        raise ValueError("Save or reload before switching / 有未保存的改动，请先保存或重新载入")


def create_review_page(agent, tab):
    root = agent.config["training"]["output_dir"]
    state = gr.State(None)
    gr.Markdown("### Review captions · 复核训练标注\n"
                "Edit the exported crop’s description before training. Original photographs stay untouched. "
                "请按裁剪后的画面填写描述。只改已导出的 TXT，不改原片。")
    with gr.Row():
        kit = gr.Dropdown(choices=[], label="Training kit · 数据包", interactive=True, scale=3)
        mode = gr.Dropdown(choices=[("All pairs · 全部图文", "all"),
                                    ("Crop loss ≥ ⅓ · 裁去至少三分之一", "review"),
                                    ("Upscaled · 放大小图", "upscaled")],
                           value="all", label="Filter · 筛选", interactive=True, scale=2)
        refresh_btn = gr.Button("Refresh kits · 刷新列表", size="sm")
    with gr.Row():
        query = gr.Textbox(label="Find a caption or number · 搜索标注或编号", scale=4,
                           placeholder="e.g. 0003, blue sky, 街灯")
        open_btn = gr.Button("Open selection · 打开所选", variant="primary")
    gr.Markdown("Click **Open selection** to apply filters. 点击 **打开所选** 后才会切换范围。")
    with gr.Row():
        image = gr.Image(label="Training crop · 实际训练图", interactive=False,
                         height=420, buttons=["fullscreen"])
        with gr.Column():
            identity = gr.Textbox(label="Editing · 当前文件", interactive=False)
            position = gr.Textbox(label="Selection · 当前范围", interactive=False)
            trigger = gr.Textbox(label="Trigger · 自动保留的触发词", interactive=False)
            draft = gr.Textbox(label="Description · 画面描述", lines=3, interactive=True,
                               placeholder="bicycle by a window, amber light, deep blue sky",
                               info="One line, no trigger needed. 单行描述，无需重复输入触发词。")
            with gr.Row():
                previous = gr.Button("← Previous · 上一张")
                following = gr.Button("Next · 下一张 →")
            with gr.Row():
                save = gr.Button("Save · 保存")
                advance = gr.Button("Save & next · 保存并下一张", variant="primary")
    feedback = gr.Textbox(label="Status · 状态", interactive=False,
                          value="Choose a kit and click Open selection · 请选数据包并点打开所选")
    with gr.Accordion("Recovery · 恢复与放弃修改", open=False):
        gr.Markdown("Backups are kept in **caption_backups/**. Restore loads a draft. Save to apply it. "
                    "第一次修改会保留原文。恢复后先检查，点击保存才会写入。")
        with gr.Row():
            restore = gr.Button("Load original draft · 取回初始标注")
            reload_btn = gr.Button("Discard draft & reload · 放弃草稿并重新载入")

    def choices(current):
        items = list_kits(root)
        valid = {name for _, name in items}
        value = current if current in valid else (items[0][1] if items else None)
        return gr.update(choices=items, value=value, info=None if items else
                         "Run Prepare or the demo first / 请先去准备页试跑示例")

    tab.select(choices, inputs=[kit], outputs=[kit], api_name=False)
    refresh_btn.click(choices, inputs=[kit], outputs=[kit], api_name="review_kits")

    def action(kind):
        def handle(name, selection, page, shown, description, search=""):
            try:
                if kind == "open":
                    if page:
                        _check(page, shown, description)
                    return _display(Review.open(root, name, selection, search), "Opened · 已打开")
                _check(page, shown, description, allow_changes=kind in {"save", "advance", "reload"})
                if kind == "restore":
                    return (gr.skip(),) * 5 + (page.original(), "Draft only · 已取回原文，保存后生效")
                if kind == "reload":
                    return _display(page.at(page.position), "Reloaded · 已从磁盘重新载入")
                if kind in {"previous", "next"}:
                    offset = 1 if kind == "next" else -1
                    return _display(page.at(page.position + offset), "Loaded · 已切换")
                saved = page.save(description)
                label = f"Saved / 已保存 {saved.key}.txt"
                if saved is page:
                    label = f"Unchanged / 未改动 {saved.key}.txt"
                if kind == "advance" and saved.position + 1 < len(saved.ids):
                    try:
                        return _display(saved.at(saved.position + 1), label)
                    except (ValueError, OSError, RuntimeError):
                        label += " · Next pair unavailable / 下一组无法打开"
                elif kind == "advance":
                    label += " · Last pair / 已到最后一张"
                return _display(saved, label)
            except (ValueError, OSError, RuntimeError) as exc:
                return (gr.skip(),) * 6 + (str(exc),)
        return handle

    for button, kind in ((open_btn, "open"), (previous, "previous"), (following, "next"),
                         (save, "save"), (advance, "advance"), (restore, "restore"),
                         (reload_btn, "reload")):
        button.click(action(kind), inputs=[kit, mode, state, identity, draft, query],
                     outputs=[state, identity, image, position, trigger, draft, feedback],
                     concurrency_id="caption_review", concurrency_limit=1,
                     api_name=f"review_{kind}")
