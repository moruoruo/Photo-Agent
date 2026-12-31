"""Local caption review. The active page and its disk snapshot stay on the server."""
import gradio as gr

import sqlite3
from trainer.review import Review, Batch, list_kits
from trainer.drafts import warnings
from trainer.framing import ANCHORS


def _display(page, message):
    frame = page.frames.get(page.key, {})
    identity = f"{page.kit.name} / {page.key}.jpg"
    summary = [f"{page.position + 1} / {len(page.ids)}"]
    summary.append({"clean": "已确认", "stale_crop": "构图变化，需复核",
                    "image_changed": "训练图被替换，请重新导出", "unreviewed": "待审核", "unlinked": "无原片关联"}[page.status])
    summary.append(frame.get("anchor", ""))
    if frame.get("similar_to"):
        summary.append(f'近似 / similar to {frame["similar_to"]}')
    if page.snapshot.strip() == page.trigger:
        summary.append("Trigger only · 仅触发词")
    else:
        summary.extend(warnings(page.description))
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
                "请按裁剪后的画面填写描述。保存即确认，改裁仅影响训练包，原片保持不变。")
    with gr.Row():
        kit = gr.Dropdown(choices=[], label="Training kit · 数据包", interactive=True, scale=3)
        mode = gr.Dropdown(choices=[("All pairs · 全部图文", "all"),
                                    ("Crop loss ≥ ⅓ · 裁去至少三分之一", "review"),
                                    ("Upscaled · 放大小图", "upscaled"),
                                    ("Needs review · 待审核与构图变化", "needs_review"),
                                    ("Similar · 疑似重复", "similar"),
                                    ("Caption hints · 标注提示", "issues")],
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
    with gr.Accordion("Reframe · 单张改裁", open=False):
        gr.Markdown("Linked squares only. Save after checking the new crop. "
                    "仅限关联了原片的方裁包。改裁将替换训练图，确认画面后点保存才能用于下一轮。")
        with gr.Row():
            anchor = gr.Radio(list(ANCHORS), value="center", label="Anchor · 方裁方向")
            crop = gr.Button("Reframe · 改裁当前训练图")
    pending, previous_batch = gr.State(None), gr.State(None)
    with gr.Accordion("Batch edit · 批量替换", open=False):
        gr.Markdown("Applies to the open selection. Check the preview before writing. "
                    "仅作用于已打开的范围，区分大小写，保留触发词。更改后请逐张确认。")
        with gr.Row():
            find = gr.Textbox(label="Find · 查找")
            replacement = gr.Textbox(label="Replace with · 替换为")
        changes = gr.Textbox(label="Preview · 预览", interactive=False, lines=5)
        with gr.Row():
            preview = gr.Button("Preview · 预览替换")
            apply = gr.Button("Apply · 写入预览中的修改")
            undo = gr.Button("Undo · 撤销本次会话上次替换")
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
        def handle(name, selection, page, shown, description, search="", direction="center"):
            try:
                if kind == "open":
                    if page:
                        _check(page, shown, description)
                    return _display(Review.open(root, name, selection, search), "Opened · 已打开")
                _check(page, shown, description, allow_changes=kind in {"save", "advance", "reload"})
                if kind == "crop":
                    return _display(page.recrop(direction), "Reframed · 请核对画面并保存标注")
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
                    except (ValueError, OSError, RuntimeError, sqlite3.Error):
                        label += " · Next pair unavailable / 下一组无法打开"
                elif kind == "advance":
                    label += " · Last pair / 已到最后一张"
                return _display(saved, label)
            except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                return (gr.skip(),) * 6 + (str(exc),)
        return handle

    for button, kind in ((open_btn, "open"), (previous, "previous"), (following, "next"),
                         (save, "save"), (advance, "advance"), (restore, "restore"),
                         (reload_btn, "reload"), (crop, "crop")):
        button.click(action(kind), inputs=[kit, mode, state, identity, draft, query, anchor],
                     outputs=[state, identity, image, position, trigger, draft, feedback],
                     concurrency_id="caption_review", concurrency_limit=1,
                     api_name=f"review_{kind}")

    def batch_action(kind):
        def handle(page, shown, body, term, new, plan, last):
            try:
                _check(page, shown, body)
                if kind == "preview":
                    plan = Batch.preview(page, term, new)
                    return (gr.skip(),) * 6 + ("Preview only · 预览未写入", plan, last, plan.summary())
                if kind == "undo":
                    if not last:
                        raise ValueError("Nothing to undo / 暂无可撤销记录")
                    return (*_display(last.apply(page, undo=True), "Undone · 已撤销"), None, None, "")
                if not plan or (term, new) != (plan.find, plan.replacement):
                    raise ValueError("Preview first / 请先预览本次替换")
                return (*_display(plan.apply(page), f"Applied · 已替换 {len(plan.changes)} 条"), None, plan, "")
            except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                return (gr.skip(),) * 6 + (str(exc), None, gr.skip(), "")
        return handle

    for control, kind in ((preview, "preview"), (apply, "apply"), (undo, "undo")):
        control.click(batch_action(kind), inputs=[state, identity, draft, find, replacement, pending, previous_batch],
                      outputs=[state, identity, image, position, trigger, draft, feedback, pending, previous_batch, changes],
                      concurrency_id="caption_review", concurrency_limit=1, api_name="batch_" + kind)
