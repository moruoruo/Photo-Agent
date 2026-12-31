"""Anonymous SDXL panels with local, resumable scoring."""
import gradio as gr
import httpx
from agent.study import Study, ROOT


def _saved():
    return sorted((p.parent.name for p in ROOT.glob("study_*/plan.json")),
                  key=lambda name: (ROOT / name).stat().st_mtime, reverse=True)


def create_eval_page(agent):
    plan = gr.State(None)
    gr.Markdown("### Compare SDXL checkpoints · 同场景盲评\n"
                "每组固定种子和场景。填写触发词时会加入带词和不带词两张底模对照。"
                "每组最多 8 张，固定 1024²、Euler、30 步、CFG 7。")
    with gr.Row():
        saved = gr.Dropdown(choices=_saved(), label="Saved studies · 本机实验", interactive=True, scale=3)
        refresh = gr.Button("Refresh · 刷新列表")
        resume = gr.Button("Resume · 继续或查看结果")
    refresh.click(lambda: gr.update(choices=_saved(), value=None), outputs=saved, api_name="study_list")
    with gr.Accordion("New study · 新建对照实验", open=True):
        with gr.Row():
            base = gr.Textbox(value="sd_xl_base_1.0.safetensors", label="Checkpoint · 底模文件名")
            trigger = gr.Textbox(label="Trigger · 触发词")
            weights = gr.Textbox(value="0.8", label="Weights · 权重，多个用逗号分隔")
        with gr.Row():
            first = gr.Textbox(label="LoRA 1 · 早期或唯一版本")
            second = gr.Textbox(label="LoRA 2 · 中期，可留空")
            third = gr.Textbox(label="LoRA 3 · 后期，可留空")
        scenes = gr.Textbox(value="a quiet wooden platform by the sea\na mountain cable car in snow\n"
                            "a ceramic cup on an oak table\nan empty underground station",
                            lines=4, label="Unseen scenes · 未见题材，每行一个")
        with gr.Row():
            seeds = gr.Textbox(value="42, 101", label="Seeds · 固定种子")
            references = gr.Textbox(label="Reference folder · 独立参照图目录，可留空",
                                    info="使用未参加训练的作品。前 8 张缩略图会保存在实验目录。", scale=2)
        create = gr.Button("Create plan · 只写入本地计划", variant="primary")
    with gr.Accordion("Import a panel · 单独导入已有对照图", open=False):
        source = gr.Textbox(label="Folder · 同一场景的 2–8 张 1024² PNG，文件名作为揭晓标签",
                            info="会复制到本地实验目录，可选用上方参照图。历史图片的生成参数未经核实。")
        load_panel = gr.Button("Import · 导入为一组")
    location = gr.Textbox(label="Study folder · 实验目录", interactive=False)
    gr.Markdown("导入与 trial_*.json 同名的 PNG，或用本机 ComfyUI 补齐。补图会使用显卡。"
                "修改上方字段只影响新计划。已开始的实验请用上方列表恢复。")
    with gr.Row():
        render = gr.Button("Render missing · 本机补图")
        begin = gr.Button("Start review · 检查图片并开始盲评")
    status = gr.Textbox(label="Progress · 进度与场景", interactive=False)
    refs = gr.Gallery(label="Reference · 参照作品", columns=4, height=185, interactive=False,
                      visible=False, object_fit="contain")
    panel = gr.Gallery(label="Compare · 按字母评图，点击放大", columns=3, height=520,
                       interactive=False, object_fit="contain", format="png")
    letters = list("ABCDEFGH")
    style = gr.Radio(letters + [("Tie · 持平", "tie"), ("None · 都不像", "none")],
                     label="Style · 哪张的光色和暗部层次最接近你的风格？")
    gr.Markdown("以下可多选，没有问题时留空。每张图只在本组评分一次。")
    leak = gr.CheckboxGroup(letters, label="Leakage · 出现训练集里的无关题材")
    miss = gr.CheckboxGroup(letters, label="Prompt · 不符合场景要求")
    defect = gr.CheckboxGroup(letters, label="Quality · 有明显结构或画质缺陷")
    next_btn = gr.Button("Save & next · 保存本组并继续", variant="primary")
    results = gr.JSON(label="Report · 场景胜出、偏好、泄漏、偏题、画质与可用张数")

    def display(study, message=""):
        summary = study.summary()
        images = []
        if summary:
            message = "Complete · 已完成。scene_wins 按场景计胜，preferred 按组计首选，usable 为无三项问题的图片数。"
        elif study.hashes:
            message, images = study.current()
        choices = letters[:len(images)]
        return (study, str(study.folder), message, gr.update(choices=_saved(), value=study.folder.name),
                gr.update(value=study.references(), visible=bool(study.refs)), images,
                gr.update(choices=choices + [("Tie · 持平", "tie"), ("None · 都不像", "none")], value=None),
                *(gr.update(choices=choices, value=[]) for _ in range(3)), summary or {})

    outputs = [plan, location, status, saved, refs, panel, style, leak, miss, defect, results]

    def action(kind):
        def handle(study, name, title, ckpt, a, b, c, token, prompts, seed, weight, folder, pick, l, m, d,
                   imported="", progress=gr.Progress()):
            try:
                if kind == "import":
                    study = Study.from_folder(ROOT, imported, folder)
                elif kind == "create":
                    study = Study.create(ROOT, ckpt, a, b, token, prompts, seed, weight, c, references=folder)
                elif kind == "resume":
                    study = Study.load(ROOT, name)
                elif not study or study.folder.name != name:
                    raise ValueError("先新建或恢复所选实验 / Create or resume the selected study")
                elif kind == "rate":
                    if not study.hashes or title != study.current()[0]:
                        raise ValueError("当前题目已改变，请恢复实验")
                    study.rate(pick, l, m, d)
                elif study.hashes:
                    raise ValueError("已进入评分，不能重新洗牌或补图")
                elif kind == "render":
                    config = agent.config.get("generation", {}).get("comfyui", {})
                    study.render(config.get("api_url", "http://127.0.0.1:8188"), int(config.get("timeout", 300)),
                                 lambda i, n: progress(i/n, desc=f"ComfyUI {i+1}/{n}"))
                elif kind == "begin":
                    study.begin()
                missing = sum(not study.path(k).exists() for k in study.jobs)
                return display(study, f"{len(study.jobs)} images · {len(study.pairs)} 组 · 缺 {missing} 张")
            except (ValueError, OSError, KeyError, IndexError, TypeError, httpx.HTTPError) as exc:
                gr.Warning(str(exc))
                return (gr.skip(),) * len(outputs)
        return handle

    for btn, kind in ((load_panel, "import"), (create, "create"), (render, "render"), (begin, "begin"),
                      (resume, "resume"), (next_btn, "rate")):
        btn.click(action(kind), [plan, saved, status, base, first, second, third, trigger, scenes, seeds,
                                 weights, references, style, leak, miss, defect, source], outputs,
                  api_name="study_" + kind, concurrency_id="blind_trial", concurrency_limit=1)
