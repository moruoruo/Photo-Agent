# 训练标注复核 · Caption review

[中文首页](../README.zh-CN.md) · [English home](../README.md) · [Python workflow](workflow.md)

## 先用三个样本练习

1. 在项目目录安装 `requirements.txt` 中的依赖，运行 `python main.py`。进入 **Prepare · 准备**，点击 **试跑三张示例图**，记下结果目录末尾的 `run_…`。
2. 进入 **Review · 标注**。选中对应的数据包，筛选 **放大小图**，点击 **打开所选**。示例会只显示 `0002.jpg`。看不到新数据包时点击 **刷新列表**。
3. 在画面描述框输入 `cream rectangle, warm beige background, dark green foreground`，不要重复输入触发词。点 **保存**。查看该数据包中的 `kohya_format/5_demo/0002.txt`，应以 `pa_demo, ` 开头。色块仅用于验证流程。
4. 展开 **恢复与放弃修改**，点 **取回初始标注**。此时仅填入草稿。核对后点 **保存** 才会写回。若要丢弃当前未保存内容，点 **放弃草稿并重新载入**。

## 给自己的照片改标注

建议先看 **裁去至少三分之一**。例如原片左边是骑车人，正方形训练图里只剩橱窗和路面，就应从标注里删掉骑车人，描述训练图中实际能看到的内容。

| 项目 | 示例 |
|---|---|
| 风格触发词，由程序保留 | `pa_dusk` |
| 编辑框中填写 | `shop window, amber light, rain reflections on pavement` |
| 最终训练标注 | `pa_dusk, shop window, amber light, rain reflections on pavement` |

- 搜索框按编号或完整标注的子串匹配，英文字母忽略大小写。搜索和筛选同时生效。切换筛选后点击 **打开所选**。结果列表在本轮操作中固定，想重跑搜索时再次打开。
- **保存并下一张** 在当前筛选范围内移动。最后一张保存后停留。切换照片前必须先保存或放弃草稿。关闭浏览器或刷新页面不会保留未保存草稿。
- 逐张保存会更新当前数据包的标注和已开启的本机关联。首次修改前的文本存放在同一数据包的 `caption_backups/`，与训练目录分开。逐张备份只保留初始版本，批量操作另存 JSON。恢复时会按当前触发词和单行格式保存。
- 如果文件已在其他编辑器改动，保存会停止。先把还想保留的草稿复制到别处，重新载入磁盘版本，再决定如何合并。不要在训练运行时修改标注。
- 仅列出配置的 `training.output_dir` 中已准备完成的 `run_*` 目录。需要标准的单训练子目录、编号 JPG 和配对的 UTF-8 TXT。旧数据包缺少 `framing.json` 时请选 **全部图文**。旧包和演示包没有原片关联。已建立关联的新包的同风格描述可在改裁后作为待确认草稿，详见[跨轮次复核](guide.md)。

## English walkthrough

Run the demo in **Prepare**, open **Review**, select its run and choose **Upscaled → Open selection**. Only `0002.jpg` should match. Edit its single-line description and click **Save**. Check `kohya_format/5_demo/0002.txt` for the automatic `pa_demo` prefix.

Review the actual square crop. Remove descriptions of objects that were cropped away. Search by numeric ID or any case-insensitive caption substring, including the trigger. Search and geometry filters intersect. Click **Open selection** to refresh a fixed selection. **Save & next** stops at the last matching pair.

The first change backs up the initial caption in `caption_backups/`, outside the training folder. **Load original draft** previews that description. Click **Save** to apply it with the kit trigger. **Discard draft & reload** reads the current file instead. If an external edit is detected, copy your draft somewhere safe before reloading. Unsaved drafts do not survive a browser refresh.

Only completed local `run_*` kits with one standard training folder are supported. A kit without `framing.json` still works with **All pairs**. Re-exporting creates a separate kit. Finish review before starting training.

## Design references · 参考项目

- [TagGUI](https://github.com/jhc13/taggui) informed the side-by-side caption editing and text search.
- [Dataset Tag Editor](https://github.com/toshiaki1729/stable-diffusion-webui-dataset-tag-editor/blob/main/README.md) informed the explicit selection of a filtered subset. Photo-Agent saves one pair at a time.
- [Kohya training guide](https://github.com/bmaltais/kohya_ss/blob/master/docs/train_README.md) describes matching images with same-stem caption files. Photo-Agent uses `.txt` and keeps backups outside the training directory.

These tools are references only. Review runs locally with the existing dependencies.
