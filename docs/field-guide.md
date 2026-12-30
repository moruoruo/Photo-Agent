# 从选片到第一轮训练 · Photographer’s guide

[中文首页](../README.zh-CN.md) · [English home](../README.md) · [Workflow reference](workflow.md)

## 01　确定一个能看见的目标

例如，你想学的是“蓝调时刻的暖色街灯”。先把同一光线下拍的不同场景挑出来，剔除连拍重复、明显失焦和不想让模型记住的内容。留几张照片在训练目录之外，之后用来对照色调和明暗关系。文件夹名和触发词是两件事。`blue_hour` 负责标记这次实验，`pa_dusk` 是之后写进提示词的固定短语。

**Pick one visible quality.** For warm lights at blue hour, choose varied scenes under similar light. Discard near-duplicates and keep a few reference frames outside the input folder. The style labels the experiment. The trigger is a short phrase you will reuse in prompts.

## 02　检查训练集

在网页中试跑示例，然后换成自己的目录。`prepare` 会使用该目录下所有可解码的支持格式文件，包括子目录。请单独存放选片，避免把整个相册或旧输出当成输入。它不会自动分析审美质量。预览最多显示 12 张。

- **构图**　横幅左右和竖幅上下可能被裁去。若边缘有主体，请在修图软件里先导出满意的正方形版本。
- **分辨率**　`upscaled_candidates` 提醒你有多少入选图片的短边小于 1024。放大不能恢复细节。
- **描述**　离线标注是模板。打开 `kohya_format/5_blue_hour/0000.txt`，保留首个触发词，把其余内容改成画面实际出现的主体和光线。例如 `pa_dusk, bicycle beside a shop window, amber light, deep blue sky`。不同图片用各自的描述。`5_` 表示训练时的重复次数，随样本量变化。
- **漏图**　`skipped` 大于零时，检查文件损坏或格式问题。重跑会产生新目录，先在旧目录保留手改标注。重新导出不会自动迁移这些修改。

**Check the actual pairs.** Review the full `kohya_format` folder, including crops outside the first 12 previews. Center crops can cut off off-center subjects. Replace generic text with frame-specific descriptions while retaining the trigger. Keep edited text with that run. New runs do not inherit it.

## 03　把数据交给训练器

先准备可运行的 Kohya 环境和你有权使用的 SDXL 底模。仅做示例可以跳过本节。以下是生成的 Windows 命令期望的默认布局。

```text
models/sd_xl_base_1.0.safetensors
tools/kohya_ss/venv/Scripts/python.exe
tools/kohya_ss/sd-scripts/sdxl_train_network.py
```

使用其他目录时，在 **Settings → Engine** 填写 Kohya 根目录与底模文件路径并保存，或将 [配置模板](../config/config.example.yaml) 复制到 `config/config.yaml` 后修改 `training.kohya_ss_path` 和 `generation.model_id`。建议使用正斜杠。重启并重新准备数据，再手改标注。旧数据包内的绝对路径不会自动更新。

1. 打开 `report.json`。`missing` 仅检查几个路径和部分命令条件，不检查 GPU、依赖、可用显存、权重内容或授权。
2. 复查 `train_blue_hour.toml`，尤其是底模、数据集和输出目录、学习率、训练步数与 `bf16` 支持。默认值只作为起点。训练器可能还需联网取得分词器或其他依赖。确认路径可信。
3. 逐项读过 `command.txt` 后，在 Windows **命令提示符 cmd.exe** 中执行。若使用独立 sd-scripts 环境，请按实际解释器和脚本路径调整。训练成功后检查该次运行的 `output/` 目录。

**Hand off to Kohya.** Configure the checkpoint and Kohya root before the final export. Verify absolute paths and bf16 support. The preflight only checks files and a few command conditions. Review the TOML and run the command manually in Windows **cmd.exe**. A separate Python environment, GPU libraries and tokenizer assets may be required. The exporter does not install or start the trainer.

## 04　对照效果

将训练出的 `blue_hour_lora.safetensors` 和该次生成的 `blue_hour_lora.yaml` 放进项目的 `skills/`，重启后查看 Skills。请保留已有文件的备份。若使用 ComfyUI，还需让其模型目录能找到同名 LoRA，并在工作流节点 4 配置对应底模。

做对照时，先在没有候选 LoRA 的环境里生成基准图，再加载权重。固定底模、提示词、种子、分辨率、步数和采样器，检查加载警告。在 Generate 页把 LoRA Style 留空，即可请求底模基准图。只看到文字预览时请先检查生图服务。

**Compare fairly.** Copy the matching YAML and trained weights into `skills/` and restart. For ComfyUI, make the adapter available to the server as well. Use a fixed seed and identical generation settings. Clear LoRA Style in Generate for a baseline with the bundled workflow. Verify the generation mode and loading warnings before comparing the images.
