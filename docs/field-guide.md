# 从选片到第一轮训练 · Photographer’s guide

[中文首页](../README.zh-CN.md) · [English home](../README.md) · [Workflow reference](workflow.md)

## 01　确定一个能看见的目标

例如，你想学的是“蓝调时刻的暖色街灯”。先把同一光线下拍的不同场景挑出来，剔除连拍重复、明显失焦和不想让模型记住的内容。留几张照片在训练目录之外，之后用来对照色调和明暗关系。文件夹名和触发词是两件事。`blue_hour` 负责标记这次实验，`pa_dusk` 是之后写进提示词的固定短语。

**Pick one visible quality.** For warm lights at blue hour, choose varied scenes under similar light. Discard near-duplicates and keep a few reference frames outside the input folder. The style labels the experiment. The trigger is a short phrase you will reuse in prompts.

<a id="framing"></a>

## 02　先看构图，再检查训练集

**预览构图** 会按导出顺序显示前 6 张可解码照片。左侧是摆正后的画面与金色裁剪框，右侧是缩小的训练画面。标出的百分比表示保留的画面面积。框线只用于预览。未填目录时使用示例色块。

| 遇到的情况 / Composition | 选择 / Anchor | 结果 / Result |
|---|---|---|
| 竖幅人像，头顶靠近上边缘 / Head near top | `top` | 保住上边缘，从下方裁切 / Pin the upper edge |
| 竖幅街拍，想保留路面 / Keep foreground | `bottom` | 保住底边 / Pin the lower edge |
| 横幅，人物偏左或偏右 / Subject off center | `left` 或 `right` | 保住对应侧 / Keep the selected side |
| 构图居中 / Centered subject | `center` | 两边等量裁切，沿用旧版行为 / Same as rc.1 |

例如，竖幅 2000 × 3000 的照片要裁成正方形。默认上下各裁 500 像素，选 `top` 后只从底部裁去 1000 像素。两种方案都保留约 66.7% 的画面。方向与长边不匹配时仍居中。全局预览不叠加已记住的单张设置，导出后可在标注页单张改裁。选择 Bucket 时只预览保留比例的全图。正方形无需裁边。

**Preview framing** compares the original and crop for up to six decodable files, in export order. An anchor applies to the full batch. Top and bottom only change portrait frames. Left and right only change landscape frames. A square keeps the full frame. Global previews omit remembered per-photo adjustments. Check the actual export in Review. Previewing is local and does not create a kit.

### 导出后复核 · After export

使用 [Review · 标注](caption-review.md) 可对照裁剪后的照片复核、搜索和修改同名文本。You can also review paired captions directly in the local app.

在网页中试跑示例，然后换成自己的目录。`prepare` 会使用该目录下所有可解码的支持格式文件，包括子目录。请单独存放选片，避免把整个相册或旧输出当成输入。它不会自动分析审美质量。导出后图库最多显示 12 张。

- **构图**　横幅左右和竖幅上下可能被裁去。在 `framing.json` 中查找 `"review": true`，按编号复核裁掉至少三分之一画面的照片。若五个位置都不合适，可在修图软件里先手动构图。
- **分辨率**　`upscaled_candidates` 提醒你有多少成功导出的方图由短边小于 1024 的原片放大而来。放大不能恢复细节。
- **描述**　离线标注是模板。打开 `kohya_format/5_blue_hour/0000.txt`，保留首个触发词，把其余内容改成画面实际出现的主体和光线。例如 `pa_dusk, bicycle beside a shop window, amber light, deep blue sky`。不同图片用各自的描述。`5_` 表示训练时的重复次数，随样本量变化。
- **漏图**　`skipped` 大于零时，检查文件损坏或格式问题。重跑会产生新目录，先在旧目录保留手改标注。开启本机关联后，复核页保存过的同风格描述可跨轮次复用。

**Check the actual pairs.** Review the full `kohya_format` folder, including crops outside the first 12 previews. Check the numbered entries marked `"review": true` in `framing.json`. These lost at least one third of the frame, regardless of the anchor. Replace generic text with frame-specific descriptions while retaining the trigger. Save edits in Review for [cross-run reuse](guide.md).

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

优先使用[同场景盲评](guide.md#study)。下面是原有的自由生图流程。

将训练出的 `blue_hour_lora.safetensors` 和该次生成的 `blue_hour_lora.yaml` 放进项目的 `skills/`，重启后查看 Skills。请保留已有文件的备份。若使用 ComfyUI，还需让其模型目录能找到同名 LoRA，并在工作流节点 4 配置对应底模。

做对照时，先在没有候选 LoRA 的环境里生成基准图，再加载权重。固定底模、提示词、种子、分辨率、步数和采样器，检查加载警告。在 Generate 页把 LoRA Style 留空，即可请求底模基准图。只看到文字预览时请先检查生图服务。

**Compare fairly.** Copy the matching YAML and trained weights into `skills/` and restart. For ComfyUI, make the adapter available to the server as well. Use a fixed seed and identical generation settings. Clear LoRA Style in Generate for a baseline with the bundled workflow. Verify the generation mode and loading warnings before comparing the images.
