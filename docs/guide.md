# Photo-Agent 0.1.0 · 选片、训练与风格验证

[中文首页](../README.zh-CN.md) · [English home](../README.md) · [API](workflow.md) · [Data handling](../SECURITY.md)

## 最短试用路径

在 Python 3.12 环境安装 `requirements.txt`，运行 `python main.py`。Windows 可在安装后双击 `start_photo_agent.bat`。使用自己有权处理的 JPEG、PNG、TIFF、BMP 或 WebP。示例色块的原片是临时文件，不能测试跨轮次复用。

1. 用两张一横一竖的照片建立新目录。在 **准备** 填路径和风格名 `dusk`，选居中，生成训练包。
2. 在 **标注** 打开新包，描述裁剪后实际可见的内容。逐张点击 **保存** 或 **保存并下一张**。即使没改文字，点击保存也代表确认。
3. 把横图改名，另加一张照片。风格名保持不变，裁剪改成靠上。再生成一包。
4. 打开新包，选择 **待审核与构图变化** 并点击 **打开所选**。横图沿用确认过的文字。竖图因裁剪位置变化带着原描述等待核对，新增照片也在队列中。

## 复用的边界

- 默认按风格名和原文件完整字节的 SHA-256 匹配。移动、改名、排序、换触发词不影响原描述。重新压缩或改 EXIF 会成为新文件。同一风格和原文件按构图分别保存确认版本，相同构图的多份拷贝共享最后一次确认。V7 旧库会在保存时保留现有记录，之前已被覆盖的版本无法找回。
- `clean` 表示有相同构图的已确认描述。`stale_crop` 表示沿用了文字草稿，需要核对新画面。`unreviewed` 表示尚待审核。`report.json` 中的 `export_status` 是导出时的快照，复核状态以标注页为准。原文件内容相同但换了输出模式也要复核。
- **单张改裁** 会重新读取原片并核验内容，替换当前训练包内的 JPEG。检查画面并保存描述后，后续方裁包默认沿用该方向。全局预览不包含这些例外。只想用全局构图时关闭沿用开关或加 `--reset-framing`。原片移动后，先重新导出以建立新路径关联。
- **批量替换** 仅作用于已经打开的筛选结果。修改文字后需重新预览。初始文字和每次操作的恢复清单保存在 `caption_backups/`。在原范围内可以撤销本次会话的上次替换。批量改动与外部编辑不会自动成为下次导出的确认版本。不要在训练期间编辑数据。检测到训练子目录有 NPZ 缓存时，另建训练包。
- 历史默认位于训练根目录的 `.photoagent.sqlite3`，含原片路径、指纹和标注。`--no-memory` 关闭本次导出的关联。**准备 → 可选设置** 输入 `CLEAR` 后点击清空，删除该训练根目录中所有历史关联，保留已导出的包、备份与图库。演示包、旧包和未关联的包可修改 TXT，不能按原片复用，筛选时作为未确认处理。
- **疑似重复** 在原片上比较 64 位水平差分哈希、平均色与宽高比。只提示较早的相近编号，不删图、不迁移文字。`--no-duplicates` 可关闭。标注提示仅识别模板、中文和少量风格词，允许保留有意写入的词。

## 色彩与对照组

原片按文件路径排序。预览、导出和单张改裁共用 EXIF 方向校正与 ICC 转换。有效配置先转换为 sRGB 再移除元数据，输出 JPEG 质量 95，4:4:4。无配置默认按 sRGB 解释。损坏或不兼容的 ICC 会触发警告，请检查 `framing.json` 中的 `invalid_icc`。输出采用无标签的 sRGB 像素。相机 RAW、专用 HDR 转换和软打样仍需外部工具。

在准备页选择 **仅触发词** 或添加 `--captions trigger`。每张 TXT 仅写本次触发词，保留方裁方向，忽略旧描述，原有确认记录不会被空描述覆盖。该模式与本地或联网草稿互斥。普通模板依然包含风格名。对比不同标注策略时先检查实际 TXT 和照片的一致性，勿复用已过时的文本缓存。

## 保留比例与步数

```powershell
python main.py --mode prepare --photo-dir data/photos/dusk --style dusk --framing bucket --exposures 12
```

选择 **Bucket** 导出完整画面，最长边限制为 1536 像素，不放大小图。TOML 启用 `enable_bucket` 和 `bucket_no_upscale`，步长 64，实际分桶与可能的边缘裁切由外部 SDXL 训练器决定。注意检查极小图和超宽画幅。方裁仍默认 1024 × 1024。

按默认单卡、批量 1、无梯度累积估算，指定 12 时，60 张图片对应 720 步。自动模式用图片数乘 12，再限制到 60 至 2000 步。手动指定每图次数则按实际数量计算。`repeats` 控制目录重复采样，步数是独立上限。设置值需要按训练器和实际效果调整。

## 可选本地英文草稿 · Offline captions

在一个新的虚拟环境中选择一种安装方式。CPU 版使用 `python -m pip install -r requirements-caption.txt`。Windows DirectML 可用以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-directml.txt
.\.venv\Scripts\python.exe download_caption_model.py
.\.venv\Scripts\python.exe main.py --mode demo --captions local
.\.venv\Scripts\python.exe main.py
```

两种方式均需显式运行 `download_caption_model.py`。该脚本从 [Xenova ViT-GPT2](https://huggingface.co/Xenova/vit-gpt2-image-captioning) 下载固定版本的编码器、解码器和词表，合计约 330 MB，校验摘要。权重遵守各自许可。准备训练包时不会自动下载模型。

在准备页勾选本地草稿。模型只看还没有历史描述的导出图。图像编码优先使用可用的 GPU 后端，文字解码用 CPU。驱动崩溃后工作进程会尝试用 CPU 处理剩余图片。`PHOTO_AGENT_GPU_ID` 可指定设备序号，`PHOTO_AGENT_CAPTION_DEVICE=cpu` 强制 CPU。`providers` 记录会话首选后端，不能据此推断全部算子都运行在 GPU 上。失败查看 `notices`，未完成的图会保留模板。英文草稿可能漏写或误认物体。

可选联网标注默认关闭。使用可选设置中的本地估算按钮可提前查看发送张数上限。设置页需提供兼容图像输入的服务、密钥与模型 ID。开启后，从待标注的导出 JPEG 按顺序取约十分之一，小批次最多取前 30 张，总计最多 500 张。输出画面仍可能包含敏感内容。请先阅读[数据说明](../SECURITY.md)。


<a id="training"></a>

## 在外部环境训练 · SDXL handoff

普通导出不会启动训练。需要在独立 Windows 环境准备 SDXL 底模、支持 CUDA 和 bf16 的 PyTorch，以及 [Kohya sd-scripts](https://github.com/kohya-ss/sd-scripts/blob/main/docs/sdxl_train_network.md)。在 Settings 保存底模文件和 Kohya 根目录，重启后重新导出。可识别根目录或其 sd-scripts 子目录，以及 venv 或 .venv 中的 Python。请只运行自己生成并核对过的训练包和可信的训练器。配置可加载外部代码，训练器也可能联网获取依赖或分词器。

```powershell
# Replace run_EXAMPLE with the printed kit name. Use your project's Python environment.
$kit = "data/training/run_EXAMPLE"
python -m trainer.run_sdxl $kit
python -m trainer.run_sdxl $kit --execute --smoke
python -m trainer.run_sdxl $kit --execute
```

第一行 Python 命令检查目录、图文数量和路径，不启动训练。第二行在 `smoke_output/` 试跑 6 步，仍会处理数据集并可能留下缓存。第三行按实际配置训练到 `output/`。如需修改图片或描述，请先导出新包。输出目录非空时拒绝覆盖。仍可沿用原来的 `command.txt`，它直接运行外部脚本，不生成附加训练记录。

SDXL 默认使用 Adafactor、单周期余弦调度、批量 1、梯度检查点和缓存。60 张照片自动计划 720 步，在 240、480 和最终 720 步检查结果。总步数至少 6 时，间隔为总数除以 3 向上取整。最终保存和周期保存可能同一步，请按不同步数选择权重。`used.toml` 和 `training.json` 记录本次参数、输入摘要、运行时间、退出码和检测到的权重文件。没有步数元数据的文件需手动核实。试跑只检查流程。实际耗时、显存占用与效果必须在自己的设备上验证。

<a id="study"></a>

## 同场景盲评 · Evaluate

1. 在 **盲评** 页填写本机 ComfyUI 可用的底模文件名和一至三版 LoRA 文件名。使用相同底模、1024²、Euler、30 步、CFG 7。场景每行一个，种子和权重用逗号分隔。可指定独立参照目录，程序在本机保留前 8 张缩略图。请自行排除训练集与近似连拍。
2. 填触发词时，保留“场景”和“触发词加场景”两张底模对照。前者与后者的差异可帮助判断触发词的作用。LoRA 使用后者的提示词。默认 4 场景、2 种子，配合 3 版 LoRA、1 个权重和非空触发词共 40 张、8 组。每组最多 8 张，每个实验最多 240 张。
3. **只写入本地计划** 后可用回环地址的 ComfyUI 补齐图片，或将各 `trial_*.json` 的结果按同名 1024 × 1024 PNG 放回实验目录。另可选择 **单独导入已有对照图**，给出仅含同一场景 2–8 张 PNG 的目录，文件名用作事后揭晓标签。手动导入图的模型、参数和来源由你核实。
4. 点击 **开始盲评**。每组字母随机分配。参照作品选一张风格首选或持平、都不像。另行勾选无关题材、偏离提示词和明显画质问题。点击保存后再前进。中途退出后点击 **刷新列表 → 继续或查看结果**。新实验保存在 `data/evaluations/study_*/`。丢失或替换文件会阻止恢复。旧版 `eval_*/` 未保存随机题序，不能恢复，可重新导入图片。
5. `session.json` 存储实际题序、文件摘要与已提交答案。最后才在页面揭晓 `summary.json`。`preferred` 是首选次数，`scene_wins` 按同场景不同种子的首选票数确定，最高票并列时不计胜场。`usable` 为三项问题均未勾选的图数。相同题目中的底模只展示一次。若未给参照作品，风格完全由评测者主观判断。文件和后台日志可能显示版本身份，盲评中请勿查看。结果仅描述本次选择，不代表统计显著或普遍的风格提升。

## English quick reference

Use `--captions trigger` to export only the trigger. The default SDXL step budget is 12 per photo bounded to 60–2000, with early, middle and final snapshots planned. Review the trusted kit, then run `python -m trainer.run_sdxl PATH_TO_KIT` to check files. Add `--execute --smoke` for six steps, or `--execute` for a full run with a separate Windows Kohya installation. Never run untrusted configs. The external trainer may download assets.

In **Evaluate**, enter up to three adapter filenames, a checkpoint, scenes, seeds and weights. A nonempty trigger adds a second base condition. Render via local ComfyUI or import matching PNGs. An optional reference folder supplies up to eight local thumbnails. Each panel represents one scene and seed. Select a favorite, tie or none, and independently flag leakage, prompt misses and defects. Use **Refresh → Resume** after a restart. To compare existing renders without a workflow, import a separate folder of 2–8 square 1024 px PNGs. Labels are revealed after voting.

## Verification and limits

Run `python -m unittest discover -s tests -v` and `python tests/replay_album.py`. The replay checks 207 synthetic files including 192 unchanged, five recropped and ten new frames. The tests cover ICC handling, controlled workflows, mocked trainer and HTTP calls, and session recovery. No SDXL weights, private photographs or external trainer are shipped. This release has not been validated with a full SDXL training run or a live ComfyUI comparison.
