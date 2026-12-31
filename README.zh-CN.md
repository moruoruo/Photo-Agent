# Photo-Agent

[![Offline preparation](https://github.com/moruoruo/Photo-Agent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/moruoruo/Photo-Agent/actions/workflows/tests.yml) · [更新记录](CHANGELOG.md) · [下载正式版](https://github.com/moruoruo/Photo-Agent/releases)

[English](README.md) · [摄影师操作指南](docs/field-guide.md) · [开发者接入](docs/workflow.md) · [参与贡献](CONTRIBUTING.md)

**把你选好的照片整理成一套可以逐张检查的 SDXL LoRA 训练数据。** 你负责判断哪些照片有共同的光线、色彩和氛围，Photo-Agent 负责摆正方向、按指定位置裁剪、图文配对和生成训练配置。开跑前先检查构图，避免在显卡上花了时间才发现主角被裁掉了。

![夜市生成对比，左图有一串灯笼，右图有大片暖色遮棚](docs/market-comparison.jpg)

*项目早期实验留档。同一提示词、同一随机种子 777。左图未加载 LoRA，右图加载了 LoRA。可以比较灯笼、遮棚和暗部变化。这组图只展示输出差异，不能据此判定哪一版更好。演示权重未随仓库发布。*

## 0.1.0 · 对比同一场景在不同训练阶段的效果

假设你已逐张确认 200 张照片。删掉 3 张，补拍 10 张，再改 5 张构图。重新导出时保持风格名一致，在 **标注 → 待审核与构图变化** 打开所选，就能集中看这 15 张。这个例子可以用[合成图回放脚本](tests/replay_album.py)复现。

- **构图**　可导出保留比例的 SDXL 分桶数据，也能只改一张方裁图。相似照片只标记，是否剔除由你决定。
- **标注**　可用本地模型为导出图生成英文草稿。批量替换先看预览，支持撤销。逐张点击保存后，下次按原片内容匹配，换文件名或换触发词也能沿用描述。
- **色彩**　先按内嵌 ICC 转到 sRGB。方裁和全图可分别保存标注。切回方裁时恢复已确认的单张方向。
- **训练**　支持纯触发词实验。按计划保留早、中、晚的权重，提供[训练前检查与六步试跑](docs/guide.md#training)。
- **盲评**　同屏比较最多三版 LoRA 和两组底模。对照自己的作品，分别记录风格偏好、题材泄漏、偏题和画质问题。中途退出可恢复，也可导入已有 PNG。

[安装独显标注与盲评说明](docs/guide.md) · [用三张示例图练习复核](docs/caption-review.md)

## 先看构图，再导出

竖幅人像的头顶被切掉了？在 **Prepare · 准备** 选 **Top · 靠上**，点击 **预览构图**。左侧金框标出保留区域，右侧显示训练时会看到的画面。目录留空可先看示例，全程无需密钥。切换方向后重新预览，再决定是否导出。

[查看裁剪示例与限制](docs/field-guide.md#framing) · [读取逐图记录](docs/workflow.md#framing)

## 第一次试跑

在项目根目录打开 PowerShell，使用 Python 3.12。先用三个色块样本检查流程，无需私人照片、显卡、API 密钥或模型下载。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe main.py --mode demo
```

看到 `"pairs": 3` 和 `"upscaled_candidates": 1`，说明导出了三组图文，其中一张原图短边不足 1024 像素。打开终端打印的数据包目录，在 `kohya_format/5_demo/` 对照 `0000.jpg` 和 `0000.txt`。只做数据准备时，`missing` 列出未安装的训练工具是正常的。

## 换成自己的照片

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

打开 [本机网页](http://127.0.0.1:7860)，进入 **Prepare · 准备**。

1. 把已经选好的照片放入单独目录。程序会递归读取子目录。RAW 请先导出为 JPEG、PNG、TIFF、BMP 或 WebP。
2. 填写目录、风格名（如 `blue_hour`）和触发词（如 `pa_dusk`），保持在线分析关闭。
3. 先选裁剪方向，点击 **预览构图** 检查前 6 张，再点击 **生成训练数据包**。看预览里的主体是否完整，再到 **Review · 标注** 逐张检查并修改同名文本。程序每次新建目录，保留原片。

也可用同一个导出器做命令行处理。

```powershell
.\.venv\Scripts\python.exe main.py --mode prepare --photo-dir ".\data\photos\blue_hour" --style blue_hour --trigger pa_dusk
```

| 环节 | Photo-Agent 提供 | 需要自行准备 |
|---|---|---|
| 数据整理 | 方裁或保留比例的 JPEG、标注、JSON 清单、TOML 配置和 Windows 命令 | 有使用权限的选片 |
| 训练 | Kohya sd-scripts 可读取的目录和配置草案 | SDXL 底模、兼容的 GPU 和训练环境，核对后手动启动 |
| 试图 | 本机 Diffusers 桥接或 ComfyUI 工作流 | 对应模型与运行环境。两者都不可用时只显示提示词预览 |

**数据准备完成不代表模型已经训练。** 执行 `command.txt` 前请阅读[训练交接说明](docs/field-guide.md)。当前以 SDXL 为主，FLUX 配置仅供实验。GPU 训练和真实出图还需在目标设备上验证。

## 复用与隐私

网页、命令行和 [Python 接口](docs/workflow.md) 共用导出器。可直接读取 `report.json`，也可以单独复用 [ComfyUI API 工作流](config/workflows/sdxl_workflow.json)。[离线测试](tests/test_workflow.py) 不依赖模型权重。

原片路径和已确认标注默认保存在本机，关闭「本机保存原片路径」或传入 `--no-memory` 可停用。安装依赖后，示例和命令行数据准备在本地运行。可选在线分析会向所配置的服务发送导出后的训练图，配置密钥后生成页也可能发送提示词。请先阅读[数据说明](SECURITY.md)。

[MIT 许可](LICENSE)适用于项目自有代码与原创文档。历史对比图、第三方软件、数据和模型权重不在本许可范围内。
