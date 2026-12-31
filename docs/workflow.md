# Workflow reference · 自动化接口

[Home](../README.md) · [摄影师指南](field-guide.md)

```mermaid
flowchart LR
    A[Curated folder] --> B[CLI or Gradio]
    C[SQLite catalog] --> D[Catalog selection]
    D --> E[Shared exporter]
    B --> E
    E --> F[Numbered crops and captions]
    E --> G[TOML and JSON report]
    F --> H[Human review]
    G --> H
    H --> I[External Kohya trainer]
    I --> J[LoRA weights]
    J --> K[Diffusers or ComfyUI]
    H --> L[Approved local captions]
    L --> E
    J --> M[Controlled SDXL comparisons]
```

## Integrate an existing collection

Run from the repository root after installing `requirements-core.txt`. Pass your own curated directory. The call is synchronous. Each export creates a fresh run. A successful return describes a **prepared dataset**, never trained weights.

```python
from pathlib import Path
from agent.agent_core import AgentCore

agent = AgentCore()
try:
    result = agent.train_from_folder(
        "data/photos/blue_hour",
        style_name="blue_hour",
        trigger_word="pa_dusk",
        use_ai=False,
    )
    if "error" in result:
        raise ValueError(result["error"])
    kit = Path(result["run_dir"])
    report = result["report"]
    print(kit, report["pairs"], report["missing"])
    if report["skipped"] or report["upscaled_candidates"]:
        print("Review source files and crops before training.")
finally:
    agent.db.conn.close()
```

在仓库根目录调用，安装核心依赖即可。返回的 `run_dir` 是本次数据包目录。先判断 `error`，再读 `report`。文件系统异常仍可能抛出。若要接入批处理系统，建议把人工检查保留为训练前的独立步骤。

### File contract

```text
data/training/run_<id>/
├── kohya_format/
│   └── 5_blue_hour/
│       ├── 0000.jpg
│       └── 0000.txt
├── blue_hour_lora.yaml
├── train_blue_hour.toml
├── framing.json
├── command.txt
└── report.json
```

| Report field | Meaning |
|---|---|
| `found`, `selected`, `pairs` | Supported candidates, chosen inputs and successfully written pairs. Catalog mode starts with the selection. |
| `skipped` | Unreadable candidates and failed preparations. The Python result can include private paths in `steps.preparation.errors`. |
| `upscaled_candidates` | Square exports enlarged from a short side below 1024. |
| `framing`, `review_crops` | Requested batch anchor and number of exported crops losing at least one third of the original area. |
| `online_captions` | Sampled entries that returned a usable online description. A zero count does not imply zero network attempts if online analysis was enabled. |
| `repeats`, `steps` | Dataset repetition factor and proposed training steps. They are separate controls. |
| `missing` | File checks and setup cautions. An empty list is not a GPU or dependency test. |

The TOML points to the **parent** of the repeat-prefixed directory. For this example that is `kohya_format`. Paths in the TOML and command are absolute. Regenerate or edit them after moving a run. `report.json` contains the style and trigger. Treat them as potentially private.

<a id="framing"></a>

### Inspect framing · 检查裁剪

```sh
python main.py --mode demo --framing top
python main.py --mode prepare --photo-dir data/photos/portraits --style portrait --framing top
```

The `demo`, `prepare` and catalog `train` commands accept `--framing center|top|bottom|left|right|bucket`. The default is `center`. Python callers can run `agent.preview_framing(folder, framing="top")` for up to six `(PIL.Image, details)` pairs, then pass the same `framing` argument to `train_from_folder`. Preview scans the folder again each time. It does not call the online analysis service.

`framing.json` uses the final JPEG stem as its key. No source paths or captions are included. For a portrait exported as `0000.jpg` with a top anchor:

```json
{
  "0000": {
    "source_size": [2000, 3000],
    "crop_box": [0, 0, 2000, 2000],
    "retained_percent": 66.7,
    "upscaled": false,
    "review": true
  }
}
```

`crop_box` is `[left, top, right, bottom]` after EXIF orientation, before resizing. Right and bottom are exclusive. Centered crops can use half-pixels. The review flag uses the exact area ratio before rounding and says nothing about artistic quality.

`framing.json` 里的编号对应训练目录中的文件名，不含原片路径或标注。坐标按 EXIF 摆正后的像素计算，右、下边界不包含在内。居中时可能出现半像素。`review` 仅按面积判断是否需要检查，不给构图打分。

### Caption review · 复核标注

The [review workspace](caption-review.md) uses the same local API. Use a run returned by `train_from_folder`. Saving is explicit.

```python
from trainer.review import Review

page = Review.open(kit.parent, kit.name, mode="all", query="0000")
print(page.key, page.trigger, page.description)
# After reviewing the actual crop, supply your own one-line description:
# page = page.save(description)
```

`mode` accepts `all`, `review`, `upscaled`, `similar`, `issues` or `needs_review`. The query matches a numeric stem or part of the full caption. `page.at(index)` selects a zero-based position in the current results. `page.save(...)` returns a **new** snapshot. A stale snapshot raises `ValueError` if its file has changed. `page.original()` retrieves the initial description after the first edit.

### Export options

`train_from_folder` accepts `inherit=True`, `overrides=True`, `duplicates=True`, `caption_mode="template"` and `exposures=0`. Pass `caption_mode="local"` for installed offline drafts or `caption_mode="trigger"` for the exact trigger alone. Set `use_ai=True` only to opt into the configured online backend. The CLI has no online caption flag.

The export-time snapshot `report["export_status"]` counts `clean`, `stale_crop` and `unreviewed`. After editing, check `page.status` for live state. Unlinked runs report `unlinked`, and substituted JPEGs in linked runs report `image_changed`. To reframe a linked square, use `page = page.recrop("top")`, inspect `page.image()` and explicitly save. See the [workflow guide](guide.md) for batch safeguards and evaluation files.

### Optional catalog

```powershell
python main.py --mode scan --photo-dir ".\data\photos"
python main.py --mode status
python main.py --mode train --style "人像"
```

`scan` indexes selected metadata and uses directory-name keywords, not image recognition. The default minimum is 512 px per side. For example, `portrait` maps to `人像`. Use the exact label printed by `status`. The historical `train` command prepares up to 25 catalog entries using stored scores or a resolution heuristic. `prepare` works directly on a curated folder and skips catalog selection.

`scan` 按目录关键词分类并建立索引。`train` 仅从索引中选片并准备数据，默认上限 25 张。手工选片建议直接使用 `prepare`。识别风格名不等于理解摄影风格。

### Optional inference adapters

- **ComfyUI** — the bundled [API graph](../config/workflows/sdxl_workflow.json) uses checkpoint node 4, sampler 3, latent 5 and text encoders 6/7. Set the checkpoint name in the graph to a file available to the server. The exporter inserts LoRA loader nodes for selected skills at generation time. ComfyUI must have its own access to those filenames. The default server is `http://127.0.0.1:8188`. Custom graphs may require different wiring.
- **Diffusers** — set `PHOTO_AGENT_GPU_PYTHON` to an absolute trusted interpreter path before starting the app. That environment needs CUDA-enabled PyTorch, Diffusers, Transformers, Accelerate, safetensors, PEFT and psutil. Choose a local SDXL checkpoint in Settings. Model loaders may fetch additional assets. The bridge is attempted before ComfyUI.
- **Preview** — if both fail, the app can produce a prompt card. Check the mode and warning fields before claiming an inference result.

开发者可单独调用 `agent.generator.Generator._prepare_workflow` 查看本地组装后的图。它是内部接口，节点约定变化时请同步更新测试。实际推理需要独立环境。选择非本机服务时，提示词及工作流会被发送到该服务。
