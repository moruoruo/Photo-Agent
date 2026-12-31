# Photo-Agent

[![Offline preparation](https://github.com/moruoruo/Photo-Agent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/moruoruo/Photo-Agent/actions/workflows/tests.yml) · [Changelog](CHANGELOG.md) · [Releases](https://github.com/moruoruo/Photo-Agent/releases)

[简体中文](README.zh-CN.md) · [Photographer’s guide](docs/field-guide.md) · [Python API](docs/workflow.md) · [Contributing](CONTRIBUTING.md)

**Turn a folder of photographs into a reviewable SDXL LoRA training set.** Pick the frames that share a look. Photo-Agent corrects orientation, exports square or aspect-preserving JPEGs, pairs each image with a caption, and writes a Kohya configuration. You can check what the trainer will see before spending GPU time.

![Two generated dusk market scenes. Left, base SDXL with red lanterns. Right, adapted model with a canvas awning.](docs/market-comparison.jpg)

*From an earlier project experiment. Same prompt and seed (777), without LoRA on the left and with LoRA on the right. Look at the awning, lanterns and shadows. This shows a change in output, not a quality score. The illustrated weights are not included.*

## 0.1.0 · Compare the same scene across training stages

Approve captions once in **Review**. Add photos, move files or change the trigger and export again under the same style. Open **Needs review** to find new frames and changed crops. Photo-Agent matches original file content, so renumbering the kit will not shuffle your edits.

- Keep the full frame with SDXL buckets or adjust a single square crop. Inspect similar shots before training.
- Start with optional offline English drafts. Preview bulk corrections and undo the last batch.
- Convert tagged photographs to sRGB before export. Preserve approved square framing and full-frame captions separately.
- Prepare early, middle and late snapshots with an optional [SDXL training check](docs/guide.md#training). Choose a trigger-only set to test caption effects.
- Compare up to three LoRAs with base images both with and without the trigger in **Evaluate**. Use reference photos, score each image once, and resume after a restart. Existing PNGs can be imported as one anonymous panel.

[Setup and limits](docs/guide.md) · [Try Review with three samples](docs/caption-review.md) · [Reproduce the 200-photo test](tests/replay_album.py)

## Preview the framing before export

If a square crop cuts off the top of a portrait, choose **Top** in **Prepare**, then click **Preview framing**. Compare the gold outline on the left with the training crop on the right. Try it with the folder blank to see the demo. Change the anchor and preview again before exporting.

[Framing guide](docs/field-guide.md#framing) · [Per-image crop records](docs/workflow.md#framing)

## Try a complete preparation run

Use Python 3.12 in the project root. The following commands use Windows PowerShell. The demo uses three synthetic frames and needs no private photos, API key, GPU, or model download.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe main.py --mode demo
```

Look for **`"pairs": 3`** and **`"upscaled_candidates": 1`**. Open the printed kit folder. In `kohya_format/5_demo/`, check `0000.jpg` next to `0000.txt`. Missing training tools in `report.json` are expected on a machine used only for preparation.

## Use your own photographs

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Open [the local interface](http://127.0.0.1:7860). In **Prepare**, enter a folder of exported photos, a style such as `blue_hour`, and an optional trigger such as `pa_dusk`. Click **Prepare dataset**. Check the crops, then edit captions in **Review**. Each run has a separate folder. Originals stay untouched.

Prefer scripts? The same exporter is available from the command line.

```powershell
.\.venv\Scripts\python.exe main.py --mode prepare --photo-dir ".\data\photos\blue_hour" --style blue_hour --trigger pa_dusk
```

| Step | What you get | What you supply |
|---|---|---|
| Prepare | Square or variable-size JPEGs, paired text, JSON report, TOML and a Windows command | Curated JPEG, PNG, TIFF, BMP or WebP files |
| Train externally | A configuration for Kohya sd-scripts | A compatible GPU environment, SDXL checkpoint and manual review |
| Generate | Local Diffusers bridge or ComfyUI workflow, with a prompt preview if neither runs | Your own compatible models and runtime |

**Training is a separate step.** Review the [handoff instructions](docs/field-guide.md) before running `command.txt`. SDXL is the primary path. FLUX export is experimental. GPU training and live inference require separate validation on your hardware.

## Reuse the workflow

The web UI, CLI and [Python entry point](docs/workflow.md) share one exporter. Use `report.json` to detect skipped files and missing prerequisites, or use the [ComfyUI API graph](config/workflows/sdxl_workflow.json) independently. [Offline tests](tests/test_workflow.py) exercise crop pairing, repeat runs and adapter wiring without model weights.

**Privacy.** The demo and CLI preparation work locally after installation. Optional online analysis sends selected exported JPEGs to your configured endpoint. Local history stores original paths and approved text by default. Use `--no-memory` to opt out. Configuring a key can also send generation prompts. See [data handling](SECURITY.md) before enabling it.

[MIT](LICENSE) covers project code and original documentation. The historical comparison image, third-party software, datasets and model weights are outside this grant.
