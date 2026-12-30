# Changelog

## 0.1.0-rc.3 · Unreleased

- Added a local Review tab to compare an exported crop with its caption, then save and advance within a filtered selection.
- Find pairs by number or caption text, narrow to heavy crops or upscaled inputs, and review older kits without a framing report in All mode.
- Preserve the kit trigger, back up the first caption before editing, and load its description as a draft for recovery.
- Guard against unsaved navigation, stale disk snapshots, redirected folders and interrupted writes. No new model or network service is required.

## [0.1.0-rc.2](https://github.com/moruoruo/Photo-Agent/releases/tag/v0.1.0-rc.2) · 2026-12-30

- Compare a framing outline and square result locally before generating a kit. Preview up to six photos or use the bundled sample shapes.
- Choose center, top, bottom, left or right for the batch in Gradio, the CLI or Python. The default keeps the original center crop.
- Inspect `framing.json` by exported image number. Review flags identify crops that lose at least one third of the original area.
- Fixed the upscaling count for catalog selections and failed decodes. Only exported pairs contribute to the count.
- Added coverage for EXIF rotation, odd dimensions, local-only preview and report numbering. Updated the Windows and Ubuntu workflow to pinned action revisions.

## [0.1.0-rc.1](https://github.com/moruoruo/Photo-Agent/releases/tag/v0.1.0-rc.1) · 2026-12-30

First public release candidate prepared from the private Photo-Agent prototype.

- Shared preparation pipeline for the web UI, CLI and Python API.
- Local walkthrough with three synthetic inputs and a machine-readable readiness report.
- Independent runs, numbered image and caption pairs, EXIF orientation handling and mixed-case extension support.
- Windows Kohya configuration handoff with a separate SDXL checkpoint setting and explicit training step.
- Optional online analysis, local-only web binding and a distinct prompt preview mode.
- Offline tests and a ComfyUI graph example. GPU training and live inference remain outside the offline suite.
