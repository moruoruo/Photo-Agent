# Data handling · 数据说明

Photo-Agent is designed for one trusted user on a local machine. The UI accepts filesystem paths, reads images and writes settings. Keep it on loopback. Do not expose it through a public proxy or a shared notebook.

| Action | Data involved |
|---|---|
| Demo and local preparation | Temporary test shapes or selected local images. Crops, captions, YAML, commands and reports stay on disk. |
| Framing preview | Local only. The browser and Gradio cache can contain thumbnails of the entire original, including areas outside the crop. The per-image framing JSON contains dimensions and crop geometry but no source names. |
| Local history | Enabled for regular exports by default. The training root’s `.photoagent.sqlite3` contains original paths, content fingerprints, geometry and text. Disable with `--no-memory`. CLEAR removes history rows, leaving kits and backups on disk. |
| Local drafts | The setup script downloads pinned files from Hugging Face. Inference uses local exported images after installation. |
| External SDXL | Only use trusted training scripts, environments and TOML files. The optional launcher executes the trainer only with `--execute`. It records local input hashes, device details, config and output metadata. |
| Evaluate | Plans, prompts, model names, PNGs, imported files, reference thumbnails, experiment labels and votes stay under `data/evaluations/`. Optional rendering sends the graph to a loopback ComfyUI server, which can keep its own copies. |
| Caption review | Local review reads exported pairs and saves edited descriptions to kit TXT files. First-edit backups in `caption_backups/` may contain private text. The browser and Gradio cache may hold training previews. |
| Catalog and generation | SQLite can store original paths, camera and capture details, prompts and generation history. Logs and the Gradio cache can contain sensitive material. |
| Optional analysis | When selected, up to 500 exported JPEGs with a fixed captioning prompt may be sent to the configured vision endpoint. Requests may incur a charge. Compatibility is provider-dependent. |
| Save API settings | The key is stored in plaintext in `config/api_keys.yaml`. A saved key can enable prompt parsing over the network in Generate. Saving an empty key clears it. |
| Inference | A configured ComfyUI server receives workflow data. External trainers or model loaders may download dependencies. Use only trusted files and interpreters. |

Keep `data/`, `models/`, `tools/`, `skills/`, `config/config.yaml`, `config/api_keys.yaml`, logs and machine snapshots private. Git ignore rules do not protect files already tracked. Check staged paths and history before publishing. Avoid uploading real photos, reports, command text or full tracebacks in issues.

仅限可信的单机环境。不要开放公网访问。在线分析默认关闭，勾选后会把导出后的训练图发给配置的服务，可能产生费用。生成页配置密钥后还可能发送提示词。密钥以明文保存在本机。生成的裁剪图仍可能包含人物和地点信息，命令、配置、数据库、缓存及日志都可能暴露路径或内容。预览缓存可能保留完整原片的缩略图，包括被裁去的部分。复核页会在本机保存标注及初始备份，勿公开上传 `caption_backups/`。跨轮次复用默认保存原片路径、指纹和标注。清空关联不会删除导出的文件。盲评目录包含输入文本、实验图片和投票。请使用获准处理的素材。

For a sensitive bug, use a private maintainer contact or private vulnerability reporting if enabled. Public issues should contain only a sanitized symptom and synthetic reproduction steps.
